//! three.js's PMREMGenerator: a scene seen from a point, blurred for every roughness.
//!
//! The six sides of a cube lie in one texture, sharpest first, each level below the last. It is
//! upside down, as three.js's is under WebGPU, so [`look_up`] turns directions over.

use crate::Texture;
use std::sync::atomic::{AtomicU64, Ordering};
use three_tsl::*;
use webgpu::*;

pub(crate) const FORMAT: GpuTextureFormat = GpuTextureFormat::Rgba16Float;
/// Levels past the last that halves, blurrier at the same size.
const EXTRA: u32 = 6;
/// The smallest level's sides are 1 << `LEAST` texels wide.
const LEAST: u32 = 4;

/// Light from all around, for materials to reflect.
#[derive(Debug)]
pub struct EnvironmentMap {
    pub(crate) id: u64,
    pub(crate) texture: Texture,
}

impl EnvironmentMap {
    fn new(texture: Texture) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self { id: NEXT.fetch_add(1, Ordering::Relaxed), texture }
    }

    /// Darkness, to stand in for one that is still being made: materials then compile once.
    pub fn dark(device: &GpuDevice) -> Self {
        Self::new(Texture::target(device, "dark environment", [336, 64], FORMAT))
    }
}

const PLACE: &str = "fn cube_uv(direction: vec3f, level: f32, size: vec2f) -> vec2f {
  let a = abs(direction);
  var face: f32;
  var uv: vec2f;
  if (a.x > a.z && a.x > a.y) {
    face = select(3.0, 0.0, direction.x > 0.0);
    uv = vec2f(select(-direction.z, direction.z, direction.x > 0.0), direction.y) / a.x;
  } else if (a.x <= a.z && a.z > a.y) {
    face = select(5.0, 2.0, direction.z > 0.0);
    uv = vec2f(select(direction.x, -direction.x, direction.z > 0.0), direction.y) / a.z;
  } else {
    face = select(4.0, 1.0, direction.y > 0.0);
    uv = vec2f(-direction.x, select(direction.z, -direction.z, direction.y > 0.0)) / a.y;
  }
  // A cube's side is a quarter of the texture's height.
  let whole = size.y * 0.25;
  let side = exp2(max(level, 4.0));
  var at = (uv * 0.5 + 0.5) * (side - 2.0) + 1.0;
  if (face > 2.0) { at.y += side; face -= 3.0; }
  at.x += face * side + max(4.0 - level, 0.0) * 48.0;
  at.y += 4.0 * (whole - side);
  return at / size;
}";
const CUBE_UV: WgslFn = wgsl_fn("cube_uv", Ty::VEC2, PLACE, &[]);

const LEVEL: WgslFn = wgsl_fn(
    "roughness_level",
    Ty::FLOAT,
    "fn roughness_level(r: f32) -> f32 {
  if (r >= 0.8) { return (1.0 - r) / 0.2 - 2.0; }
  if (r >= 0.4) { return (0.8 - r) * 3.0 / 0.4 - 1.0; }
  if (r >= 0.305) { return (0.4 - r) / 0.095 + 2.0; }
  if (r >= 0.21) { return (0.305 - r) / 0.095 + 3.0; }
  return -2.0 * log2(1.16 * r);
}",
    &[],
);

/// Light from `direction`, in world space, blurred for a roughness.
pub(crate) fn look_up(map: TextureRef, direction: Node, roughness: Node) -> Node {
    func(|| {
        let size = vec2(map.size(0)).to_var();
        let d = (direction * vec3((1, -1, 1))).to_var();
        let level = LEVEL.call(&[roughness]).clamp(-2, log2(size.y()) - 2).to_var();
        let at = |level: Node| texture(map, CUBE_UV.call(&[d, level, size])).level(0).xyz();
        mix(at(floor(level)), at(floor(level) + 1), fract(level))
    })
}

/// Light from `direction` spread over a hemisphere.
pub(crate) fn look_up_diffuse(map: TextureRef, direction: Node) -> Node {
    let size = vec2(map.size(0));
    texture(map, CUBE_UV.call(&[direction * vec3((1, -1, 1)), float(-2), size])).level(0).xyz()
}

const BLUR: &str = "
struct Step { roughness: f32, level: f32, side: f32 }
@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var from_map: texture_2d<f32>;
@group(0) @binding(2) var linear: sampler;
struct Out { @builtin(position) clip: vec4f, @location(0) direction: vec3f }

@vertex fn vs(@builtin(vertex_index) index: u32) -> Out {
  var corners = array<vec2f, 6>(vec2f(0, 0), vec2f(1, 0), vec2f(1, 1), vec2f(0, 0), vec2f(1, 1), vec2f(0, 1));
  let corner = corners[index % 6u];
  let slot = index / 6u;
  let texel = 1.0 / (step.side - 2.0);
  let p = (corner * (1.0 + 2.0 * texel) - texel) * 2.0 - 1.0;
  var o: Out;
  o.clip = vec4f(vec2f(f32(slot % 3u), f32(slot / 3u)) * vec2f(2.0 / 3.0, 1.0) - 1.0
    + corner * vec2f(2.0 / 3.0, 1.0), 0.0, 1.0);
  switch slot {
    case 0u: { o.direction = vec3f(-1.0, p.y, -p.x); }
    case 1u: { o.direction = vec3f(-p.x, 1.0, -p.y); }
    case 2u: { o.direction = vec3f(p.x, p.y, -1.0); }
    case 3u: { o.direction = vec3f(1.0, p.y, p.x); }
    case 4u: { o.direction = vec3f(-p.x, -1.0, p.y); }
    default: { o.direction = vec3f(-p.x, p.y, 1.0); }
  }
  return o;
}
fn look(direction: vec3f) -> vec3f {
  let at = cube_uv(direction, step.level, vec2f(textureDimensions(from_map)));
  return textureSampleLevel(from_map, linear, at, 0.0).rgb;
}
@fragment fn fs(o: Out) -> @location(0) vec4f {
  let n = normalize(o.direction);
  if (step.roughness < 0.001) { return vec4f(look(n), 1.0); }
  let up = select(vec3f(1, 0, 0), vec3f(0, 0, 1), abs(n.z) < 0.999);
  let tangent = normalize(cross(up, n));
  let bitangent = cross(n, tangent);
  let alpha = step.roughness * step.roughness;
  var sum = vec3f(0);
  var total = 0.0;
  for (var i = 0u; i < 256u; i++) {
    // Visible normals of GGX (Heitz 2018), looking straight down.
    let r = sqrt(f32(i) / 256.0);
    let phi = 6.28318530718 * f32(reverseBits(i)) * 2.3283064365386963e-10;
    let t = r * vec2f(cos(phi), sin(phi));
    let h = normalize(vec3f(alpha * t.x, alpha * t.y, sqrt(max(0.0, 1.0 - dot(t, t)))));
    let half_way = normalize(tangent * h.x + bitangent * h.y + n * h.z);
    let l = normalize(half_way * (dot(n, half_way) * 2.0) - n);
    let nl = dot(n, l);
    if (nl > 0.0) { sum += look(l) * nl; total += nl; }
  }
  if (total > 0.0) { sum /= total; }
  return vec4f(sum, 1.0);
}";

pub(crate) struct Prefilter {
    device: GpuDevice,
    layout: GpuBindGroupLayout,
    compiling: Option<Promise<Result<GpuRenderPipeline, GpuError>>>,
    pipeline: Option<GpuRenderPipeline>,
}

impl Prefilter {
    pub fn new(device: &GpuDevice) -> Self {
        let entry = |binding, ty| GpuBindGroupLayoutEntry {
            binding,
            visibility: GpuShaderStage::VERTEX_FRAGMENT,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor {
            label: Some("prefilter"),
            entries: &[
                entry(
                    0,
                    GpuBindingType::Buffer {
                        ty: GpuBufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(1, crate::textures::layout_of(TextureKind::D2)),
                entry(2, GpuBindingType::Sampler(GpuSamplerBindingType::Filtering)),
            ],
        });
        let own = layout.clone();
        let compiling = device.create_render_pipeline_async(move |device| {
            let module = device.create_shader_module(Some("prefilter"), format!("{PLACE}\n{BLUR}"));
            device.create_render_pipeline(&GpuRenderPipelineDescriptor {
                label: Some("prefilter"),
                layout: Some(&device.create_pipeline_layout(&GpuPipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[Some(&own)],
                    immediate_size: 0,
                })),
                vertex: GpuVertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(GpuFragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(FORMAT.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        Self { device: device.clone(), layout, compiling: Some(compiling), pipeline: None }
    }

    /// False while the shader is compiling.
    pub fn poll(&mut self) -> bool {
        if let Some(result) = self.compiling.as_ref().and_then(|p| p.try_take()) {
            self.compiling = None;
            match result {
                Ok(pipeline) => self.pipeline = Some(pipeline),
                Err(error) => log::error!("the environment can't be prefiltered: {error}"),
            }
        }
        self.compiling.is_none()
    }

    /// From the sides of a cube, each `side` texels wide: +x, −y, +z, −x, +y, −z.
    pub fn blur(&self, sides: &[GpuTexture; 6], side: u32) -> EnvironmentMap {
        let size = [3 * side.max(112), 4 * side];
        let (map, spare) = (Texture::target(&self.device, "environment", size, FORMAT), {
            Texture::target(&self.device, "environment, blurring", size, FORMAT)
        });
        let mut encoder = self.device.create_command_encoder(Some("prefilter"));
        for (i, own) in sides.iter().enumerate() {
            let i = i as u32;
            let origin = GpuOrigin3d { x: i % 3 * side, y: i / 3 * side, z: 0 };
            let to = GpuTexelCopyTextureInfo { origin, ..map.texture.as_image_copy() };
            encoder.copy_texture_to_texture(own.as_image_copy(), to, own.size());
        }
        let largest = side.ilog2();
        let levels = largest - LEAST + 1 + EXTRA;
        let mut pass = |from: &Texture, to: &Texture, level: u32, roughness: f32, read: f32| {
            let Some(pipeline) = &self.pipeline else { return };
            let own = 1u32 << largest.saturating_sub(level).max(LEAST);
            let values = [roughness, read, own as f32, 0.0];
            let uniforms = self.device.create_buffer(&GpuBufferDescriptor {
                label: None,
                size: 16,
                usage: GpuBufferUsage::UNIFORM | GpuBufferUsage::COPY_DST,
                mapped_at_creation: false,
            });
            self.device.queue.write_buffer(&uniforms, 0, bytemuck::cast_slice(&values));
            let group = self.device.create_bind_group(&GpuBindGroupDescriptor {
                label: None,
                layout: &self.layout,
                entries: &[
                    GpuBindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() },
                    GpuBindGroupEntry { binding: 1, resource: GpuBindingResource::TextureView(&from.view) },
                    GpuBindGroupEntry { binding: 2, resource: GpuBindingResource::Sampler(&from.sampler) },
                ],
            });
            let mut pass = encoder.begin_render_pass(&GpuRenderPassDescriptor {
                label: Some("prefilter"),
                color_attachments: &[Some(GpuRenderPassColorAttachment {
                    view: &to.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: GpuOperations { load: GpuLoadOp::Load, store: GpuStoreOp::Store },
                })],
                ..Default::default()
            });
            let x = 3 * own * (level + LEAST).saturating_sub(largest);
            let y = 4 * (side - own);
            pass.set_viewport(x as f32, y as f32, 3.0 * own as f32, 2.0 * own as f32, 0.0, 1.0);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(36, 1, 0, 0);
            pass.end();
        };
        let rough = |level: u32| level as f32 / (levels - 1) as f32;
        for level in 1..levels {
            // Each level blurs the one before by what it lacks.
            let more = (rough(level).powi(2) - rough(level - 1).powi(2)).sqrt();
            let read = largest as f32 - (level - 1) as f32;
            pass(&map, &spare, level, more * rough(level) * 1.25, read);
            pass(&spare, &map, level, 0.0, largest as f32 - level as f32);
        }
        self.device.queue.submit([encoder.finish()]);
        EnvironmentMap::new(map)
    }
}
