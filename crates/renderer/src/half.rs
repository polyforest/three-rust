//! Soft things that take long to draw, at half the size each way and then laid over the picture.

use crate::{
    Texture, behind::FULL_VIEW, material::Blending, pipelines::blending, textures::layout_of, textures::plain_depth,
};
use std::sync::LazyLock;
use three_tsl::{TextureKind, TextureRef};
use webgpu::*;

static DEPTH: LazyLock<TextureRef> = LazyLock::new(|| TextureRef::new(TextureKind::Depth));

/// What [`viewport_depth_texture`](crate::viewport_depth_texture) is for a material of half the size.
pub(crate) fn half_depth() -> TextureRef {
    *DEPTH
}

/// How large that is, for a picture of this size.
pub(crate) fn halved(size: [u32; 2]) -> [u32; 2] {
    size.map(|v| v.div_ceil(2))
}

/// What is drawn at half the size of a picture, and how deep the picture is there.
pub(crate) struct Half {
    pub color: Texture,
    pub depth: Texture,
}

impl Half {
    pub fn new(device: &GpuDevice, size: [u32; 2], format: GpuTextureFormat) -> Self {
        Self {
            color: Texture::target(device, "half the size", halved(size), format),
            depth: plain_depth(device, "depth at half the size", halved(size)),
        }
    }
}

/// Each pixel takes from the four around it that are as deep as it is, so that the edges of what stands in front stay
/// as sharp as the picture. One minus the depth is about one over the distance.
const SHADER: &str = "
@group(0) @binding(0) var layer: texture_2d<f32>;
@group(0) @binding(1) var deep: texture_depth_2d;
@group(0) @binding(2) var whole: texture_depth_2d;
@group(0) @binding(3) var smooth_: sampler;
@fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {
  // Most of the picture has nothing over it, which one read of all four tells.
  let size = textureDimensions(layer);
  if (all(textureSampleLevel(layer, smooth_, at.xy * 0.5 / vec2f(size), 0.0) == vec4f(0.0))) { discard; }
  let last = vec2i(size) - 1;
  let from_ = at.xy * 0.5 - 0.5;
  let base = floor(from_);
  let part = from_ - base;
  let own = 1.0 - textureLoad(whole, vec2i(at.xy), 0);
  var sum = vec4f(0.0);
  var weights = 0.0;
  for (var i = 0; i < 4; i++) {
    let spot = clamp(vec2i(base) + vec2i(i & 1, i >> 1u), vec2i(0), last);
    let there = 1.0 - textureLoad(deep, spot, 0);
    let apart = (there - own) / max(max(there, own), 1e-9);
    let share = select(1.0 - part, part, vec2<bool>((i & 1) == 1, i > 1));
    let weight = (share.x * share.y + 1e-3) / (apart * apart + 2e-5);
    sum += textureLoad(layer, spot, 0) * weight;
    weights += weight;
  }
  return sum / weights;
}";

/// Lays it over the picture, in a pass of the picture's own.
pub(crate) struct Overlay {
    layout: GpuBindGroupLayout,
    compiling: Option<Promise<Result<GpuRenderPipeline, GpuError>>>,
    pipeline: Option<GpuRenderPipeline>,
}

impl Overlay {
    pub fn new(device: &GpuDevice, format: GpuTextureFormat, depth: GpuTextureFormat, samples: u32) -> Self {
        let entry = |binding, kind| GpuBindGroupLayoutEntry {
            binding,
            visibility: GpuShaderStage::FRAGMENT,
            ty: layout_of(kind),
            count: None,
        };
        let layout = device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor {
            label: Some("half the size"),
            entries: &[
                entry(0, TextureKind::D2),
                entry(1, TextureKind::Depth),
                entry(2, TextureKind::Depth),
                GpuBindGroupLayoutEntry {
                    ty: GpuBindingType::Sampler(GpuSamplerBindingType::Filtering),
                    ..entry(3, TextureKind::D2)
                },
            ],
        });
        let own = layout.clone();
        let compiling = device.create_render_pipeline_async(move |device| {
            let module = device.create_shader_module(Some("half the size"), format!("{FULL_VIEW}{SHADER}"));
            device.create_render_pipeline(&GpuRenderPipelineDescriptor {
                label: Some("half the size"),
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
                depth_stencil: Some(GpuDepthStencilState {
                    format: depth,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(GpuCompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: GpuMultisampleState { count: samples, ..Default::default() },
                fragment: Some(GpuFragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(GpuColorTargetState {
                        format,
                        blend: Some(blending(Blending::Premultiplied)),
                        write_mask: GpuColorWrite::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        Self { layout, compiling: Some(compiling), pipeline: None }
    }

    /// False while the shader is compiling.
    pub fn poll(&mut self) -> bool {
        if let Some(result) = self.compiling.as_ref().and_then(|p| p.try_take()) {
            self.compiling = None;
            match result {
                Ok(pipeline) => self.pipeline = Some(pipeline),
                Err(error) => log::error!("nothing of half the size can be shown: {error}"),
            }
        }
        self.compiling.is_none()
    }

    /// `depth` is that of the whole picture.
    pub fn draw(&self, device: &GpuDevice, pass: &mut GpuRenderPassEncoder, own: &Half, depth: &Texture) {
        let Some(pipeline) = &self.pipeline else { return };
        let views = [&own.color.view, &own.depth.view, &depth.view];
        let view = |(binding, own)| GpuBindGroupEntry { binding, resource: GpuBindingResource::TextureView(own) };
        let sampler = GpuBindGroupEntry { binding: 3, resource: GpuBindingResource::Sampler(&own.color.sampler) };
        let entries: Vec<_> = (0..).zip(views).map(view).chain([sampler]).collect();
        let group =
            device.create_bind_group(&GpuBindGroupDescriptor { label: None, layout: &self.layout, entries: &entries });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(3, 1, 0, 0);
    }
}
