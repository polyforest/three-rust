use crate::{
    Material, Side, Texture, TextureOptions,
    buffers::{Buffers, UniformArena},
    dfg::DFG,
    lighting::LightUniforms,
    pipelines::{Block, Known, PassKind, Pipeline, Source, Stream},
    surface::{Shared, color_program, depth_program},
    textures::{Textures, shadow_map},
};
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Weak},
};
use three_core::{Color, Frustum, Geometry, Instances, Mat3, Mat4, Projection, Scene, Vec3};
use three_tsl::{BuildContext, TextureKind, TextureRef, render_uniform};
use webgpu::*;

const DEPTH: GpuTextureFormat = GpuTextureFormat::Depth24PlusStencil8;
const SHADOW_DEPTH: GpuTextureFormat = GpuTextureFormat::Depth32Float;

#[derive(Clone, Copy, Debug)]
pub struct RendererOptions {
    /// The canvas's format, without sRGB: materials encode their own colour.
    pub format: GpuTextureFormat,
    /// 1 or 4.
    pub samples: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub world: Mat4,
    pub projection: Projection,
}

impl Camera {
    pub fn looking_at(projection: Projection, eye: Vec3, target: Vec3) -> Self {
        let view = glam_look_at(eye, target);
        Self { world: view.inverse(), projection }
    }
}

/// A view matrix, looking along −z with y up.
fn glam_look_at(eye: Vec3, target: Vec3) -> Mat4 {
    let mut z = (eye - target).normalize_or(Vec3::Z);
    if Vec3::Y.cross(z).length_squared() < 1e-12 {
        // Straight up or down: tip it a little, as three.js does.
        z = (z + Vec3::Z * 1e-4).normalize();
    }
    let x = Vec3::Y.cross(z).normalize();
    let y = z.cross(x);
    Mat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), eye.extend(1.0)).inverse()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fog {
    pub color: Color,
    pub near: f32,
    pub far: f32,
}

/// What surrounds a scene.
#[derive(Clone, Copy, Debug)]
pub struct Environment {
    /// Shown where nothing is drawn, as it is (not tone mapped).
    pub background: Color,
    pub fog: Option<Fog>,
    pub exposure: f32,
}

impl Default for Environment {
    fn default() -> Self {
        Self { background: Color::BLACK, fog: None, exposure: 1.0 }
    }
}

/// Where to draw.
#[derive(Clone, Copy)]
pub struct Target<'a> {
    pub view: &'a GpuTextureView,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameStats {
    pub draws: u32,
    pub shadow_draws: u32,
    pub triangles: u64,
    /// Meshes left out because their shaders are still compiling.
    pub compiling: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    material: u64,
    /// The attributes' names and formats.
    layout: u64,
    pass: PassKind,
    shadows: bool,
}

struct Item {
    pipeline: usize,
    material: Arc<Material>,
    geometry: u64,
    instances: Option<Arc<Instances>>,
    world: Mat4,
    order: i32,
    depth: f32,
}

struct Draw {
    pipeline: usize,
    geometry: u64,
    instances: Option<(u64, u32)>,
    offsets: [u32; 2],
}

struct View {
    view: Mat4,
    world: Mat4,
    projection: Mat4,
    near: f32,
    far: f32,
    screen: [f32; 2],
    exposure: f32,
}

struct Attachments {
    size: [u32; 2],
    color: Option<GpuTextureView>,
    depth: GpuTextureView,
}

pub struct Renderer {
    device: GpuDevice,
    options: RendererOptions,
    shared: Shared,
    buffers: Buffers,
    textures: Textures,
    uniforms: UniformArena,
    pipelines: Vec<Pipeline>,
    keys: HashMap<PipelineKey, usize>,
    materials: HashMap<u64, Weak<Material>>,
    layouts: HashMap<(u64, u64), u64>,
    attachments: Option<Attachments>,
    shadow_size: [u32; 2],
    shadow_view: GpuTextureView,
    zeros: GpuBuffer,
    frame: u64,
}

impl Renderer {
    pub fn new(device: &GpuDevice, options: RendererOptions) -> Self {
        let shared = Shared {
            lights: LightUniforms::new(),
            dfg: TextureRef::new(TextureKind::D2),
            shadow_map: TextureRef::new(TextureKind::Shadow),
            fog_color: render_uniform([0.0; 3]),
            fog_range: render_uniform([0.0; 2]),
        };
        let mut textures = Textures::default();
        let table: Vec<u8> = DFG.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let format = GpuTextureFormat::Rg16Float;
        let dfg = Texture::new(device, "DFG", [16, 16], format, &[&table], TextureOptions::default());
        textures.bind(shared.dfg, dfg);
        // One texel until something casts a shadow.
        let map = shadow_map(device, [1, 1]);
        let shadow_view = map.view.clone();
        textures.bind(shared.shadow_map, map);
        Self {
            device: device.clone(),
            options,
            shared,
            buffers: Buffers::default(),
            textures,
            uniforms: UniformArena::new(device),
            pipelines: Vec::new(),
            keys: HashMap::new(),
            materials: HashMap::new(),
            layouts: HashMap::new(),
            attachments: None,
            shadow_size: [1, 1],
            shadow_view,
            zeros: device.create_buffer(&GpuBufferDescriptor {
                label: Some("zeros"),
                size: 16,
                usage: GpuBufferUsage::VERTEX,
                mapped_at_creation: false,
            }),
            frame: 0,
        }
    }

    pub fn device(&self) -> &GpuDevice {
        &self.device
    }

    /// Gives `name` the texture that shaders reading it see, now or in place of another.
    pub fn bind_texture(&mut self, name: TextureRef, texture: Texture) {
        self.textures.bind(name, texture);
    }
    pub fn unbind_texture(&mut self, name: TextureRef) {
        self.textures.unbind(name);
    }

    /// Whether every shader asked for so far has compiled.
    pub fn is_ready(&mut self) -> bool {
        // Every one is polled, to take what has finished.
        self.pipelines.iter_mut().filter_map(|p| (!p.poll()).then_some(())).count() == 0
    }

    /// Draws a frame. Meshes whose shaders are still compiling are left out and counted.
    pub fn render(
        &mut self,
        scene: &mut Scene<Arc<Material>>,
        camera: &Camera,
        environment: &Environment,
        target: Target<'_>,
    ) -> FrameStats {
        self.frame += 1;
        if self.frame.is_multiple_of(256) {
            self.sweep();
        }
        scene.update_world();
        let size = [target.width.max(1), target.height.max(1)];
        let view_matrix = camera.world.inverse();
        let main = View {
            view: view_matrix,
            world: camera.world,
            projection: camera.projection.matrix(),
            near: camera.projection.near(),
            far: camera.projection.far(),
            screen: size.map(|v| v as f32),
            exposure: environment.exposure,
        };

        let mut lights = Vec::new();
        scene.visit(|_, object, world| lights.extend(object.light.map(|light| (light, *world))));
        let casting = self.shared.lights.set(&lights, &view_matrix);
        let sun = casting.map(|(at, target, shadow)| {
            let view = glam_look_at(at, target);
            let projection = shadow.camera.matrix();
            // From clip space to texture coordinates, with y still up.
            let half = Mat4::from_translation(Vec3::new(0.5, 0.5, 0.0)) * Mat4::from_scale(Vec3::new(0.5, 0.5, 1.0));
            self.shared.lights.shadow_matrix.as_uniform().set(&(half * projection * view).to_cols_array());
            let radius = shadow.radius / shadow.map_size[0] as f32;
            let settings = [shadow.bias, shadow.normal_bias, radius, shadow.intensity];
            self.shared.lights.shadow.as_uniform().set(&settings);
            if self.shadow_size != shadow.map_size {
                let map = shadow_map(&self.device, shadow.map_size);
                self.shadow_size = shadow.map_size;
                self.shadow_view = map.view.clone();
                self.textures.bind(self.shared.shadow_map, map);
            }
            let screen = shadow.map_size.map(|v| v as f32);
            let (near, far) = (shadow.camera.near(), shadow.camera.far());
            View { view, world: view.inverse(), projection, near, far, screen, exposure: 1.0 }
        });
        let fog = environment.fog.unwrap_or(Fog { color: Color::BLACK, near: 0.0, far: 0.0 });
        self.shared.fog_color.as_uniform().set(&fog.color.to_array());
        self.shared.fog_range.as_uniform().set(&[fog.near, fog.far]);

        // Decide what to draw.
        let mut stats = FrameStats::default();
        let color_pass = |flipped| PassKind {
            color: Some(self.options.format),
            depth: DEPTH,
            samples: self.options.samples,
            flipped,
        };
        let shadow_pass = |flipped| PassKind { color: None, depth: SHADOW_DEPTH, samples: 1, flipped };
        let frustum = Frustum::new(main.projection * main.view);
        let sun_frustum = sun.as_ref().map(|sun| Frustum::new(sun.projection * sun.view));
        let mut wanted = Vec::new();
        scene.visit(|_, object, world| {
            let Some((geometry, material)) = &object.mesh else { return };
            if object.instances.as_ref().is_some_and(|i| i.count() == 0) || geometry.vertex_count() == 0 {
                return;
            }
            let seen = |frustum: &Frustum| {
                !object.frustum_culled || geometry.bounds().is_none_or(|bounds| frustum.sees(bounds, world))
            };
            let flipped = Mat3::from_mat4(*world).determinant() < 0.0;
            let mut want = |pass, shadows, depth| {
                let instances = object.instances.clone();
                wanted.push((
                    geometry.clone(),
                    material.clone(),
                    instances,
                    *world,
                    object.render_order,
                    depth,
                    pass,
                    shadows,
                ));
            };
            if seen(&frustum) {
                let clip = main.projection * main.view * world.w_axis;
                want(color_pass(flipped), object.receive_shadow && sun.is_some(), clip.z / clip.w);
            }
            if object.cast_shadow && sun_frustum.as_ref().is_some_and(seen) {
                want(shadow_pass(flipped), false, 0.0);
            }
        });
        let (mut opaque, mut transparent, mut casters) = (Vec::new(), Vec::new(), Vec::new());
        for (geometry, material, instances, world, order, depth, pass, shadows) in wanted {
            let pipeline = self.pipeline(&geometry, &material, instances.as_ref(), pass, shadows);
            let own = &mut self.pipelines[pipeline];
            if !own.poll() {
                stats.compiling += 1;
                continue;
            }
            if own.failed {
                continue;
            }
            self.buffers.upload(&self.device, &geometry);
            if let Some(instances) = &instances {
                self.buffers.upload_instances(&self.device, instances);
            }
            let list = match (pass.color, material.transparent) {
                (None, _) => &mut casters,
                (_, false) => &mut opaque,
                (_, true) => &mut transparent,
            };
            list.push(Item { pipeline, material, geometry: geometry.id(), instances, world, order, depth });
        }
        // Near to far hides pixels early; far to near blends right.
        opaque.sort_by(|a, b| a.order.cmp(&b.order).then(a.depth.total_cmp(&b.depth)));
        transparent.sort_by(|a, b| a.order.cmp(&b.order).then(b.depth.total_cmp(&a.depth)));
        casters.sort_by_key(|item| (item.pipeline, item.geometry));

        // Gather every uniform, then upload them at once.
        self.uniforms.begin();
        let cast = sun.as_ref().map(|sun| self.prepare(&casters, sun));
        opaque.append(&mut transparent);
        let seen = self.prepare(&opaque, &main);
        self.uniforms.upload(&self.device);
        let mut bindable = HashSet::new();
        for draw in cast.iter().flatten().chain(&seen) {
            if !bindable.contains(&draw.pipeline)
                && self.pipelines[draw.pipeline].bind(&self.device, &self.uniforms, &self.textures)
            {
                bindable.insert(draw.pipeline);
            }
        }

        let mut encoder = self.device.create_command_encoder(Some("frame"));
        if let Some(cast) = &cast {
            let mut pass = encoder.begin_render_pass(&GpuRenderPassDescriptor {
                label: Some("shadows"),
                depth_stencil_attachment: Some(GpuRenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(GpuOperations { load: GpuLoadOp::Clear(1.0), store: GpuStoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            let (draws, _) = self.draw(&mut pass, cast, &bindable);
            stats.shadow_draws = draws;
            pass.end();
        }
        self.attach(size);
        let attachments = self.attachments.as_ref().unwrap();
        let encode = |c: f32| if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(0.41666) - 0.055 } as f64;
        let [r, g, b] = environment.background.to_array().map(encode);
        let (view, resolve_target, store) = match &attachments.color {
            Some(many) => (many, Some(target.view), GpuStoreOp::Discard),
            None => (target.view, None, GpuStoreOp::Store),
        };
        let mut pass = encoder.begin_render_pass(&GpuRenderPassDescriptor {
            label: Some("scene"),
            color_attachments: &[Some(GpuRenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: GpuOperations { load: GpuLoadOp::Clear(GpuColor { r, g, b, a: 1.0 }), store },
            })],
            depth_stencil_attachment: Some(GpuRenderPassDepthStencilAttachment {
                view: &attachments.depth,
                depth_ops: Some(GpuOperations { load: GpuLoadOp::Clear(1.0), store: GpuStoreOp::Discard }),
                stencil_ops: Some(GpuOperations { load: GpuLoadOp::Clear(0), store: GpuStoreOp::Discard }),
            }),
            ..Default::default()
        });
        (stats.draws, stats.triangles) = self.draw(&mut pass, &seen, &bindable);
        pass.end();
        self.device.queue.submit([encoder.finish()]);
        self.device.tick();
        stats
    }

    fn draw(&self, pass: &mut GpuRenderPassEncoder, draws: &[Draw], bindable: &HashSet<usize>) -> (u32, u64) {
        let (mut count, mut triangles) = (0, 0);
        let (mut pipeline_now, mut geometry_now) = (usize::MAX, None);
        for draw in draws {
            if !bindable.contains(&draw.pipeline) {
                continue;
            }
            let pipeline = &self.pipelines[draw.pipeline];
            let groups = pipeline.groups();
            let changed = pipeline_now != draw.pipeline;
            if changed {
                pass.set_pipeline(pipeline.ready.as_ref().unwrap());
                pass.set_bind_group(2, &groups[2], &[]);
                pipeline_now = draw.pipeline;
            }
            for (i, block) in [&pipeline.render, &pipeline.object].into_iter().enumerate() {
                let offset = [draw.offsets[i]];
                // The render block is the same for every draw with this pipeline.
                if i == 1 || changed {
                    pass.set_bind_group(i as u32, &groups[i], if block.size > 0 { &offset } else { &[] });
                }
            }
            let geometry = self.buffers.geometry(draw.geometry);
            let shape = Some((draw.geometry, draw.instances.map(|(id, _)| id)));
            if changed || geometry_now != shape {
                geometry_now = shape;
                for (slot, stream) in pipeline.streams.iter().enumerate() {
                    let buffer = match stream {
                        Stream::Geometry(name) => geometry.buffers.get(name),
                        Stream::Instance(name) => draw.instances.and_then(|(id, _)| self.buffers.instance(id, name)),
                        Stream::Missing => None,
                    };
                    pass.set_vertex_buffer(slot as u32, buffer.unwrap_or(&self.zeros), 0);
                }
                if let Some((buffer, format)) = &geometry.index {
                    pass.set_index_buffer(buffer, *format, 0);
                }
            }
            let copies = draw.instances.map_or(1, |(_, count)| count);
            match geometry.index {
                Some(_) => pass.draw_indexed(geometry.count, copies, 0, 0, 0),
                None => pass.draw(geometry.count, copies, 0, 0),
            }
            count += 1;
            triangles += geometry.count as u64 / 3 * copies as u64;
        }
        (count, triangles)
    }

    /// Writes the uniforms of a pass's draws.
    fn prepare(&mut self, items: &[Item], view: &View) -> Vec<Draw> {
        let mut blocks = HashMap::new();
        items
            .iter()
            .map(|item| {
                let pipeline = &self.pipelines[item.pipeline];
                let render = *blocks
                    .entry(item.pipeline)
                    .or_insert_with(|| fill(&mut self.uniforms, &pipeline.render, view, &item.world, &item.material));
                let object = fill(&mut self.uniforms, &pipeline.object, view, &item.world, &item.material);
                Draw {
                    pipeline: item.pipeline,
                    geometry: item.geometry,
                    instances: item.instances.as_ref().map(|i| (i.id(), i.count())),
                    offsets: [render, object],
                }
            })
            .collect()
    }

    fn pipeline(
        &mut self,
        geometry: &Arc<Geometry>,
        material: &Arc<Material>,
        instances: Option<&Arc<Instances>>,
        pass: PassKind,
        shadows: bool,
    ) -> usize {
        let shape = (geometry.id(), instances.map_or(0, |i| i.id()));
        let layout = *self.layouts.entry(shape).or_insert_with(|| layout_key(geometry, instances));
        let key = PipelineKey { material: material.id(), layout, pass, shadows };
        if let Some(own) = self.keys.get(&key) {
            return *own;
        }
        self.materials.entry(material.id()).or_insert_with(|| Arc::downgrade(material));
        let mut attributes: HashSet<_> = geometry.attributes().map(|(name, _)| name).collect();
        if let Some(instances) = instances {
            instances.read(|_, own| attributes.extend(own.keys()));
        }
        let context = BuildContext {
            attributes,
            double_sided: material.side == Side::Double,
            back_side: material.side == Side::Back,
            render_target: false,
        };
        let program = match pass.color {
            Some(_) => color_program(material, &self.shared, &context, shadows),
            None => depth_program(material, &context),
        };
        self.pipelines.push(Pipeline::new(&self.device, program, material, geometry, instances, pass));
        self.keys.insert(key, self.pipelines.len() - 1);
        self.pipelines.len() - 1
    }

    fn attach(&mut self, size: [u32; 2]) {
        if self.attachments.as_ref().is_some_and(|a| a.size == size) {
            return;
        }
        let create = |format| {
            let texture = self.device.create_texture(&GpuTextureDescriptor {
                label: Some("frame"),
                size: GpuExtent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: self.options.samples,
                dimension: GpuTextureDimension::D2,
                format,
                usage: GpuTextureUsage::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            texture.create_view(&Default::default())
        };
        let color = (self.options.samples > 1).then(|| create(self.options.format));
        self.attachments = Some(Attachments { size, color, depth: create(DEPTH) });
    }

    /// Frees what the program no longer holds: geometry, and pipelines of dropped materials.
    fn sweep(&mut self) {
        self.buffers.sweep();
        self.layouts.clear();
        self.materials.retain(|_, own| own.strong_count() > 0);
        if self.keys.keys().all(|key| self.materials.contains_key(&key.material)) {
            return;
        }
        let mut old: Vec<_> = std::mem::take(&mut self.pipelines).into_iter().map(Some).collect();
        self.keys.retain(|key, index| {
            let kept = self.materials.contains_key(&key.material);
            if kept {
                self.pipelines.push(old[*index].take().unwrap());
                *index = self.pipelines.len() - 1;
            }
            kept
        });
    }
}

fn layout_key(geometry: &Geometry, instances: Option<&Arc<Instances>>) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    for (name, attribute) in geometry.attributes() {
        (name, crate::buffers::format(attribute).0, false).hash(&mut hasher);
    }
    if let Some(instances) = instances {
        instances.read(|_, own| {
            for (name, attribute) in own {
                (name, crate::buffers::format(attribute).0, true).hash(&mut hasher);
            }
        });
    }
    hasher.finish()
}

fn fill(uniforms: &mut UniformArena, block: &Block, view: &View, world: &Mat4, material: &Material) -> u32 {
    if block.size == 0 {
        return 0;
    }
    let (at, bytes) = uniforms.block(block.size);
    let mut write = |offset: usize, values: &[f32]| {
        for (out, value) in bytes[offset..].as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *out = value.to_ne_bytes();
        }
    };
    // Columns of a 3 × 3 matrix sit 16 bytes apart.
    let spread = |m: &[f32]| [m[0], m[1], m[2], 0.0, m[3], m[4], m[5], 0.0, m[6], m[7], m[8], 0.0];
    for (offset, source) in &block.slots {
        match source {
            Source::Value(uniform) => uniform.read(|value| {
                if uniform.ty() == three_tsl::Ty::MAT3 { write(*offset, &spread(value)) } else { write(*offset, value) }
            }),
            Source::Material(name, size) => write(*offset, &material.value(name)[..*size]),
            Source::Known(known) => match known {
                Known::ScreenSize => write(*offset, &view.screen),
                Known::CameraView => write(*offset, &view.view.to_cols_array()),
                Known::CameraWorld => write(*offset, &view.world.to_cols_array()),
                Known::CameraProjection => write(*offset, &view.projection.to_cols_array()),
                Known::CameraProjectionInverse => write(*offset, &view.projection.inverse().to_cols_array()),
                Known::CameraPosition => write(*offset, &view.world.w_axis.truncate().to_array()),
                Known::CameraNear => write(*offset, &[view.near]),
                Known::CameraFar => write(*offset, &[view.far]),
                Known::Exposure => write(*offset, &[view.exposure]),
                Known::ModelWorld => write(*offset, &world.to_cols_array()),
                Known::ModelView => write(*offset, &(view.view * *world).to_cols_array()),
                Known::ModelNormal => {
                    let normal = Mat3::from_mat4(*world).inverse().transpose();
                    write(*offset, &spread(&normal.to_cols_array()));
                }
            },
        }
    }
    at
}
