use crate::{
    Material, Side, Texture, TextureOptions,
    behind::{Behind, Copier, viewport_depth_texture, viewport_shared_texture},
    buffers::{Buffers, UniformArena},
    dfg::DFG,
    half::{Half, Overlay, half_depth},
    lighting::LightUniforms,
    material::Shading,
    occlusion::{Counts, MOST},
    pipelines::{Block, Known, PassKind, Pipeline, Source, Stream},
    prefilter::{EnvironmentMap, FORMAT as LINEAR, Prefilter},
    quick::Map,
    surface::{Around, Shared, color_program, depth_program},
    textures::{Storage, Textures, shadow_map},
    tone::ToneMap,
};
use std::{
    collections::HashSet,
    ops::Range,
    sync::{Arc, Weak},
};
use three_core::{Color, Frustum, Geometry, Instances, Mat3, Mat4, Projection, Ray, Scene, Shown, Vec3, Vec4};
use three_tsl::{BuildContext, Node, StorageRef, TextureKind, TextureRef, render_uniform};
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
        Self::looking_up(projection, eye, target, Vec3::Y)
    }
    pub fn looking_up(projection: Projection, eye: Vec3, target: Vec3, up: Vec3) -> Self {
        Self { world: look_at(eye, target, up).inverse(), projection }
    }

    /// `Raycaster.setFromCamera`: from the camera through a point of its view, which runs from -1 to
    /// 1 to the right and upwards.
    pub fn ray(&self, x: f32, y: f32) -> Ray {
        let back = self.world * self.projection.matrix().inverse();
        let [near, far] = [0.0, 1.0].map(|depth| back.project_point3(Vec3::new(x, y, depth)));
        let origin = match self.projection {
            Projection::Perspective { .. } => self.world.w_axis.truncate(),
            _ => near,
        };
        Ray { origin, direction: (far - near).normalize() }
    }

    /// Where a point of the world is in the view, from -1 to 1, with its depth from 0 to 1. What is
    /// behind the camera has none.
    pub fn project(&self, point: Vec3) -> Option<Vec3> {
        let clip = self.projection.matrix() * self.world.inverse() * point.extend(1.0);
        (clip.w > 0.0).then(|| clip.truncate() / clip.w)
    }
}

/// A flat mirror: what `reflector()` draws in three.js. Draw the scene without the mirror itself,
/// from [`camera`](Self::camera) into [`target`](Self::target), then have the mirror's material
/// read [`texture`](Self::texture) at `screen_uv()` with x turned round.
pub struct Mirror {
    pub texture: TextureRef,
    /// It has smaller levels.
    levels: bool,
    own: Option<Glass>,
}

struct Glass {
    size: [u32; 2],
    /// Each level, largest first.
    views: Vec<GpuTextureView>,
}

impl Default for Mirror {
    fn default() -> Self {
        Self { texture: TextureRef::new(TextureKind::D2), levels: false, own: None }
    }
}

impl Mirror {
    /// One whose material can read `texture` at smaller levels, once [`blur`](Self::blur) has filled them.
    pub fn blurred(texture: TextureRef) -> Self {
        Self { texture, levels: true, own: None }
    }

    /// The camera behind a mirror at `point`. `None` from behind it.
    pub fn camera(eye: &Camera, point: Vec3, normal: Vec3) -> Option<Camera> {
        let at = eye.world.w_axis.truncate();
        if (point - at).dot(normal) > 0.0 {
            return None;
        }
        let across = |v: Vec3| v - normal * (2.0 * v.dot(normal));
        let from = point - across(point - at);
        let ahead = at - eye.world.z_axis.truncate().normalize();
        let target = point - across(point - ahead);
        let up = across(eye.world.y_axis.truncate().normalize());
        let view = look_at(from, target, up);
        // Clip what is behind the mirror (Lengyel's oblique near plane).
        let n = view.transform_vector3(normal);
        let plane = n.extend(-n.dot(view.transform_point3(point)));
        let mut p = eye.projection.matrix().to_cols_array();
        let sign = |v: f32| if v == 0.0 { 0.0 } else { v.signum() };
        let q = Vec4::new((sign(plane.x) + p[8]) / p[0], (sign(plane.y) + p[9]) / p[5], -1.0, (1.0 + p[10]) / p[14]);
        let plane = plane / plane.dot(q);
        [p[2], p[6], p[10], p[14]] = plane.to_array();
        let (near, far) = (eye.projection.near(), eye.projection.far());
        Some(Camera {
            world: view.inverse(),
            projection: Projection::Custom { matrix: Mat4::from_cols_array(&p), near, far },
        })
    }

    /// Where to draw the reflection.
    pub fn target(&mut self, renderer: &mut Renderer, size: [u32; 2]) -> Target<'_> {
        if self.own.as_ref().is_none_or(|own| own.size != size) {
            let levels = if self.levels { size[0].max(size[1]).max(1).ilog2() + 1 } else { 1 };
            let texture = Texture::layered(&renderer.device, "mirror", size, LINEAR, levels);
            let level = |i| {
                let own =
                    GpuTextureViewDescriptor { base_mip_level: i, mip_level_count: Some(1), ..Default::default() };
                texture.texture.create_view(&own)
            };
            self.own = Some(Glass { size, views: (0..levels).map(level).collect() });
            renderer.bind_texture(self.texture, texture);
        }
        Target { view: &self.own.as_ref().unwrap().views[0], width: size[0], height: size[1], linear: true }
    }

    /// Fills the smaller levels from what was drawn. False while its shader compiles.
    pub fn blur(&self, renderer: &mut Renderer) -> bool {
        let device = &renderer.device;
        let copier = renderer.half.get_or_insert_with(|| Copier::half(device));
        let ready = copier.poll();
        if let Some(own) = self.own.as_ref().filter(|_| ready) {
            let mut encoder = device.create_command_encoder(Some("mirror"));
            for pair in own.views.windows(2) {
                copier.draw(device, &mut encoder, &pair[0], &pair[1]);
            }
            device.queue.submit([encoder.finish()]);
        }
        ready
    }
}

/// A view matrix, looking along −z with `up` up.
fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
    let mut z = (eye - target).normalize_or(Vec3::Z);
    if up.cross(z).length_squared() < 1e-12 {
        // Along `up`: tip it a little, as three.js does.
        z = (z + if up.z.abs() == 1.0 { Vec3::X } else { Vec3::Z } * 1e-4).normalize();
    }
    let x = up.cross(z).normalize();
    let y = z.cross(x);
    Mat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), eye.extend(1.0)).inverse()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fog {
    /// From nothing at `near` to everything at `far`.
    Linear { color: Color, near: f32, far: f32 },
    /// `FogExp2`.
    Exponential { color: Color, density: f32 },
}

/// Something that lies over every surface, by where it is in the world, like the fog of war. It is given
/// a colour in linear light and returns it veiled. For light that only adds to what is behind it, it is
/// given `true` and should darken alone.
#[derive(Clone, Copy, Debug)]
pub struct Veil(pub fn(Node, bool) -> Node);

/// What surrounds a scene.
#[derive(Clone, Debug)]
pub struct Environment {
    /// Shown where nothing is drawn, as it is (not tone mapped).
    pub background: Color,
    /// How opaque that is, for a picture that is laid over something else. It isn't kept if the picture is
    /// finished as a [`whole`](Self::whole).
    pub background_opacity: f32,
    pub fog: Option<Fog>,
    pub exposure: f32,
    /// What standard materials reflect, from [`Renderer::prefilter`].
    pub map: Option<Arc<EnvironmentMap>>,
    pub map_intensity: f32,
    /// Blends everything as light and tone maps the finished picture, as three.js does. Otherwise each
    /// material tone maps itself, which is cheaper, but glows and glass blend as they are shown.
    pub whole: bool,
    pub veil: Option<Veil>,
    /// Shows the shadows of the last frame that cast any, as they were: for a mirror's view of a scene that
    /// has already drawn them, or will next.
    pub hold_shadows: bool,
}

impl Default for Environment {
    fn default() -> Self {
        Self {
            background: Color::BLACK,
            background_opacity: 1.0,
            fog: None,
            exposure: 1.0,
            map: None,
            map_intensity: 1.0,
            whole: false,
            veil: None,
            hold_shadows: false,
        }
    }
}

/// Where to draw.
#[derive(Clone, Copy)]
pub struct Target<'a> {
    pub view: &'a GpuTextureView,
    pub width: u32,
    pub height: u32,
    /// It is an `Rgba16Float` texture for shaders to read: colour stays linear.
    pub linear: bool,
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
    /// What its shaders are built from.
    look: u64,
    /// The attributes' names and formats.
    layout: u64,
    pass: PassKind,
    around: Around,
}

struct Item {
    pipeline: usize,
    material: Arc<Material>,
    geometry: u64,
    instances: Option<Arc<Instances>>,
    world: Mat4,
    order: i32,
    depth: f32,
    /// How far off it is, in steps of twice as far.
    band: i32,
    counted: Option<Arc<Shown>>,
}

struct Draw {
    pipeline: usize,
    geometry: u64,
    instances: Option<(u64, u32)>,
    offsets: [u32; 2],
    /// Which count of what shows it is.
    count: Option<u32>,
}

#[derive(Clone, Copy)]
struct View {
    view: Mat4,
    world: Mat4,
    projection: Mat4,
    near: f32,
    far: f32,
    screen: [f32; 2],
    exposure: f32,
}

/// What a pass draws to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Surface {
    Display,
    /// To be read by shaders.
    Linear,
    /// Linear light, to be tone mapped.
    Whole,
}

struct Attachments {
    size: [u32; 2],
    surface: Surface,
    /// The frame that last drew with them.
    used: u64,
    color: Option<GpuTextureView>,
    depth: GpuTextureView,
    /// The same, to be read.
    deep: GpuTextureView,
    behind: Option<Behind>,
    half: Option<Half>,
    /// The picture before it is tone mapped.
    light: Option<GpuTextureView>,
}

pub struct Renderer {
    device: GpuDevice,
    options: RendererOptions,
    shared: Shared,
    buffers: Buffers,
    textures: Textures,
    uniforms: UniformArena,
    pipelines: Vec<Pipeline>,
    keys: Map<PipelineKey, usize>,
    /// The look of each material that has drawn.
    materials: Map<u64, (u64, Weak<Material>)>,
    layouts: Map<(u64, u64), u64>,
    attachments: Vec<Attachments>,
    prefilter: Option<Prefilter>,
    tone: Option<ToneMap>,
    /// By how many samples there are.
    depths: Map<u32, Copier>,
    counts: Counts,
    half: Option<Copier>,
    half_depth: Option<Copier>,
    /// What lays over a picture what is half its size, by the format and the samples of the picture.
    overlays: Map<(GpuTextureFormat, u32), Overlay>,
    /// Whose depth the materials of half the size read.
    half_behind: Option<([u32; 2], Surface)>,
    /// Whose copies the materials read: their size, and what they are of.
    behind: Option<([u32; 2], Surface)>,
    environment: u64,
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
            environment: TextureRef::new(TextureKind::D2),
            environment_intensity: render_uniform(1.0),
            fog: render_uniform([0.0; 3]),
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
            keys: Map::default(),
            materials: Map::default(),
            layouts: Map::default(),
            attachments: Vec::new(),
            prefilter: None,
            tone: None,
            depths: Map::default(),
            counts: Counts::default(),
            half: None,
            half_depth: None,
            overlays: Map::default(),
            half_behind: None,
            behind: None,
            environment: 0,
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
    /// What it draws to, unless a target is linear.
    pub fn format(&self) -> GpuTextureFormat {
        self.options.format
    }

    /// Gives `name` the texture that shaders reading it see, now or in place of another.
    pub fn bind_texture(&mut self, name: TextureRef, texture: Texture) {
        self.textures.bind(name, texture);
    }
    pub fn unbind_texture(&mut self, name: TextureRef) {
        self.textures.unbind(name);
    }

    /// Lets shaders read these numbers.
    pub fn bind_storage(&mut self, own: &Storage) {
        self.textures.bind_storage(own);
    }
    pub fn unbind_storage(&mut self, name: StorageRef) {
        self.textures.unbind_storage(name);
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
        self.counts.poll();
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
            let view = look_at(at, target, Vec3::Y);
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
        let (haze, fog) = match environment.fog {
            Some(Fog::Linear { color, near, far }) => (color, [near, far, 0.0]),
            Some(Fog::Exponential { color, density }) => (color, [0.0, 0.0, density]),
            None => (Color::BLACK, [0.0; 3]),
        };
        self.shared.fog_color.as_uniform().set(&haze.to_array());
        self.shared.fog.as_uniform().set(&fog);
        if let Some(map) = &environment.map {
            self.shared.environment_intensity.as_uniform().set(&[environment.map_intensity]);
            if self.environment != map.id {
                self.environment = map.id;
                self.textures.bind(self.shared.environment, map.texture.clone());
            }
        }
        let lit_around = environment.map.is_some();
        let surface = match (target.linear, environment.whole) {
            (true, _) => Surface::Linear,
            (_, true) => Surface::Whole,
            _ => Surface::Display,
        };
        let linear = surface != Surface::Display;
        let veil = environment.veil;

        // Decide what to draw.
        let mut stats = FrameStats::default();
        if surface == Surface::Whole {
            let (device, format) = (&self.device, self.options.format);
            if !self.tone.get_or_insert_with(|| ToneMap::new(device, format)).poll() {
                stats.compiling += 1;
            }
        }
        let format = if linear { LINEAR } else { self.options.format };
        let samples = if target.linear { 1 } else { self.options.samples };
        let color_pass = |flipped, half: bool| PassKind {
            color: Some(format),
            depth: (!half).then_some(DEPTH),
            samples: if half { 1 } else { samples },
            flipped,
        };
        let shadow_pass = |flipped| PassKind { color: None, depth: Some(SHADOW_DEPTH), samples: 1, flipped };
        let frustum = Frustum::new(main.projection * main.view);
        let sun_frustum = sun.as_ref().map(|sun| Frustum::new(sun.projection * sun.view));
        let mut wanted = Vec::new();
        scene.visit(|_, object, world| {
            let Some((geometry, material)) = &object.mesh else { return };
            if object.instances.as_ref().is_some_and(|i| i.count() == 0) || geometry.vertex_count() == 0 {
                return;
            }
            let bounds = object.instances.as_ref().and_then(|own| own.bounds()).or(geometry.bounds());
            let seen =
                |frustum: &Frustum| !object.frustum_culled || bounds.is_none_or(|bounds| frustum.sees(bounds, world));
            let flipped = Mat3::from_mat4(*world).determinant() < 0.0;
            let mut want = |pass, around, [depth, far]: [f32; 2]| {
                let item = Item {
                    pipeline: usize::MAX,
                    material: material.clone(),
                    geometry: geometry.id(),
                    instances: object.instances.clone(),
                    world: *world,
                    order: object.render_order,
                    depth,
                    band: far.max(1e-3).log2() as i32,
                    counted: object.occlusion_test.clone(),
                };
                wanted.push((geometry.clone(), item, pass, around));
            };
            if !object.shadow_only && seen(&frustum) {
                let clip = main.projection * main.view * world.w_axis;
                let lit = material.shading != Shading::Basic;
                let shadows = lit && object.receive_shadow && sun.is_some();
                want(
                    color_pass(flipped, material.half_size),
                    Around { shadows, environment: lit && lit_around, veil: veil.map(|own| own.0 as usize) },
                    [clip.z / clip.w, clip.w],
                );
            }
            if object.cast_shadow && !environment.hold_shadows && sun_frustum.as_ref().is_some_and(seen) {
                want(shadow_pass(flipped), Around { shadows: false, environment: false, veil: None }, [0.0; 2]);
            }
        });
        let (mut opaque, mut transparent, mut casters) = (Vec::new(), Vec::new(), Vec::new());
        for (geometry, item, pass, around) in wanted {
            let pipeline = self.pipeline(&geometry, &item.material, item.instances.as_ref(), pass, around, veil);
            let own = &mut self.pipelines[pipeline];
            if !own.poll() {
                stats.compiling += 1;
                continue;
            }
            if own.failed {
                continue;
            }
            self.buffers.upload(&self.device, &geometry);
            if let Some(instances) = &item.instances {
                self.buffers.upload_instances(&self.device, instances);
            }
            let list = match (pass.color, item.material.transparent) {
                (None, _) => &mut casters,
                (_, false) => &mut opaque,
                (_, true) => &mut transparent,
            };
            list.push(Item { pipeline, ..item });
        }
        // Near to far hides pixels early, and one pipeline after another saves the CPU time. Far to near blends right.
        opaque.sort_by_key(|own| (own.order, own.band, own.pipeline, own.geometry));
        transparent.sort_by(|a, b| a.order.cmp(&b.order).then(b.depth.total_cmp(&a.depth)));
        casters.sort_by_key(|item| (item.pipeline, item.geometry));

        // Gather every uniform, then upload them at once.
        self.uniforms.begin();
        let cast = sun.as_ref().filter(|_| !environment.hold_shadows).map(|sun| self.prepare(&casters, sun));
        opaque.append(&mut transparent);
        // What is half the size is laid over all else that comes before the last of it.
        let laid = opaque.iter().rposition(|own| own.material.half_size);
        let laid = laid.map(|last| opaque[..last].iter().filter(|own| !own.material.half_size).count());
        let (small, opaque): (Vec<_>, Vec<_>) = opaque.into_iter().partition(|own| own.material.half_size);
        let half_size = size.map(|v| v as f32 / 2.0);
        let small = self.prepare(&small, &View { screen: half_size, ..main });
        let mut seen = self.prepare(&opaque, &main);
        let mut counted = Vec::new();
        // What a mirror shows, or anything else that shaders read, is no picture.
        for (own, draw) in opaque.iter().zip(&mut seen).filter(|_| !target.linear) {
            if let Some(own) = own.counted.as_ref().filter(|_| counted.len() < MOST) {
                draw.count = Some(counted.len() as u32);
                counted.push(own.clone());
            }
        }
        let count = self.counts.start(&self.device, counted, size[0] as f32 * size[1] as f32 * samples as f32);
        self.uniforms.upload(&self.device);
        let own = self.attach(size, surface);
        // Everything before the first that shows what is behind it is drawn, and copied, on its own.
        let split = seen.iter().position(|draw| self.pipelines[draw.pipeline].shows_behind);
        let split = split.into_iter().chain(laid).min();
        if split.is_some() {
            let device = &self.device;
            if !self.depths.entry(samples).or_insert_with(|| Copier::depth(device, samples)).poll() {
                stats.compiling += 1;
            }
            let attachments = &mut self.attachments[own];
            let made = attachments.behind.is_none();
            let behind = attachments.behind.get_or_insert_with(|| Behind::new(device, size, format));
            if made || self.behind != Some((size, surface)) {
                self.behind = Some((size, surface));
                self.textures.bind(viewport_shared_texture(), behind.color.clone());
                self.textures.bind(viewport_depth_texture(), behind.depth.clone());
            }
        }
        if laid.is_some() {
            let device = &self.device;
            let copier = self.half_depth.get_or_insert_with(|| Copier::half_depth(device));
            let overlay = self.overlays.entry((format, samples));
            let overlay = overlay.or_insert_with(|| Overlay::new(device, format, DEPTH, samples));
            stats.compiling += u32::from(!copier.poll()) + u32::from(!overlay.poll());
            let attachments = &mut self.attachments[own];
            let made = attachments.half.is_none();
            let half = attachments.half.get_or_insert_with(|| Half::new(device, size, format));
            if made || self.half_behind != Some((size, surface)) {
                self.half_behind = Some((size, surface));
                self.textures.bind(half_depth(), half.depth.clone());
            }
        }
        let mut bindable = vec![None; self.pipelines.len()];
        for draw in cast.iter().flatten().chain(&seen).chain(&small) {
            let own = &mut self.pipelines[draw.pipeline];
            bindable[draw.pipeline].get_or_insert_with(|| own.bind(&self.device, &self.uniforms, &self.textures));
        }

        let mut encoder = self.device.create_command_encoder(Some("frame"));
        self.buffers.send(&self.device, &mut encoder);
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
            let (draws, _) = self.draw(&mut pass, cast, &bindable, false);
            stats.shadow_draws = draws;
            pass.end();
        }
        let attachments = &self.attachments[own];
        let encode = |c: f32| if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(0.41666) - 0.055 } as f64;
        let [r, g, b] = environment.background.to_array().map(|c| if linear { c as f64 } else { encode(c) });
        let a = f64::from(environment.background_opacity);
        let [r, g, b] = [r, g, b].map(|c| c * a);
        let picture = attachments.light.as_ref().unwrap_or(target.view);
        let cleared = GpuLoadOp::Clear(GpuColor { r, g, b, a });
        let over = laid.zip(self.overlays.get(&(format, samples)));
        let over = over.zip(attachments.half.as_ref().zip(attachments.behind.as_ref()));
        let mut draw = |encoder: &mut GpuCommandEncoder, range: Range<usize>, picture, first: bool, last: bool| {
            let (view, resolve_target) = match &attachments.color {
                Some(many) => (many, Some(picture)),
                None => (picture, None),
            };
            let store = if last { GpuStoreOp::Discard } else { GpuStoreOp::Store };
            let mut pass = encoder.begin_render_pass(&GpuRenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(GpuRenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target,
                    ops: GpuOperations {
                        load: if first { cleared } else { GpuLoadOp::Load },
                        store: if resolve_target.is_some() { store } else { GpuStoreOp::Store },
                    },
                })],
                depth_stencil_attachment: Some(GpuRenderPassDepthStencilAttachment {
                    view: &attachments.depth,
                    depth_ops: Some(GpuOperations {
                        load: if first { GpuLoadOp::Clear(1.0) } else { GpuLoadOp::Load },
                        store,
                    }),
                    stencil_ops: Some(GpuOperations {
                        load: if first { GpuLoadOp::Clear(0) } else { GpuLoadOp::Load },
                        store,
                    }),
                }),
                occlusion_query_set: count.map(|own| self.counts.set(own)),
                ..Default::default()
            });
            // Those before what is laid over the picture, and those after it.
            let laid = laid.filter(|_| last).unwrap_or(range.end);
            for (after, part) in [(false, range.start..laid), (true, laid..range.end)] {
                if let Some(((_, overlay), (half, behind))) = over.filter(|_| after && last) {
                    overlay.draw(&self.device, &mut pass, half, &behind.depth);
                }
                let (draws, triangles) = self.draw(&mut pass, &seen[part], &bindable, count.is_some());
                stats.draws += draws;
                stats.triangles += triangles;
            }
            pass.end();
        };
        let mut small_draws = (0, 0);
        match split.zip(attachments.behind.as_ref()) {
            Some((at, behind)) => {
                let before = if attachments.color.is_some() { &behind.color.view } else { picture };
                draw(&mut encoder, 0..at, before, true, false);
                if attachments.color.is_none() {
                    let (from, to) = (picture.texture(), &behind.color.texture);
                    encoder.copy_texture_to_texture(from.as_image_copy(), to.as_image_copy(), to.size());
                }
                self.depths[&samples].draw(&self.device, &mut encoder, &attachments.deep, &behind.depth.view);
                if let (Some(half), Some(copier)) =
                    (&attachments.half, self.half_depth.as_ref().filter(|_| laid.is_some()))
                {
                    copier.draw(&self.device, &mut encoder, &behind.depth.view, &half.depth.view);
                    let mut pass = encoder.begin_render_pass(&GpuRenderPassDescriptor {
                        label: Some("half the size"),
                        color_attachments: &[Some(GpuRenderPassColorAttachment {
                            view: &half.color.view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: GpuOperations {
                                load: GpuLoadOp::Clear(GpuColor::TRANSPARENT),
                                store: GpuStoreOp::Store,
                            },
                        })],
                        ..Default::default()
                    });
                    pass.set_viewport(0.0, 0.0, half_size[0], half_size[1], 0.0, 1.0);
                    small_draws = self.draw(&mut pass, &small, &bindable, false);
                    pass.end();
                }
                draw(&mut encoder, at..seen.len(), picture, false, true);
            }
            None => draw(&mut encoder, 0..seen.len(), picture, true, true),
        }
        stats.draws += small_draws.0;
        stats.triangles += small_draws.1;
        if let (Some(light), Some(tone)) = (&attachments.light, &self.tone) {
            tone.draw(&self.device, &mut encoder, light, environment.exposure, target.view);
        }
        if let Some(own) = count {
            self.counts.resolve(own, &mut encoder);
        }
        self.device.queue.submit([encoder.finish()]);
        if let Some(own) = count {
            self.counts.read(own, &self.device);
        }
        self.device.tick();
        stats
    }

    /// `counts` is whether this pass can count what shows.
    fn draw(
        &self,
        pass: &mut GpuRenderPassEncoder,
        draws: &[Draw],
        bindable: &[Option<bool>],
        counts: bool,
    ) -> (u32, u64) {
        let (mut count, mut triangles) = (0, 0);
        let (mut pipeline_now, mut geometry_now) = (usize::MAX, None);
        for draw in draws {
            if bindable[draw.pipeline] != Some(true) {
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
                        Stream::Copies => draw.instances.and_then(|(id, _)| self.buffers.copies(id)),
                        Stream::Missing => None,
                    };
                    pass.set_vertex_buffer(slot as u32, buffer.unwrap_or(&self.zeros), 0);
                }
                if let Some((buffer, format)) = &geometry.index {
                    pass.set_index_buffer(buffer, *format, 0);
                }
            }
            let copies = draw.instances.map_or(1, |(_, count)| count);
            let drawn = &geometry.drawn;
            let count_it = draw.count.filter(|_| counts);
            if let Some(own) = count_it {
                pass.begin_occlusion_query(own);
            }
            match geometry.index {
                Some(_) => pass.draw_indexed(drawn.len() as u32, copies, drawn.start, 0, 0),
                None => pass.draw(drawn.len() as u32, copies, drawn.start, 0),
            }
            if count_it.is_some() {
                pass.end_occlusion_query();
            }
            count += 1;
            triangles += drawn.len() as u64 / 3 * copies as u64;
        }
        (count, triangles)
    }

    /// Writes the uniforms of a pass's draws.
    fn prepare(&mut self, items: &[Item], view: &View) -> Vec<Draw> {
        let mut blocks = Map::default();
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
                    count: None,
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
        around: Around,
        veil: Option<Veil>,
    ) -> usize {
        let shape = (geometry.id(), instances.map_or(0, |i| i.id()));
        let layout = *self.layouts.entry(shape).or_insert_with(|| layout_key(geometry, instances));
        let look = material.look();
        self.materials.entry(material.id()).or_insert_with(|| (look, Arc::downgrade(material)));
        let key = PipelineKey { look, layout, pass, around };
        if let Some(own) = self.keys.get(&key) {
            return *own;
        }
        let mut attributes: HashSet<_> = geometry.attributes().map(|(name, _)| name).collect();
        if let Some(instances) = instances {
            instances.read(|_, own| attributes.extend(own.keys()));
        }
        let context = BuildContext {
            attributes,
            double_sided: material.side == Side::Double,
            back_side: material.side == Side::Back,
            flat_shading: material.flat_shading,
            render_target: pass.color == Some(LINEAR),
            view_position: material.view_position_node,
        };
        let program = match pass.color {
            Some(_) => color_program(material, &self.shared, &context, around, veil),
            None => depth_program(material, &context),
        };
        self.pipelines.push(Pipeline::new(&self.device, program, material, geometry, instances, pass));
        self.keys.insert(key, self.pipelines.len() - 1);
        self.pipelines.len() - 1
    }

    fn attach(&mut self, size: [u32; 2], surface: Surface) -> usize {
        let frame = self.frame;
        self.attachments.retain(|a| a.used + 8 > frame);
        if let Some(at) = self.attachments.iter().position(|a| a.size == size && a.surface == surface) {
            self.attachments[at].used = frame;
            return at;
        }
        let samples = if surface == Surface::Linear { 1 } else { self.options.samples };
        let create = |format, sample_count, read| {
            self.device.create_texture(&GpuTextureDescriptor {
                label: Some("frame"),
                size: GpuExtent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count,
                dimension: GpuTextureDimension::D2,
                format,
                usage: GpuTextureUsage::RENDER_ATTACHMENT | read,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let whole = |own: GpuTexture| own.create_view(&Default::default());
        let none = GpuTextureUsage::empty();
        let format = if surface == Surface::Display { self.options.format } else { LINEAR };
        let color = (samples > 1).then(|| whole(create(format, samples, none)));
        let light = (surface == Surface::Whole)
            .then(|| whole(create(LINEAR, 1, GpuTextureUsage::TEXTURE_BINDING | GpuTextureUsage::COPY_SRC)));
        let depth = create(DEPTH, samples, GpuTextureUsage::TEXTURE_BINDING);
        let deep =
            depth.create_view(&GpuTextureViewDescriptor { aspect: GpuTextureAspect::DepthOnly, ..Default::default() });
        let depth = whole(depth);
        self.attachments.push(Attachments {
            size,
            surface,
            used: frame,
            color,
            depth,
            deep,
            behind: None,
            half: None,
            light,
        });
        self.attachments.len() - 1
    }

    /// `PMREMGenerator.fromScene`: what surrounds the origin of a scene, for materials to reflect.
    /// `None` while its shaders compile, so ask again next frame. `side` is a power of two.
    pub fn prefilter(
        &mut self,
        scene: &mut Scene<Arc<Material>>,
        near: f32,
        far: f32,
        side: u32,
    ) -> Option<EnvironmentMap> {
        let ready = self.prefilter.get_or_insert_with(|| Prefilter::new(&self.device)).poll();
        let projection = Projection::Perspective { fov: 90.0, aspect: 1.0, near, far };
        let mut compiling = 0;
        // The map is upside down: down comes where up would.
        let sides = [
            (Vec3::X, Vec3::Y),
            (-Vec3::Y, Vec3::Z),
            (Vec3::Z, Vec3::Y),
            (-Vec3::X, Vec3::Y),
            (Vec3::Y, -Vec3::Z),
            (-Vec3::Z, Vec3::Y),
        ]
        .map(|(ahead, up)| {
            let texture = Texture::target(&self.device, "side", [side; 2], LINEAR);
            let camera = Camera::looking_up(projection, Vec3::ZERO, ahead, up);
            let target = Target { view: &texture.view, width: side, height: side, linear: true };
            compiling += self.render(scene, &camera, &Environment::default(), target).compiling;
            texture.texture
        });
        if !ready || compiling > 0 {
            return None;
        }
        Some(self.prefilter.as_ref()?.blur(&sides, side))
    }

    /// Frees what the program no longer holds: geometry, and pipelines that no material uses.
    fn sweep(&mut self) {
        self.buffers.sweep();
        self.layouts.clear();
        self.materials.retain(|_, (_, own)| own.strong_count() > 0);
        let looks: HashSet<_> = self.materials.values().map(|(look, _)| *look).collect();
        if self.keys.keys().all(|key| looks.contains(&key.look)) {
            return;
        }
        let mut old: Vec<_> = std::mem::take(&mut self.pipelines).into_iter().map(Some).collect();
        self.keys.retain(|key, index| {
            let kept = looks.contains(&key.look);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ray_passes_through_the_point_it_was_cast_at() {
        let perspective = Projection::Perspective { fov: 42.0, aspect: 1.6, near: 0.1, far: 3000.0 };
        let level = Projection::Orthographic { left: -4.0, right: 4.0, top: 3.0, bottom: -3.0, near: 0.1, far: 100.0 };
        for projection in [perspective, level] {
            let camera = Camera::looking_at(projection, Vec3::new(3.0, 20.0, 9.0), Vec3::new(1.0, 0.0, -2.0));
            let ray = camera.ray(0.4, -0.7);
            let shown = camera.project(ray.origin + ray.direction * 25.0).unwrap();
            assert!((shown.x - 0.4).abs() < 1e-3 && (shown.y + 0.7).abs() < 1e-3, "{shown}");
        }
        let camera = Camera::looking_at(perspective, Vec3::ZERO, Vec3::NEG_Z);
        assert!(camera.project(Vec3::Z).is_none());
    }
}
