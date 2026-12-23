use crate::{
    Blending, Material, Side,
    behind::{viewport_depth_texture, viewport_shared_texture},
    buffers::{UniformArena, format},
    half::half_depth,
    textures::{Textures, layout_of},
};
use std::{
    collections::HashMap,
    future::Future,
    sync::Arc,
    task::{Context, Poll, Waker},
};
use three_core::{Geometry, Instances};
use three_tsl::{BindingKind, Program, UniformBlock, UniformSource};
use webgpu::*;

/// Something the renderer works out for shaders.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Known {
    ScreenSize,
    CameraView,
    CameraWorld,
    CameraProjection,
    CameraProjectionInverse,
    CameraPosition,
    CameraNear,
    CameraFar,
    Exposure,
    ModelWorld,
    ModelView,
    ModelNormal,
}

pub(crate) enum Source {
    Value(three_tsl::UniformRef),
    Material(&'static str, usize),
    Known(Known),
}

/// A block's slots, with names looked up once instead of for every draw.
pub(crate) struct Block {
    pub slots: Vec<(usize, Source)>,
    pub size: u32,
}

impl Block {
    fn new(block: &UniformBlock) -> Self {
        let slots = block.slots.iter().map(|slot| {
            let source = match slot.uniform.source() {
                UniformSource::Value => Source::Value(slot.uniform),
                UniformSource::Material(name) => Source::Material(name, slot.uniform.ty().size() as usize),
                UniformSource::Builtin(name) => Source::Known(match name {
                    "screenSize" => Known::ScreenSize,
                    "cameraViewMatrix" => Known::CameraView,
                    "cameraWorldMatrix" => Known::CameraWorld,
                    "cameraProjectionMatrix" => Known::CameraProjection,
                    "cameraProjectionMatrixInverse" => Known::CameraProjectionInverse,
                    "cameraPosition" => Known::CameraPosition,
                    "cameraNear" => Known::CameraNear,
                    "cameraFar" => Known::CameraFar,
                    "toneMappingExposure" => Known::Exposure,
                    "modelWorldMatrix" => Known::ModelWorld,
                    "modelViewMatrix" => Known::ModelView,
                    "modelNormalMatrix" => Known::ModelNormal,
                    other => panic!("the renderer doesn't know {other}"),
                }),
            };
            (slot.offset as usize, source)
        });
        Self { slots: slots.collect(), size: block.size }
    }
}

/// Where a vertex buffer comes from.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Stream {
    Geometry(&'static str),
    /// Everything about the copies.
    Copies,
    /// The geometry has no such attribute: zeros.
    Missing,
}

pub(crate) struct Pipeline {
    compiling: Option<Promise<Result<GpuRenderPipeline, GpuError>>>,
    pub ready: Option<GpuRenderPipeline>,
    pub failed: bool,
    pub render: Block,
    pub object: Block,
    pub streams: Vec<Stream>,
    /// It reads what was drawn before it.
    pub shows_behind: bool,
    half: bool,
    program: Program,
    layouts: [GpuBindGroupLayout; 3],
    groups: Option<([GpuBindGroup; 3], (u64, u64))>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct PassKind {
    pub color: Option<GpuTextureFormat>,
    /// None at half the size, where nothing is hidden.
    pub depth: Option<GpuTextureFormat>,
    pub samples: u32,
    /// Mirrored objects show their other side.
    pub flipped: bool,
}

impl Pipeline {
    pub fn new(
        device: &GpuDevice,
        program: Program,
        material: &Material,
        geometry: &Arc<Geometry>,
        instances: Option<&Arc<Instances>>,
        pass: PassKind,
    ) -> Self {
        log::debug!(
            "a new shader for {:?}: {} vertices, {} textures, {:?}",
            pass,
            geometry.vertex_count(),
            program.bindings.len(),
            geometry.attributes().map(|own| own.0).collect::<Vec<_>>()
        );
        let block = |size: u32, visibility| {
            let entry = GpuBindGroupLayoutEntry {
                binding: 0,
                visibility,
                ty: GpuBindingType::Buffer {
                    ty: GpuBufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(size as u64),
                },
                count: None,
            };
            let entries = [entry];
            device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor {
                label: None,
                entries: if size > 0 { &entries } else { &[] },
            })
        };
        // Browsers hold that depth isn't filtered.
        let is_depth = |id| {
            program.bindings.iter().any(|own| {
                matches!(own.kind, BindingKind::Texture(own) if own.id == id && own.kind == three_tsl::TextureKind::Depth)
            })
        };
        let resources: Vec<_> = program
            .bindings
            .iter()
            .map(|b| {
                let mut visibility = GpuShaderStage::empty();
                visibility.set(GpuShaderStage::VERTEX, b.vertex);
                visibility.set(GpuShaderStage::FRAGMENT, b.fragment);
                let ty = match b.kind {
                    BindingKind::Texture(texture) => layout_of(texture.kind),
                    BindingKind::Sampler { compares: true, .. } => {
                        GpuBindingType::Sampler(GpuSamplerBindingType::Comparison)
                    }
                    BindingKind::Sampler { texture, .. } if is_depth(texture) => {
                        GpuBindingType::Sampler(GpuSamplerBindingType::NonFiltering)
                    }
                    BindingKind::Sampler { .. } => GpuBindingType::Sampler(GpuSamplerBindingType::Filtering),
                    BindingKind::Storage { .. } => GpuBindingType::Buffer {
                        ty: GpuBufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                };
                GpuBindGroupLayoutEntry { binding: b.binding, visibility, ty, count: None }
            })
            .collect();
        let layouts = [
            block(program.render.size, GpuShaderStage::VERTEX_FRAGMENT),
            block(program.object.size, GpuShaderStage::VERTEX_FRAGMENT),
            device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor { label: None, entries: &resources }),
        ];

        let (mut streams, mut buffers) = (Vec::new(), Vec::new());
        let (mut copied, mut missing) = (Vec::new(), Vec::new());
        let mut offsets = HashMap::new();
        let mut copy = 0;
        if let Some(instances) = instances {
            instances.read(|_, all| {
                for (name, own) in all {
                    let (format, size) = format(own);
                    offsets.insert(*name, (format, copy));
                    copy += size;
                }
            });
        }
        for own in &program.attributes {
            let at = |format, offset| GpuVertexAttribute { format, offset, shader_location: own.location };
            match (offsets.get(own.name), geometry.attribute(own.name)) {
                (Some((format, offset)), _) => copied.push(at(*format, *offset)),
                (None, Some(data)) => {
                    let (format, stride) = format(data);
                    streams.push(Stream::Geometry(own.name));
                    buffers.push((stride, GpuVertexStepMode::Vertex, vec![at(format, 0)]));
                }
                (None, None) => missing.push(at(GpuVertexFormat::Float32x4, 0)),
            }
        }
        for (stream, stride, step, own) in [
            (Stream::Copies, copy, GpuVertexStepMode::Instance, copied),
            (Stream::Missing, 0, GpuVertexStepMode::Vertex, missing),
        ] {
            if !own.is_empty() {
                streams.push(stream);
                buffers.push((stride, step, own));
            }
        }

        let wgsl = program.wgsl.clone();
        let has_fragment = program.has_fragment;
        let depth_only = pass.color.is_none();
        let front_face = if pass.flipped { GpuFrontFace::Cw } else { GpuFrontFace::Ccw };
        let cull_mode = match material.side {
            Side::Double => None,
            // Shadows come from the faces a light can't see, as in three.js, which hides acne.
            Side::Front if depth_only => Some(GpuCullMode::Front),
            Side::Back if depth_only => Some(GpuCullMode::Back),
            Side::Front => Some(GpuCullMode::Back),
            Side::Back => Some(GpuCullMode::Front),
        };
        let blend =
            (material.transparent || material.blending != Blending::Normal).then(|| blending(material.blending));
        let depth_write = depth_only || material.depth_write;
        let depth_compare =
            if depth_only || material.depth_test { GpuCompareFunction::LessEqual } else { GpuCompareFunction::Always };
        let (slope_scale, constant) = if depth_only { (0.0, 0) } else { material.depth_offset };
        let bias = GpuDepthBiasState { constant, slope_scale, clamp: 0.0 };
        let own_layouts = layouts.clone();
        let compiling = device.create_render_pipeline_async(move |device| {
            let module = device.create_shader_module(None, wgsl);
            report(&module);
            let layout = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &own_layouts.each_ref().map(Some),
                immediate_size: 0,
            });
            let vertex: Vec<_> = buffers
                .iter()
                .map(|(stride, step, attributes)| {
                    Some(GpuVertexBufferLayout { array_stride: *stride, step_mode: *step, attributes })
                })
                .collect();
            let targets: Vec<_> = pass
                .color
                .iter()
                .map(|format| Some(GpuColorTargetState { format: *format, blend, write_mask: GpuColorWrite::ALL }))
                .collect();
            device.create_render_pipeline(&GpuRenderPipelineDescriptor {
                label: None,
                layout: Some(&layout),
                vertex: GpuVertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &vertex,
                },
                primitive: GpuPrimitiveState { front_face, cull_mode, ..Default::default() },
                depth_stencil: pass.depth.map(|format| GpuDepthStencilState {
                    format,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(depth_compare),
                    stencil: Default::default(),
                    bias,
                }),
                multisample: GpuMultisampleState { count: pass.samples, ..Default::default() },
                fragment: has_fragment.then(|| GpuFragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        let behind = [viewport_shared_texture().id, viewport_depth_texture().id];
        let shows_behind =
            program.bindings.iter().any(|b| matches!(b.kind, BindingKind::Texture(own) if behind.contains(&own.id)));
        Self {
            compiling: Some(compiling),
            ready: None,
            failed: false,
            render: Block::new(&program.render),
            object: Block::new(&program.object),
            streams,
            shows_behind,
            half: pass.depth.is_none(),
            program,
            layouts,
            groups: None,
        }
    }

    /// Takes the pipeline if it has compiled. False while it is still compiling.
    pub fn poll(&mut self) -> bool {
        if let Some(result) = self.compiling.as_ref().and_then(|p| p.try_take()) {
            self.compiling = None;
            match result {
                Ok(pipeline) => self.ready = Some(pipeline),
                Err(error) => {
                    log::error!("a material's shader failed: {error}\n{}", self.program.wgsl);
                    self.failed = true;
                }
            }
        }
        self.compiling.is_none()
    }

    /// Brings the bind groups up to date. False if a texture isn't there yet.
    pub fn bind(&mut self, device: &GpuDevice, uniforms: &UniformArena, textures: &Textures) -> bool {
        let now = (uniforms.generation, textures.generation);
        if self.groups.as_ref().is_some_and(|(_, then)| *then == now) {
            return true;
        }
        let deep = viewport_depth_texture().id;
        let named = |id| if self.half && id == deep { half_depth().id } else { id };
        let mut entries = Vec::new();
        for b in &self.program.bindings {
            let resource = match b.kind {
                BindingKind::Texture(texture) => {
                    let Some(own) = textures.get(named(texture.id)) else { return false };
                    GpuBindingResource::TextureView(&own.view)
                }
                BindingKind::Sampler { texture, .. } => {
                    let Some(own) = textures.get(named(texture)) else { return false };
                    GpuBindingResource::Sampler(&own.sampler)
                }
                BindingKind::Storage { buffer, .. } => {
                    let Some(own) = textures.storage(buffer.id) else { return false };
                    GpuBindingResource::Buffer(own.as_entire_buffer_binding())
                }
            };
            entries.push(GpuBindGroupEntry { binding: b.binding, resource });
        }
        let block = |layout, size: u32| {
            let entry = GpuBindGroupEntry {
                binding: 0,
                resource: GpuBindingResource::Buffer(GpuBufferBinding {
                    buffer: &uniforms.buffer,
                    offset: 0,
                    size: std::num::NonZeroU64::new(size as u64),
                }),
            };
            let entries = [entry];
            let entries = if size > 0 { &entries[..] } else { &[] };
            device.create_bind_group(&GpuBindGroupDescriptor { label: None, layout, entries })
        };
        let groups = [
            block(&self.layouts[0], self.render.size),
            block(&self.layouts[1], self.object.size),
            device.create_bind_group(&GpuBindGroupDescriptor {
                label: None,
                layout: &self.layouts[2],
                entries: &entries,
            }),
        ];
        self.groups = Some((groups, now));
        true
    }

    pub fn groups(&self) -> &[GpuBindGroup; 3] {
        &self.groups.as_ref().expect("bound before drawing").0
    }
}

pub(crate) fn blending(kind: Blending) -> GpuBlendState {
    use GpuBlendFactor::*;
    let add = |src_factor, dst_factor| GpuBlendComponent { src_factor, dst_factor, operation: GpuBlendOperation::Add };
    match kind {
        Blending::Normal => GpuBlendState { color: add(SrcAlpha, OneMinusSrcAlpha), alpha: add(One, OneMinusSrcAlpha) },
        Blending::Additive => GpuBlendState { color: add(SrcAlpha, One), alpha: add(One, One) },
        Blending::Premultiplied => {
            GpuBlendState { color: add(One, OneMinusSrcAlpha), alpha: add(One, OneMinusSrcAlpha) }
        }
        Blending::Multiply => GpuBlendState { color: add(Dst, OneMinusSrcAlpha), alpha: add(Zero, One) },
    }
}

/// Logs what the compiler has against a shader, since the error that follows only says that it has something.
fn report(module: &GpuShaderModule) {
    let info = std::pin::pin!(module.get_compilation_info());
    // Natively it's there at once.
    if let Poll::Ready(info) = info.poll(&mut Context::from_waker(Waker::noop())) {
        for own in info.messages {
            log::error!("{:?} at {:?}: {}", own.message_type, own.location, own.message);
        }
    }
}
