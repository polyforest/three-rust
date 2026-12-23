//! What was drawn before a surface that shows it: the picture so far and how deep it is.

use crate::{Texture, prefilter::FORMAT as LINEAR, textures::plain_depth};
use std::sync::LazyLock;
use three_tsl::{TextureKind, TextureRef};
use webgpu::*;

static COLOR: LazyLock<TextureRef> = LazyLock::new(|| TextureRef::new(TextureKind::D2));
static DEPTH: LazyLock<TextureRef> = LazyLock::new(|| TextureRef::new(TextureKind::Depth));

/// `viewportSharedTexture`: what had been drawn when the first material that reads this, or
/// [`viewport_depth_texture`], came to be drawn. Read it at `screen_uv()`. It is linear light if the
/// picture is finished as a [`whole`](crate::Environment::whole) or its target is linear, and what the
/// display shows otherwise. Without multisampling the target must allow being copied from, unless the
/// picture is finished as a whole.
pub fn viewport_shared_texture() -> TextureRef {
    *COLOR
}
/// `viewportDepthTexture`: the depth of that, from 0 near the camera to 1, one sample a pixel. A material of
/// [half the size](crate::Material::half_size) finds one of its own size.
pub fn viewport_depth_texture() -> TextureRef {
    *DEPTH
}

/// Copies of both.
pub(crate) struct Behind {
    pub color: Texture,
    pub depth: Texture,
}

impl Behind {
    pub fn new(device: &GpuDevice, size: [u32; 2], format: GpuTextureFormat) -> Self {
        Self {
            color: Texture::target(device, "behind", size, format),
            depth: plain_depth(device, "depth behind", size),
        }
    }
}

pub(crate) const FULL_VIEW: &str = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}";

/// A pipeline that draws over a whole target from one texture.
pub(crate) struct Copier {
    layout: GpuBindGroupLayout,
    compiling: Option<Promise<Result<GpuRenderPipeline, GpuError>>>,
    pipeline: Option<GpuRenderPipeline>,
}

impl Copier {
    fn new(device: &GpuDevice, code: String, from: GpuBindingType, to: Option<GpuTextureFormat>) -> Self {
        let layout = device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor {
            label: Some("copy"),
            entries: &[GpuBindGroupLayoutEntry {
                binding: 0,
                visibility: GpuShaderStage::FRAGMENT,
                ty: from,
                count: None,
            }],
        });
        let own = layout.clone();
        let compiling = device.create_render_pipeline_async(move |device| {
            let module = device.create_shader_module(Some("copy"), code);
            let targets: Vec<_> = to.iter().map(|format| Some((*format).into())).collect();
            device.create_render_pipeline(&GpuRenderPipelineDescriptor {
                label: Some("copy"),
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
                depth_stencil: to.is_none().then(|| GpuDepthStencilState {
                    format: GpuTextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(GpuCompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(GpuFragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        Self { layout, compiling: Some(compiling), pipeline: None }
    }

    /// Depth, from one sample of many.
    pub fn depth(device: &GpuDevice, samples: u32) -> Self {
        let many = if samples > 1 { "multisampled_" } else { "" };
        let code = format!(
            "@group(0) @binding(0) var picture: texture_depth_{many}2d;{FULL_VIEW}
@fragment fn fs(@builtin(position) at: vec4f) -> @builtin(frag_depth) f32 {{
  return textureLoad(picture, vec2i(at.xy), 0);
}}"
        );
        let from = GpuBindingType::Texture {
            sample_type: GpuTextureSampleType::Depth,
            view_dimension: GpuTextureViewDimension::D2,
            multisampled: samples > 1,
        };
        Self::new(device, code, from, None)
    }

    /// Depth at half its size: by turns the nearest and the furthest of four, so that thin things are found as well as
    /// the gaps between them.
    pub fn half_depth(device: &GpuDevice) -> Self {
        let code = format!(
            "@group(0) @binding(0) var picture: texture_depth_2d;{FULL_VIEW}
@fragment fn fs(@builtin(position) at: vec4f) -> @builtin(frag_depth) f32 {{
  let last = vec2i(textureDimensions(picture)) - 1;
  let own = vec2i(at.xy);
  let a = textureLoad(picture, min(own * 2, last), 0);
  let b = textureLoad(picture, min(own * 2 + vec2i(1, 0), last), 0);
  let c = textureLoad(picture, min(own * 2 + vec2i(0, 1), last), 0);
  let d = textureLoad(picture, min(own * 2 + 1, last), 0);
  return select(max(max(a, b), max(c, d)), min(min(a, b), min(c, d)), ((own.x + own.y) & 1) == 0);
}}"
        );
        Self::new(device, code, crate::textures::layout_of(TextureKind::Depth), None)
    }

    /// A picture at half its size.
    pub fn half(device: &GpuDevice) -> Self {
        let code = format!(
            "@group(0) @binding(0) var picture: texture_2d<f32>;{FULL_VIEW}
@fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {{
  let last = vec2i(textureDimensions(picture)) - 1;
  let own = vec2i(at.xy) * 2;
  return (textureLoad(picture, min(own, last), 0) + textureLoad(picture, min(own + vec2i(1, 0), last), 0)
    + textureLoad(picture, min(own + vec2i(0, 1), last), 0) + textureLoad(picture, min(own + 1, last), 0)) * 0.25;
}}"
        );
        Self::new(device, code, crate::textures::layout_of(TextureKind::D2), Some(LINEAR))
    }

    /// False while the shader is compiling.
    pub fn poll(&mut self) -> bool {
        if let Some(result) = self.compiling.as_ref().and_then(|p| p.try_take()) {
            self.compiling = None;
            match result {
                Ok(pipeline) => self.pipeline = Some(pipeline),
                Err(error) => log::error!("nothing can be copied: {error}"),
            }
        }
        self.compiling.is_none()
    }

    pub fn draw(
        &self,
        device: &GpuDevice,
        encoder: &mut GpuCommandEncoder,
        from: &GpuTextureView,
        to: &GpuTextureView,
    ) {
        let Some(pipeline) = &self.pipeline else { return };
        let group = device.create_bind_group(&GpuBindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[GpuBindGroupEntry { binding: 0, resource: GpuBindingResource::TextureView(from) }],
        });
        let deep = to.texture().format() == GpuTextureFormat::Depth32Float;
        let color = [Some(GpuRenderPassColorAttachment {
            view: to,
            depth_slice: None,
            resolve_target: None,
            ops: GpuOperations { load: GpuLoadOp::Clear(GpuColor::BLACK), store: GpuStoreOp::Store },
        })];
        let mut pass = encoder.begin_render_pass(&GpuRenderPassDescriptor {
            label: Some("copy"),
            color_attachments: if deep { &[] } else { &color },
            depth_stencil_attachment: deep.then_some(GpuRenderPassDepthStencilAttachment {
                view: to,
                depth_ops: Some(GpuOperations { load: GpuLoadOp::Clear(1.0), store: GpuStoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(3, 1, 0, 0);
        pass.end();
    }
}
