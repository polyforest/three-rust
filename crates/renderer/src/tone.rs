//! Shows a finished picture of linear light: three.js's ACES filmic curve, then sRGB.

use crate::textures::layout_of;
use three_tsl::TextureKind;
use webgpu::*;

const SHADER: &str = "
@group(0) @binding(0) var<uniform> exposure: vec4f;
@group(0) @binding(1) var light: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  // One triangle over the whole view.
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let into = mat3x3f(0.59719, 0.076, 0.0284, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
  let back = mat3x3f(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
  let own = textureLoad(light, vec2u(at.xy), 0);
  let v = into * (max(own.rgb, vec3f(0.0)) * exposure.x / 0.6);
  let c = saturate(back * ((v * (v + 0.0245786) - 0.000090537) / (v * (v * 0.983729 + 0.432951) + 0.238081)));
  return vec4f(select(pow(c, vec3f(0.41666)) * 1.055 - 0.055, c * 12.92, c <= vec3f(0.0031308)), 1.0);
}";

pub(crate) struct ToneMap {
    layout: GpuBindGroupLayout,
    exposure: GpuBuffer,
    compiling: Option<Promise<Result<GpuRenderPipeline, GpuError>>>,
    pipeline: Option<GpuRenderPipeline>,
}

impl ToneMap {
    pub fn new(device: &GpuDevice, format: GpuTextureFormat) -> Self {
        let entry =
            |binding, ty| GpuBindGroupLayoutEntry { binding, visibility: GpuShaderStage::FRAGMENT, ty, count: None };
        let uniform = GpuBindingType::Buffer {
            ty: GpuBufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor {
            label: Some("tone mapping"),
            entries: &[entry(0, uniform), entry(1, layout_of(TextureKind::D2))],
        });
        let own = layout.clone();
        let compiling = device.create_render_pipeline_async(move |device| {
            let module = device.create_shader_module(Some("tone mapping"), SHADER.to_string());
            device.create_render_pipeline(&GpuRenderPipelineDescriptor {
                label: Some("tone mapping"),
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
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        let exposure = device.create_buffer(&GpuBufferDescriptor {
            label: Some("exposure"),
            size: 16,
            usage: GpuBufferUsage::UNIFORM | GpuBufferUsage::COPY_DST,
            mapped_at_creation: false,
        });
        Self { layout, exposure, compiling: Some(compiling), pipeline: None }
    }

    /// False while the shader is compiling.
    pub fn poll(&mut self) -> bool {
        if let Some(result) = self.compiling.as_ref().and_then(|p| p.try_take()) {
            self.compiling = None;
            match result {
                Ok(pipeline) => self.pipeline = Some(pipeline),
                Err(error) => log::error!("nothing can be tone mapped: {error}"),
            }
        }
        self.compiling.is_none()
    }

    pub fn draw(
        &self,
        device: &GpuDevice,
        encoder: &mut GpuCommandEncoder,
        light: &GpuTextureView,
        exposure: f32,
        to: &GpuTextureView,
    ) {
        device.queue.write_buffer(&self.exposure, 0, bytemuck::cast_slice(&[exposure, 0.0, 0.0, 0.0]));
        let group = device.create_bind_group(&GpuBindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                GpuBindGroupEntry { binding: 0, resource: self.exposure.as_entire_binding() },
                GpuBindGroupEntry { binding: 1, resource: GpuBindingResource::TextureView(light) },
            ],
        });
        let mut pass = encoder.begin_render_pass(&GpuRenderPassDescriptor {
            label: Some("tone mapping"),
            color_attachments: &[Some(GpuRenderPassColorAttachment {
                view: to,
                depth_slice: None,
                resolve_target: None,
                ops: GpuOperations { load: GpuLoadOp::Clear(GpuColor::BLACK), store: GpuStoreOp::Store },
            })],
            ..Default::default()
        });
        if let Some(pipeline) = &self.pipeline {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(3, 1, 0, 0);
        }
        pass.end();
    }
}
