use std::{collections::HashMap, sync::Mutex};
use three_tsl::{TextureKind, TextureRef};
use webgpu::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Wrap {
    #[default]
    Clamp,
    Repeat,
    Mirror,
}

#[derive(Clone, Copy, Debug)]
pub struct TextureOptions {
    pub wrap: Wrap,
    pub linear: bool,
    pub anisotropy: u16,
}

impl Default for TextureOptions {
    fn default() -> Self {
        Self { wrap: Wrap::Clamp, linear: true, anisotropy: 1 }
    }
}

/// A texture on the GPU. Shaders name it by its [`TextureRef`].
#[derive(Clone, Debug)]
pub struct Texture {
    pub texture: GpuTexture,
    pub view: GpuTextureView,
    pub sampler: GpuSampler,
}

impl Texture {
    /// Uploads mip levels, largest first, of `format`. Blocks of compressed formats are in rows.
    pub fn new(
        device: &GpuDevice,
        label: &str,
        size: [u32; 2],
        format: GpuTextureFormat,
        levels: &[&[u8]],
        options: TextureOptions,
    ) -> Self {
        let extent = GpuExtent3d { width: size[0], height: size[1], depth_or_array_layers: 1 };
        let texture = device.create_texture(&GpuTextureDescriptor {
            label: Some(label),
            size: extent,
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: GpuTextureDimension::D2,
            format,
            usage: GpuTextureUsage::TEXTURE_BINDING | GpuTextureUsage::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let (block_width, block_height) = format.block_dimensions();
        let block_bytes = format.block_copy_size(None).expect("a colour format");
        for (level, data) in levels.iter().enumerate() {
            let own = extent.mip_level_size(level as u32, GpuTextureDimension::D2).physical_size(format);
            let layout = GpuTexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(own.width / block_width * block_bytes),
                rows_per_image: Some(own.height / block_height),
            };
            let place = GpuTexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: GpuOrigin3d::ZERO,
                aspect: GpuTextureAspect::All,
            };
            device.queue.write_texture(place, data, layout, own);
        }
        let view = texture.create_view(&Default::default());
        Self { texture, view, sampler: sampler(device, options) }
    }
}

fn sampler(device: &GpuDevice, options: TextureOptions) -> GpuSampler {
    let wrap = match options.wrap {
        Wrap::Clamp => GpuAddressMode::ClampToEdge,
        Wrap::Repeat => GpuAddressMode::Repeat,
        Wrap::Mirror => GpuAddressMode::MirrorRepeat,
    };
    let filter = if options.linear { GpuFilterMode::Linear } else { GpuFilterMode::Nearest };
    device.create_sampler(&GpuSamplerDescriptor {
        address_mode_u: wrap,
        address_mode_v: wrap,
        address_mode_w: wrap,
        mag_filter: filter,
        min_filter: filter,
        mipmap_filter: if options.linear { wgpu::MipmapFilterMode::Linear } else { wgpu::MipmapFilterMode::Nearest },
        anisotropy_clamp: if options.linear { options.anisotropy.max(1) } else { 1 },
        ..Default::default()
    })
}

/// Which texture each [`TextureRef`] stands for.
#[derive(Default)]
pub(crate) struct Textures {
    bound: HashMap<u32, Texture>,
    /// Moves when a binding does, so bind groups follow.
    pub generation: u64,
    warned: Mutex<bool>,
}

impl Textures {
    pub fn bind(&mut self, name: TextureRef, texture: Texture) {
        self.bound.insert(name.id, texture);
        self.generation += 1;
    }
    pub fn unbind(&mut self, name: TextureRef) {
        self.bound.remove(&name.id);
        self.generation += 1;
    }
    pub fn get(&self, id: u32) -> Option<&Texture> {
        let own = self.bound.get(&id);
        if own.is_none() && !std::mem::replace(&mut *self.warned.lock().unwrap(), true) {
            log::warn!("a material reads a texture that isn't bound yet: it isn't drawn until it is");
        }
        own
    }
}

pub(crate) fn shadow_map(device: &GpuDevice, size: [u32; 2]) -> Texture {
    let texture = device.create_texture(&GpuTextureDescriptor {
        label: Some("shadow map"),
        size: GpuExtent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: GpuTextureDimension::D2,
        format: GpuTextureFormat::Depth32Float,
        usage: GpuTextureUsage::TEXTURE_BINDING | GpuTextureUsage::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let sampler = device.create_sampler(&GpuSamplerDescriptor {
        mag_filter: GpuFilterMode::Linear,
        min_filter: GpuFilterMode::Linear,
        compare: Some(GpuCompareFunction::LessEqual),
        ..Default::default()
    });
    let view = texture.create_view(&Default::default());
    Texture { texture, view, sampler }
}

pub(crate) fn layout_of(kind: TextureKind) -> GpuBindingType {
    let texture =
        |sample_type, view_dimension| GpuBindingType::Texture { sample_type, view_dimension, multisampled: false };
    let color = GpuTextureSampleType::Float { filterable: true };
    match kind {
        TextureKind::D2 => texture(color, GpuTextureViewDimension::D2),
        TextureKind::D2Array => texture(color, GpuTextureViewDimension::D2Array),
        TextureKind::D3 => texture(color, GpuTextureViewDimension::D3),
        TextureKind::Cube => texture(color, GpuTextureViewDimension::Cube),
        TextureKind::Shadow | TextureKind::Depth => texture(GpuTextureSampleType::Depth, GpuTextureViewDimension::D2),
        TextureKind::ShadowArray => texture(GpuTextureSampleType::Depth, GpuTextureViewDimension::D2Array),
        TextureKind::StorageArray => GpuBindingType::StorageTexture {
            access: GpuStorageTextureAccess::WriteOnly,
            format: GpuTextureFormat::Rgba16Float,
            view_dimension: GpuTextureViewDimension::D2Array,
        },
    }
}
