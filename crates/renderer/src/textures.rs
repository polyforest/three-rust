use crate::quick::Map;
use std::sync::{LazyLock, Mutex};
use three_tsl::{StorageRef, TextureKind, TextureRef, Ty};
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
    /// Its colours are encoded as sRGB, and read as linear light.
    pub srgb: bool,
}

impl Default for TextureOptions {
    fn default() -> Self {
        Self { wrap: Wrap::Clamp, linear: true, anisotropy: 1, srgb: false }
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
    /// Something to draw into and then read, filtered.
    pub fn target(device: &GpuDevice, label: &str, size: [u32; 2], format: GpuTextureFormat) -> Self {
        Self::layered(device, label, size, format, 1)
    }

    /// The same with smaller levels, which hold nothing yet.
    pub(crate) fn layered(
        device: &GpuDevice,
        label: &str,
        size: [u32; 2],
        format: GpuTextureFormat,
        levels: u32,
    ) -> Self {
        let texture = device.create_texture(&GpuTextureDescriptor {
            label: Some(label),
            size: GpuExtent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: GpuTextureDimension::D2,
            format,
            usage: GpuTextureUsage::TEXTURE_BINDING
                | GpuTextureUsage::RENDER_ATTACHMENT
                | GpuTextureUsage::COPY_SRC
                | GpuTextureUsage::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        Self { texture, view, sampler: sampler(device, TextureOptions::default()) }
    }

    /// Four bytes a pixel, with every smaller level worked out from them. Rows run upwards when
    /// `flip` is on, as three.js uploads pictures.
    ///
    /// # Panics
    /// If there aren't four bytes a pixel.
    pub fn from_rgba(
        device: &GpuDevice,
        label: &str,
        size: [u32; 2],
        pixels: &[u8],
        flip: bool,
        options: TextureOptions,
    ) -> Self {
        assert_eq!(pixels.len(), (size[0] * size[1] * 4) as usize, "four bytes a pixel");
        let row = size[0] as usize * 4;
        let first: Vec<u8> = if flip { pixels.rchunks(row).flatten().copied().collect() } else { pixels.to_vec() };
        let mut levels = vec![first];
        let [mut w, mut h] = size.map(|v| v as usize);
        let average = |four: [u8; 4], shown: bool| {
            if shown && options.srgb {
                to_shown(four.iter().map(|v| LIGHT[usize::from(*v)]).sum::<f32>() / 4.0)
            } else {
                ((four.iter().map(|v| u32::from(*v)).sum::<u32>() + 2) / 4) as u8
            }
        };
        while w > 1 || h > 1 {
            let last = levels.last().unwrap();
            let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
            let mut next = Vec::with_capacity(nw * nh * 4);
            for y in 0..nh {
                for x in 0..nw {
                    let of = |dx: usize, dy: usize| ((y * 2 + dy).min(h - 1) * w + (x * 2 + dx).min(w - 1)) * 4;
                    let four = [of(0, 0), of(1, 0), of(0, 1), of(1, 1)];
                    next.extend((0..4).map(|c| average(four.map(|i| last[i + c]), c < 3)));
                }
            }
            levels.push(next);
            (w, h) = (nw, nh);
        }
        let levels: Vec<&[u8]> = levels.iter().map(|l| &l[..]).collect();
        let format = if options.srgb { GpuTextureFormat::Rgba8UnormSrgb } else { GpuTextureFormat::Rgba8Unorm };
        Self::new(device, label, size, format, &levels, options)
    }

    /// One byte a pixel, with every smaller level worked out from them.
    ///
    /// # Panics
    /// If there isn't one byte for each pixel.
    pub fn from_bytes(
        device: &GpuDevice,
        label: &str,
        size: [u32; 2],
        pixels: Vec<u8>,
        options: TextureOptions,
    ) -> Self {
        assert_eq!(pixels.len(), (size[0] * size[1]) as usize, "one byte a pixel");
        let [mut w, mut h] = size.map(|v| v as usize);
        let mut levels = vec![pixels];
        while w > 1 || h > 1 {
            let last = levels.last().expect("the first");
            let next = [w, h].map(|own| (own / 2).max(1));
            let mean = |i: usize| {
                let [x, y] = [i % next[0] * 2, i / next[0] * 2];
                let [right, below] = [(x + 1).min(w - 1), (y + 1).min(h - 1)];
                let four = [(x, y), (right, y), (x, below), (right, below)];
                ((four.iter().map(|(x, y)| u32::from(last[y * w + x])).sum::<u32>() + 2) / 4) as u8
            };
            let smaller = (0..next[0] * next[1]).map(mean).collect();
            levels.push(smaller);
            [w, h] = next;
        }
        let levels: Vec<_> = levels.iter().map(|own| &own[..]).collect();
        Self::new(device, label, size, GpuTextureFormat::R8Unorm, &levels, options)
    }

    /// `Data3DTexture`: one, two or four bytes for each point of a volume, with every smaller level worked
    /// out from them. Its sides are powers of two.
    ///
    /// # Panics
    /// If the points don't fill it.
    pub fn volume(device: &GpuDevice, label: &str, size: [u32; 3], points: &[u8], options: TextureOptions) -> Self {
        let count = size.iter().product::<u32>() as usize;
        let bytes = points.len() / count;
        let format = match bytes {
            1 => GpuTextureFormat::R8Unorm,
            2 => GpuTextureFormat::Rg8Unorm,
            _ => GpuTextureFormat::Rgba8Unorm,
        };
        assert!(matches!(bytes, 1 | 2 | 4) && points.len() == bytes * count, "as many bytes for each point");
        let extent = GpuExtent3d { width: size[0], height: size[1], depth_or_array_layers: size[2] };
        let texture = device.create_texture(&GpuTextureDescriptor {
            label: Some(label),
            size: extent,
            mip_level_count: size.iter().max().unwrap().ilog2() + 1,
            sample_count: 1,
            dimension: GpuTextureDimension::D3,
            format,
            usage: GpuTextureUsage::TEXTURE_BINDING | GpuTextureUsage::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let mut own = points.to_vec();
        let mut now = size.map(|v| v as usize);
        for level in 0..texture.mip_level_count() {
            let place = GpuTexelCopyTextureInfo {
                texture: &texture,
                mip_level: level,
                origin: GpuOrigin3d::ZERO,
                aspect: GpuTextureAspect::All,
            };
            let [width, height, depth] = now.map(|v| v as u32);
            let layout = GpuTexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * bytes as u32),
                rows_per_image: Some(height),
            };
            device.queue.write_texture(
                place,
                &own,
                layout,
                GpuExtent3d { width, height, depth_or_array_layers: depth },
            );
            let next = now.map(|v| (v / 2).max(1));
            let mut smaller = Vec::with_capacity(next.iter().product::<usize>() * bytes);
            for z in 0..next[2] {
                for y in 0..next[1] {
                    for x in 0..next[0] {
                        for own_byte in 0..bytes {
                            let sum: u32 = (0..8)
                                .map(|k| {
                                    let [x, y, z] = [x * 2 + (k & 1), y * 2 + (k >> 1 & 1), z * 2 + (k >> 2)];
                                    let [x, y, z] = [x.min(now[0] - 1), y.min(now[1] - 1), z.min(now[2] - 1)];
                                    u32::from(own[((z * now[1] + y) * now[0] + x) * bytes + own_byte])
                                })
                                .sum();
                            smaller.push(((sum + 4) / 8) as u8);
                        }
                    }
                }
            }
            (own, now) = (smaller, next);
        }
        let view = texture.create_view(&Default::default());
        Self { texture, view, sampler: sampler(device, options) }
    }

    /// `Data3DTexture` with nothing but its own points, of whatever format. Its sides can have any length.
    ///
    /// # Panics
    /// If the points don't fill it.
    pub fn grid(
        device: &GpuDevice,
        label: &str,
        size: [u32; 3],
        format: GpuTextureFormat,
        points: &[u8],
        options: TextureOptions,
    ) -> Self {
        let bytes = format.block_copy_size(None).expect("a format of colours");
        assert_eq!(points.len(), (size.iter().product::<u32>() * bytes) as usize, "all points of the volume");
        let extent = GpuExtent3d { width: size[0], height: size[1], depth_or_array_layers: size[2] };
        let texture = device.create_texture(&GpuTextureDescriptor {
            label: Some(label),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: GpuTextureDimension::D3,
            format,
            usage: GpuTextureUsage::TEXTURE_BINDING | GpuTextureUsage::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let layout =
            GpuTexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size[0] * bytes), rows_per_image: Some(size[1]) };
        device.queue.write_texture(texture.as_image_copy(), points, layout, extent);
        let view = texture.create_view(&Default::default());
        Self { texture, view, sampler: sampler(device, options) }
    }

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

/// How much light each value of a picture stands for.
static LIGHT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    std::array::from_fn(|v| {
        let v = v as f32 / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    })
});
fn to_shown(light: f32) -> u8 {
    // The value whose light is nearest, without a power for every pixel.
    let above = LIGHT.partition_point(|own| *own < light).min(255);
    let below = above.saturating_sub(1);
    if light - LIGHT[below] < LIGHT[above] - light { below as u8 } else { above as u8 }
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

/// Numbers in GPU memory that shaders read by their place: [`StorageRef::element`].
#[derive(Clone, Debug)]
pub struct Storage {
    pub name: StorageRef,
    pub buffer: GpuBuffer,
}

impl Storage {
    /// Room for `count` values of a type of one, two or four floats.
    pub fn new(device: &GpuDevice, label: &str, ty: Ty, count: u32) -> Self {
        let bytes = u64::from(count) * u64::from(ty.size()) * 4;
        let buffer = device.create_buffer(&GpuBufferDescriptor {
            label: Some(label),
            size: bytes.max(16),
            usage: GpuBufferUsage::STORAGE | GpuBufferUsage::COPY_DST,
            mapped_at_creation: false,
        });
        Self { name: StorageRef::new(ty, count), buffer }
    }
    /// Replaces the first values, before anything else is drawn.
    ///
    /// # Panics
    /// If there is no room for so many.
    pub fn write(&self, device: &GpuDevice, values: &[f32]) {
        device.queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(values));
    }
}

/// Which texture each [`TextureRef`] stands for, and which buffer each [`StorageRef`].
#[derive(Default)]
pub(crate) struct Textures {
    bound: Map<u32, Texture>,
    storage: Map<u32, GpuBuffer>,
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
    pub fn bind_storage(&mut self, own: &Storage) {
        self.storage.insert(own.name.id, own.buffer.clone());
        self.generation += 1;
    }
    pub fn unbind_storage(&mut self, name: StorageRef) {
        self.storage.remove(&name.id);
        self.generation += 1;
    }
    pub fn storage(&self, id: u32) -> Option<&GpuBuffer> {
        self.storage.get(&id)
    }
    pub fn get(&self, id: u32) -> Option<&Texture> {
        let own = self.bound.get(&id);
        if own.is_none() && !std::mem::replace(&mut *self.warned.lock().unwrap(), true) {
            log::warn!("a material reads a texture that isn't bound yet: it isn't drawn until it is");
        }
        own
    }
}

/// Depth to read as a number.
pub(crate) fn plain_depth(device: &GpuDevice, label: &str, size: [u32; 2]) -> Texture {
    let texture = Texture::target(device, label, size, GpuTextureFormat::Depth32Float);
    let sampler = sampler(device, TextureOptions { linear: false, ..Default::default() });
    Texture { sampler, ..texture }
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
