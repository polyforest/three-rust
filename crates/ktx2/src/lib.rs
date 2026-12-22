//! `KTX2Loader`: pictures that Basis Universal packed, unpacked into blocks that the GPU samples as they are.
//!
//! [`Picture::read`] does the slow part and can run on any thread. [`Picture::upload`] only copies.

use basisu::{DecodeFlags, TargetFormat, Transcoder};
use std::fmt;
use three_renderer::{Texture, TextureOptions};
use webgpu::{GpuDevice, GpuFeatures, GpuTextureFormat};

/// What a GPU can sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Blocks {
    /// On desktops.
    Bc7,
    /// On phones, and Apple's chips.
    Astc,
    /// Four bytes a pixel, everywhere.
    #[default]
    None,
}

impl Blocks {
    /// Those that the device was asked for with [`Blocks::wanted`].
    pub fn of(device: &GpuDevice) -> Self {
        Self::among(device.features())
    }
    fn among(features: GpuFeatures) -> Self {
        if features.contains(GpuFeatures::TEXTURE_COMPRESSION_BC) {
            Self::Bc7
        } else if features.contains(GpuFeatures::TEXTURE_COMPRESSION_ASTC) {
            Self::Astc
        } else {
            Self::None
        }
    }
    /// What to require of a device, given what its adapter offers.
    pub fn wanted(offered: GpuFeatures) -> GpuFeatures {
        match Self::among(offered) {
            Self::Bc7 => GpuFeatures::TEXTURE_COMPRESSION_BC,
            Self::Astc => GpuFeatures::TEXTURE_COMPRESSION_ASTC,
            Self::None => GpuFeatures::empty(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the picture cannot be read: {}", self.0)
    }
}

impl std::error::Error for Error {}

/// A picture with its smaller levels, ready to upload.
#[derive(Clone, Debug)]
pub struct Picture {
    pub size: [u32; 2],
    pub format: GpuTextureFormat,
    /// Its colours are encoded as sRGB.
    pub srgb: bool,
    /// From the largest.
    pub levels: Vec<Vec<u8>>,
}

/// The transfer function in the file's description of its data: 2 is sRGB.
fn is_srgb(file: &[u8]) -> Option<bool> {
    let at = u32::from_le_bytes(file.get(48..52)?.try_into().ok()?) as usize;
    Some(*file.get(at.checked_add(14)?)? == 2)
}

impl Picture {
    pub fn read(file: &[u8], blocks: Blocks) -> Result<Self, Error> {
        let failed = |error: basisu::Error| Error(format!("{error:?}"));
        let own = Transcoder::new(file).map_err(failed)?;
        let srgb = is_srgb(file).ok_or_else(|| Error("it is cut short".to_owned()))?;
        let (width, height) = own.base_dimensions();
        // WebGPU takes blocks only where the largest level is made of whole ones.
        let whole = width.is_multiple_of(4) && height.is_multiple_of(4);
        let (target, format) = match blocks {
            Blocks::Bc7 if whole => {
                (TargetFormat::Bc7Rgba, [GpuTextureFormat::Bc7RgbaUnorm, GpuTextureFormat::Bc7RgbaUnormSrgb])
            }
            Blocks::Astc if whole => {
                let of = |channel| GpuTextureFormat::Astc { block: webgpu::wgpu::AstcBlock::B4x4, channel };
                let channels = [webgpu::wgpu::AstcChannel::Unorm, webgpu::wgpu::AstcChannel::UnormSrgb];
                (TargetFormat::Astc4x4Rgba, channels.map(of))
            }
            _ => (TargetFormat::Rgba32, [GpuTextureFormat::Rgba8Unorm, GpuTextureFormat::Rgba8UnormSrgb]),
        };
        let level = |level| own.transcode(level, target, DecodeFlags::NONE).map_err(failed);
        let levels = (0..own.level_count().max(1)).map(level).collect::<Result<_, _>>()?;
        Ok(Self { size: [width, height], format: format[usize::from(srgb)], srgb, levels })
    }

    /// `options.srgb` is ignored: the file knows. Rows stay as they are, as three.js leaves them.
    pub fn upload(&self, device: &GpuDevice, label: &str, options: TextureOptions) -> Texture {
        let levels: Vec<&[u8]> = self.levels.iter().map(Vec::as_slice).collect();
        Texture::new(device, label, self.size, self.format, &levels, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damaged_files_are_errors() {
        let mut file = b"\xabKTX 20\xbb\r\n\x1a\n".to_vec();
        assert!(Picture::read(b"", Blocks::Bc7).is_err());
        assert!(Picture::read(&file, Blocks::Bc7).is_err());
        file.resize(200, 0xff);
        assert!(Picture::read(&file, Blocks::None).is_err());
    }

    #[test]
    fn a_device_is_asked_for_what_its_adapter_has() {
        let both = GpuFeatures::TEXTURE_COMPRESSION_BC | GpuFeatures::TEXTURE_COMPRESSION_ASTC;
        assert_eq!(Blocks::wanted(both), GpuFeatures::TEXTURE_COMPRESSION_BC);
        assert_eq!(Blocks::wanted(GpuFeatures::empty()), GpuFeatures::empty());
        assert_eq!(Blocks::among(GpuFeatures::TEXTURE_COMPRESSION_ASTC), Blocks::Astc);
    }
}
