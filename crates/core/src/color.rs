/// A colour in linear light.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

fn to_linear(c: f64) -> f32 {
    (if c < 0.04045 { c * 0.0773993808 } else { (c * 0.9478672986 + 0.0521327014).powf(2.4) }) as f32
}

impl Color {
    pub const WHITE: Self = Self::linear(1.0, 1.0, 1.0);
    pub const BLACK: Self = Self::linear(0.0, 0.0, 0.0);

    pub const fn linear(r: f32, g: f32, b: f32) -> Self {
        Self { r, g, b }
    }

    /// From an sRGB colour written `0x5d8fc4`.
    pub fn hex(rgb: u32) -> Self {
        let part = |shift: u32| to_linear(((rgb >> shift) & 255) as f64 / 255.0);
        Self::linear(part(16), part(8), part(0))
    }

    pub fn lerp(self, to: Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self::linear(mix(self.r, to.r), mix(self.g, to.g), mix(self.b, to.b))
    }

    pub fn scaled(self, by: f32) -> Self {
        Self::linear(self.r * by, self.g * by, self.b * by)
    }

    pub fn to_array(self) -> [f32; 3] {
        [self.r, self.g, self.b]
    }
}
