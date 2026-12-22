use std::sync::atomic::{AtomicU32, Ordering};

/// How much of the picture an object takes up, for one that has an
/// [`occlusion_test`](crate::Object::occlusion_test). It is what the GPU counted a few frames ago.
#[derive(Debug)]
pub struct Shown(AtomicU32);

impl Default for Shown {
    fn default() -> Self {
        Self(AtomicU32::new(f32::NAN.to_bits()))
    }
}

impl Shown {
    /// From 0, for nothing of it, to 1. `None` as long as nobody knows.
    pub fn part(&self) -> Option<f32> {
        Some(f32::from_bits(self.0.load(Ordering::Relaxed))).filter(|own| !own.is_nan())
    }
    pub fn set(&self, part: f32) {
        self.0.store(part.to_bits(), Ordering::Relaxed);
    }
    /// It hasn't been drawn for a while, so what is known of it is out of date.
    pub fn forget(&self) {
        self.set(f32::NAN);
    }
}
