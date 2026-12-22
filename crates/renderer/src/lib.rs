//! three.js's `WebGPURenderer` in Rust.
//!
//! Materials map colour to the display as they draw (ACES, then sRGB, then fog), as WebGLRenderer
//! did, instead of in a pass over the finished frame.

mod buffers;
mod dfg;
mod lighting;
mod material;
mod pipelines;
mod renderer;
mod surface;
mod textures;

pub use lighting::MAX_LIGHTS;
pub use material::{Blending, Material, Shading, Side};
pub use renderer::{Camera, Environment, Fog, FrameStats, Renderer, RendererOptions, Target};
pub use textures::{Texture, TextureOptions, Wrap};
