//! three.js's `WebGPURenderer` in Rust.
//!
//! Materials map colour to the display as they draw (ACES, then sRGB, then fog), as WebGLRenderer
//! did, unless an [`Environment`] asks for a pass over the finished frame.

mod behind;
mod buffers;
mod dfg;
mod half;
mod lighting;
mod material;
mod occlusion;
mod pipelines;
mod prefilter;
mod quick;
mod renderer;
mod room;
mod surface;
mod textures;
mod tone;

pub use behind::{viewport_depth_texture, viewport_shared_texture};
pub use lighting::MAX_LIGHTS;
pub use material::{Blending, Material, Shading, Side, direct_specular, outgoing_light};
pub use prefilter::EnvironmentMap;
pub use renderer::{Camera, Environment, Fog, FrameStats, Mirror, Renderer, RendererOptions, Target, Veil};
pub use room::room_environment;
pub use textures::{Storage, Texture, TextureOptions, Wrap};
