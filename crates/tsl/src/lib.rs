//! three.js's shading language in Rust: expressions that build a graph, compiled to WGSL.
//!
//! ```
//! use three_tsl::*;
//! let tint = uniform([1.0, 0.5, 0.2]);
//! let color = func(|| {
//!     let c = (tint * uv().x()).to_var();
//!     when(uv().y().greater_than(0.5), || c.mul_assign(2));
//!     vec4((c, 1))
//! });
//! ```
//!
//! What differs from TSL in JavaScript:
//! - A [`Node`] is a `Copy` handle to a graph that is never freed, as shaders live as long as the
//!   program. Textures are named by id, so a graph keeps no GPU memory alive.
//! - A shared value is computed where it is first used, and again in any block that can't see that
//!   place. Nothing first used inside a branch is undefined after it.
//! - [`select`] evaluates both sides. Use [`when`] to skip expensive work.

mod accessors;
mod build;
mod flow;
mod functions;
mod node;
mod ty;

pub use accessors::*;
pub use build::{Attribute, Binding, BindingKind, BuildContext, Compute, Program, Render, UniformBlock, UniformSlot};
pub use flow::*;
pub use functions::*;
pub use node::{
    IntoNode, Join, Node, Sample, StorageRef, TextureKind, TextureRef, UniformGroup, UniformRef, UniformSource,
};
pub use ty::{Scalar, Ty};
