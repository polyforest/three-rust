//! three.js's scene graph, cameras, geometry and lights.
//!
//! Objects live in a [`Scene`] and are named by [`ObjectId`], a `Copy` handle that stops working
//! once its object is removed. Maths is [`glam`]'s, with matrices by column as in three.js.

mod animation;
mod camera;
mod color;
mod geometry;
mod instances;
mod rays;
mod scene;
mod shapes;
mod shown;
mod skeleton;
mod solids;

pub use animation::{Change, Clip, Keys, Track};
pub use camera::{Frustum, Projection};
pub use color::Color;
pub use geometry::{Attribute, AttributeData, Bounds, Geometry};
pub use glam::{DVec3, EulerRot, Mat3, Mat4, Quat, Vec2, Vec3, Vec3Swizzles, Vec4};
pub use instances::Instances;
pub use rays::{Hit, Ray};
pub use scene::{Light, Object, ObjectId, Scene, Shadow};
pub use shown::Shown;
pub use skeleton::{Bone, Skeleton};
pub use solids::{Curve, Extrusion, Outline, Path};
