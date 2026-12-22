use crate::Bounds;
use glam::{Mat4, Vec3, Vec4};

/// How a camera flattens the world. Depth runs from 0 (near) to 1 (far), as in WebGPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Projection {
    /// `fov`: the vertical angle in degrees.
    Perspective {
        fov: f32,
        aspect: f32,
        near: f32,
        far: f32,
    },
    Orthographic {
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
        near: f32,
        far: f32,
    },
    /// Any other, such as a mirror's.
    Custom {
        matrix: Mat4,
        near: f32,
        far: f32,
    },
}

impl Projection {
    pub fn matrix(&self) -> Mat4 {
        match *self {
            Self::Custom { matrix, .. } => matrix,
            Self::Perspective { fov, aspect, near, far } => {
                let y = 1.0 / (fov.to_radians() * 0.5).tan();
                let depth = far / (near - far);
                Mat4::from_cols(
                    Vec4::new(y / aspect, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, y, 0.0, 0.0),
                    Vec4::new(0.0, 0.0, depth, -1.0),
                    Vec4::new(0.0, 0.0, depth * near, 0.0),
                )
            }
            Self::Orthographic { left, right, top, bottom, near, far } => {
                let (w, h, d) = (1.0 / (right - left), 1.0 / (top - bottom), 1.0 / (far - near));
                Mat4::from_cols(
                    Vec4::new(2.0 * w, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, 2.0 * h, 0.0, 0.0),
                    Vec4::new(0.0, 0.0, -d, 0.0),
                    Vec4::new(-(right + left) * w, -(top + bottom) * h, -near * d, 1.0),
                )
            }
        }
    }

    pub fn near(&self) -> f32 {
        match *self {
            Self::Perspective { near, .. } | Self::Orthographic { near, .. } | Self::Custom { near, .. } => near,
        }
    }

    pub fn far(&self) -> f32 {
        match *self {
            Self::Perspective { far, .. } | Self::Orthographic { far, .. } | Self::Custom { far, .. } => far,
        }
    }
}

/// What a camera sees, as six planes facing inwards.
#[derive(Clone, Copy, Debug)]
pub struct Frustum([Vec4; 6]);

impl Frustum {
    /// From `projection * view`.
    pub fn new(matrix: Mat4) -> Self {
        let m = matrix.transpose();
        let (x, y, z, w) = (m.x_axis, m.y_axis, m.z_axis, m.w_axis);
        Self([w + x, w - x, w + y, w - y, z, w - z].map(|p| p / p.truncate().length()))
    }

    pub fn sees_sphere(&self, center: Vec3, radius: f32) -> bool {
        self.0.iter().all(|p| p.truncate().dot(center) + p.w >= -radius)
    }

    /// Closer than [`Self::sees`] for what is much longer than it is high.
    pub fn sees_box(&self, min: Vec3, max: Vec3) -> bool {
        self.0.iter().all(|p| {
            let normal = p.truncate();
            // The corner that is furthest inside.
            let corner = Vec3::select(normal.cmpgt(Vec3::ZERO), max, min);
            normal.dot(corner) + p.w >= 0.0
        })
    }

    /// Whether bounds placed by `world` can be seen.
    pub fn sees(&self, bounds: &Bounds, world: &Mat4) -> bool {
        let scale = [world.x_axis, world.y_axis, world.z_axis].map(|a| a.length_squared());
        let largest = scale[0].max(scale[1]).max(scale[2]).sqrt();
        self.sees_sphere(world.transform_point3(bounds.center), bounds.radius * largest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wide_floor_is_only_seen_where_it_is() {
        let projection = Projection::Perspective { fov: 45.0, aspect: 1.5, near: 0.5, far: 2000.0 };
        let view = Mat4::from_rotation_x(1.107) * Mat4::from_translation(Vec3::new(0.0, -60.0, -30.0));
        let frustum = Frustum::new(projection.matrix() * view);
        let floor = |from: f32| [Vec3::new(-6000.0, -1.0, from - 6000.0), Vec3::new(6000.0, 1.0, from)];
        let [ahead, far] = [0.0, -300.0].map(floor);
        assert!(frustum.sees_box(ahead[0], ahead[1]));
        assert!(!frustum.sees_box(far[0], far[1]), "a sphere round it would be in view");
    }
}
