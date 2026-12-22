use crate::{AttributeData, Geometry};
use glam::{Mat4, Quat, Vec3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    /// Of length 1.
    pub direction: Vec3,
}

/// Where a ray meets a shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub point: Vec3,
    /// Of the triangle, whatever its corners say.
    pub normal: Vec3,
    pub distance: f32,
}

impl Ray {
    /// The same ray as seen from inside `frame`. Distances along it stay those of the outside.
    pub fn within(&self, frame: &Mat4) -> Self {
        let inverse = frame.inverse();
        Self { origin: inverse.transform_point3(self.origin), direction: inverse.transform_vector3(self.direction) }
    }

    /// Where it enters the front of a triangle.
    pub fn meets(&self, [a, b, c]: [Vec3; 3]) -> Option<Hit> {
        let (ab, ac) = (b - a, c - a);
        let normal = ab.cross(ac);
        // Twice the area as the ray sees it, below 0 from the front.
        let facing = self.direction.dot(normal);
        if facing >= 0.0 {
            return None;
        }
        let from = self.origin - a;
        let distance = -from.dot(normal) / facing;
        let side = from.cross(self.direction);
        let (u, v) = (-ac.dot(side) / facing, ab.dot(side) / facing);
        let inside = u >= 0.0 && v >= 0.0 && u + v <= 1.0;
        (inside && distance >= 0.0).then(|| Hit {
            point: self.origin + self.direction * distance,
            normal: normal.normalize(),
            distance,
        })
    }
}

impl Geometry {
    /// Its triangles, if its positions are 32-bit floats.
    pub fn triangles(&self) -> impl Iterator<Item = [Vec3; 3]> {
        let points = match self.attribute("position").map(|own| &own.data) {
            Some(AttributeData::F32(own)) => own.as_chunks::<3>().0,
            _ => &[],
        };
        self.corners(points.len()).map(|corners| corners.map(|i| Vec3::from(points[i])))
    }

    fn corners(&self, count: usize) -> impl Iterator<Item = [usize; 3]> {
        let index = self.index().map(|own| own.as_slice());
        let corners = index.map_or(count, <[u32]>::len) / 3;
        (0..corners).map(move |i| [0, 1, 2].map(|k| index.map_or(i * 3 + k, |own| own[i * 3 + k] as usize)))
    }

    /// The nearest place where a ray enters it from outside.
    pub fn hit(&self, ray: &Ray) -> Option<Hit> {
        let bounds = self.bounds()?;
        let to = bounds.center - ray.origin;
        let along = (to.dot(ray.direction) / ray.direction.length_squared()).max(0.0);
        if (to - ray.direction * along).length_squared() > bounds.radius * bounds.radius * 1.0001 {
            return None;
        }
        self.triangles().filter_map(|own| ray.meets(own)).min_by(|a, b| a.distance.total_cmp(&b.distance))
    }

    /// `DecalGeometry`: the part of its surface inside a box, with texture coordinates across the
    /// box's x and y. Its corners aren't shared.
    pub fn decal(&self, at: Vec3, turn: Quat, size: Vec3) -> Self {
        #[derive(Clone, Copy)]
        struct Corner {
            at: Vec3,
            normal: Vec3,
        }
        let read = |name: &str| match self.attribute(name).map(|own| &own.data) {
            Some(AttributeData::F32(own)) => own.as_chunks::<3>().0,
            _ => &[],
        };
        let (points, normals) = (read("position"), read("normal"));
        let half = size.abs() / 2.0;
        let inward = turn.inverse();
        let [mut position, mut normal, mut uv] = [const { Vec::new() }; 3];
        let mut shape = Vec::new();
        for corners in self.corners(points.len()) {
            shape.clear();
            shape.extend(corners.map(|i| Corner {
                at: inward * (Vec3::from(points[i]) - at),
                normal: normals.get(i).map_or(Vec3::ZERO, |own| Vec3::from(*own)),
            }));
            for side in 0..6 {
                let beyond = |own: &Corner| {
                    let along = own.at[side / 2];
                    if side % 2 == 0 { along - half[side / 2] } else { -along - half[side / 2] }
                };
                let whole = std::mem::take(&mut shape);
                for (i, a) in whole.iter().enumerate() {
                    let b = &whole[(i + 1) % whole.len()];
                    let (from, to) = (beyond(a), beyond(b));
                    if from <= 0.0 {
                        shape.push(*a);
                    }
                    if (from <= 0.0) != (to <= 0.0) {
                        let t = from / (from - to);
                        shape.push(Corner { at: a.at.lerp(b.at, t), normal: a.normal.lerp(b.normal, t) });
                    }
                }
            }
            for i in 2..shape.len() {
                for own in [shape[0], shape[i - 1], shape[i]] {
                    position.extend((turn * own.at + at).to_array());
                    normal.extend(own.normal.normalize_or_zero().to_array());
                    uv.extend([0.5 + own.at.x / size.x, 0.5 + own.at.y / size.y]);
                }
            }
        }
        if normals.is_empty() {
            normal.clear();
        }
        Self::new(position, normal, uv, None)
    }
}
