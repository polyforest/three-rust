use glam::{Mat4, Quat, Vec3};

/// The bones that move a skin. Parents come before their children.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skeleton {
    pub bones: Vec<Bone>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    /// Where it is at rest, from its parent.
    pub position: Vec3,
    pub rotation: Quat,
    /// `boneInverse`: from the skin as it was modelled to the bone.
    pub inverse: Mat4,
}

impl Skeleton {
    pub fn find(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|own| own.name == name)
    }

    /// Adds three rows for each bone that take the skin to where a pose has it, as `skinning` reads them. The pose
    /// gives every bone its place and turn from its parent.
    ///
    /// # Panics
    /// If the pose has fewer bones.
    pub fn pose(&self, root: Mat4, pose: &[(Vec3, Quat)], rows: &mut Vec<[f32; 4]>) {
        let mut places: Vec<Mat4> = Vec::with_capacity(self.bones.len());
        for (at, bone) in self.bones.iter().enumerate() {
            let (position, rotation) = pose[at];
            let own = Mat4::from_rotation_translation(rotation, position);
            let place = bone.parent.map_or(root, |parent| places[parent]) * own;
            let moved = place * bone.inverse;
            rows.extend([0, 1, 2].map(|row| moved.row(row).to_array()));
            places.push(place);
        }
    }
}
