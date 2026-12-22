//! Reads glTF binaries (`.glb`): the tree of nodes and the geometry of their meshes.
//!
//! Vertices come out as 32-bit floats, whatever they were packed in. Materials are left to the
//! caller, by name. There are no skins, animations, morph targets or pictures yet.

mod json;
mod meshopt;

use std::{fmt, sync::Arc};
use three_core::{Attribute, AttributeData, Geometry, Mat4, Quat, Vec3};

#[derive(Clone, Debug)]
pub struct Gltf {
    pub nodes: Vec<Node>,
    /// The nodes that have no parent.
    pub roots: Vec<usize>,
    /// The names of the materials.
    pub materials: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub children: Vec<usize>,
    /// Its mesh, one for each material.
    pub primitives: Vec<Primitive>,
}

/// Nodes with the same mesh share its geometry.
#[derive(Clone, Debug)]
pub struct Primitive {
    pub geometry: Arc<Geometry>,
    pub material: Option<usize>,
}

/// A mesh as it was modelled, with the places of its nodes worked into its vertices.
#[derive(Clone, Debug)]
pub struct Part {
    pub name: String,
    pub geometry: Arc<Geometry>,
    pub material: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error(&'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the model cannot be read: {}", self.0)
    }
}

impl std::error::Error for Error {}

impl Gltf {
    pub fn read(glb: &[u8]) -> Result<Self, Error> {
        json::read(glb).map_err(Error)
    }

    /// Every mesh, in the order of the nodes.
    pub fn parts(&self) -> Vec<Part> {
        let mut places = vec![Mat4::IDENTITY; self.nodes.len()];
        let mut open = self.roots.clone();
        while let Some(at) = open.pop() {
            let node = &self.nodes[at];
            places[at] *= Mat4::from_scale_rotation_translation(node.scale, node.rotation, node.position);
            for child in &node.children {
                places[*child] = places[at];
                open.push(*child);
            }
        }
        let own = |(node, place): (&Node, Mat4)| -> Vec<Part> {
            let placed = |primitive: &Primitive| Part {
                name: node.name.clone(),
                geometry: if place == Mat4::IDENTITY {
                    primitive.geometry.clone()
                } else {
                    Arc::new(primitive.geometry.transformed(place))
                },
                material: primitive.material,
            };
            node.primitives.iter().map(placed).collect()
        };
        self.nodes.iter().zip(places).flat_map(own).collect()
    }
}

fn geometry(attributes: Vec<(&'static str, Vec<f32>, u8)>, index: Option<Vec<u32>>) -> Geometry {
    let attributes = attributes.into_iter().map(|(name, data, size)| {
        let data = Attribute::new(AttributeData::F32(data), size);
        (name, data)
    });
    Geometry::with_attributes(attributes.collect::<Vec<_>>(), index)
}
