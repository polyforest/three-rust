//! Reads glTF binaries (`.glb`): the tree of nodes and the geometry of their meshes.
//!
//! Vertices come out as 32-bit floats, whatever they were packed in. Materials are described and
//! pictures come as they were packed: making shaders and textures of them is left to the caller.
//! Animations come out as clips that move the nodes. Cubic splines are not supported.

mod json;
mod meshopt;

use std::{fmt, sync::Arc};
use three_core::{Attribute, AttributeData, Bone, Clip, Geometry, Mat4, Quat, Skeleton, Vec3};

#[derive(Clone, Debug)]
pub struct Gltf {
    pub nodes: Vec<Node>,
    /// The nodes that have no parent.
    pub roots: Vec<usize>,
    pub materials: Vec<Material>,
    pub images: Vec<Image>,
    pub skins: Vec<Skin>,
    /// Their tracks move the nodes.
    pub clips: Vec<Clip>,
}

/// The nodes that move a mesh.
#[derive(Clone, Debug)]
pub struct Skin {
    /// In the order that `skinIndex` counts them.
    pub joints: Vec<usize>,
    /// `boneInverses`, one for each.
    pub inverses: Vec<Mat4>,
}

/// How a surface looks, with the defaults of the format where the file says nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    /// Linear, with opacity.
    pub color: [f32; 4],
    pub metalness: f32,
    pub roughness: f32,
    /// Linear, and brighter than 1 where it glows strongly.
    pub emissive: [f32; 3],
    /// `specularIntensity`.
    pub specular: f32,
    /// How much light passes through, as through glass.
    pub transmission: f32,
    pub normal_scale: f32,
    pub alpha: Alpha,
    pub double_sided: bool,
    pub map: Option<Map>,
    pub normal_map: Option<Map>,
    /// Roughness in green and metalness in blue.
    pub roughness_map: Option<Map>,
    pub emissive_map: Option<Map>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Alpha {
    #[default]
    Opaque,
    /// What is less opaque than this isn't there.
    Mask(f32),
    Blend,
}

/// Which picture lies on a surface, and whether it repeats across and down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Map {
    pub image: usize,
    pub repeats: [bool; 2],
}

/// A picture as the file has it.
#[derive(Clone)]
pub struct Image {
    pub name: String,
    /// `image/ktx2`, `image/webp`, `image/png` or `image/jpeg`.
    pub kind: String,
    pub data: Arc<[u8]>,
}

impl fmt::Debug for Image {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}, {} bytes)", self.name, self.kind, self.data.len())
    }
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
    /// What moves its mesh.
    pub skin: Option<usize>,
}

/// Nodes with the same mesh share its geometry.
#[derive(Clone, Debug)]
pub struct Primitive {
    pub geometry: Arc<Geometry>,
    pub material: Option<usize>,
    /// How far each morph target moves every vertex.
    pub morphs: Vec<Attribute>,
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

    /// The bones of a skin, and which of them each of its joints is, as parents come first here.
    ///
    /// The nodes above its joints are left out, as three.js expects them to stay where they are.
    ///
    /// # Panics
    /// If there is no such skin.
    pub fn skeleton(&self, skin: usize) -> (Skeleton, Vec<usize>) {
        let skin = &self.skins[skin];
        let mut order = Vec::with_capacity(skin.joints.len());
        let mut open: Vec<_> = self.roots.iter().rev().map(|root| (*root, None)).collect();
        while let Some((at, parent)) = open.pop() {
            let node = &self.nodes[at];
            let joint = skin.joints.iter().position(|own| *own == at);
            let own = joint.map(|joint| {
                order.push((joint, parent));
                order.len() - 1
            });
            open.extend(node.children.iter().rev().map(|child| (*child, own.or(parent))));
        }
        let bones = order.iter().map(|(joint, parent)| {
            let node = &self.nodes[skin.joints[*joint]];
            Bone {
                name: node.name.clone(),
                parent: *parent,
                position: node.position,
                rotation: node.rotation,
                inverse: skin.inverses[*joint],
            }
        });
        let bones = bones.collect();
        let mut places = vec![0; order.len()];
        for (at, (joint, _)) in order.iter().enumerate() {
            places[*joint] = at;
        }
        (Skeleton { bones }, places)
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

#[cfg(test)]
mod tests {
    use super::*;
    use three_core::Change;

    fn glb(text: &str, binary: &[u8]) -> Vec<u8> {
        let mut file = b"glTF\x02\0\0\0\0\0\0\0".to_vec();
        for (kind, chunk) in [(0x4e4f_534a_u32, text.as_bytes()), (0x004e_4942, binary)] {
            file.extend((chunk.len() as u32).to_le_bytes());
            file.extend(kind.to_le_bytes());
            file.extend(chunk);
        }
        file
    }

    #[test]
    fn materials_have_their_pictures() {
        let text = r#"{
            "materials": [
                {"name": "plain"},
                {"name": "leaf", "alphaMode": "MASK", "doubleSided": true, "emissiveFactor": [1, 0.5, 0],
                 "pbrMetallicRoughness": {"metallicFactor": 0, "baseColorTexture": {"index": 0}},
                 "normalTexture": {"index": 1, "scale": 0.5},
                 "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 3}}}
            ],
            "textures": [
                {"sampler": 0, "extensions": {"KHR_texture_basisu": {"source": 1}}}, {"source": 0}
            ],
            "samplers": [{"wrapS": 33071}],
            "images": [
                {"mimeType": "image/png", "bufferView": 0}, {"mimeType": "image/ktx2", "bufferView": 1}
            ],
            "bufferViews": [{"byteLength": 2}, {"byteOffset": 2, "byteLength": 3}]
        }"#;
        let own = Gltf::read(&glb(text, b"abcde")).unwrap();
        let [plain, leaf] = &own.materials[..] else { panic!("two materials") };
        assert_eq!((plain.metalness, plain.roughness, plain.color, plain.alpha), (1.0, 1.0, [1.0; 4], Alpha::Opaque));
        assert_eq!((leaf.metalness, leaf.emissive, leaf.normal_scale), (0.0, [3.0, 1.5, 0.0], 0.5));
        assert_eq!((leaf.alpha, leaf.double_sided), (Alpha::Mask(0.5), true));
        assert_eq!(leaf.map, Some(Map { image: 1, repeats: [false, true] }));
        assert_eq!(leaf.normal_map, Some(Map { image: 0, repeats: [true; 2] }));
        assert_eq!(&own.images[1].data[..], b"cde");
    }

    /// A child is listed before its parent, and its joint too.
    #[test]
    fn skins_have_their_bones_in_order() {
        let text = r#"{
            "nodes": [
                {"name": "hand", "translation": [0, 1, 0]}, {"name": "arm", "children": [0], "translation": [2, 0, 0]},
                {"name": "body", "mesh": 0, "skin": 0}
            ],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0}, "targets": [{"POSITION": 0}]
            }]}],
            "skins": [{"joints": [0, 1]}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 1, "type": "VEC3"}],
            "bufferViews": [{"byteLength": 12}]
        }"#;
        let numbers: Vec<u8> = [3.0_f32, 0.0, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let own = Gltf::read(&glb(text, &numbers)).unwrap();
        let body = &own.nodes[2];
        assert_eq!(body.primitives[0].morphs[0].data, AttributeData::F32(vec![3.0, 0.0, 0.0]));
        let (skeleton, joints) = own.skeleton(body.skin.unwrap());
        assert_eq!((skeleton.bones[0].name.as_str(), skeleton.bones[1].parent), ("arm", Some(0)));
        assert_eq!(joints, [1, 0]);
        let rest: Vec<_> = skeleton.bones.iter().map(|own| (own.position, own.rotation)).collect();
        let mut rows = Vec::new();
        skeleton.pose(Mat4::from_translation(Vec3::Z), &rest, &mut rows);
        assert_eq!(rows[3..], [[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]);
    }

    #[test]
    fn animations_move_their_nodes() {
        let text = |shape: &str| {
            format!(
                r#"{{
                    "nodes": [{{}}, {{}}],
                    "animations": [{{"name": "rise",
                        "channels": [{{"sampler": 0, "target": {{"node": 1, "path": "translation"}}}}],
                        "samplers": [{{"input": 0, "output": 1, "interpolation": "{shape}"}}]}}],
                    "accessors": [
                        {{"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR"}},
                        {{"bufferView": 0, "byteOffset": 8, "componentType": 5126, "count": 2, "type": "VEC3"}}
                    ],
                    "bufferViews": [{{"byteLength": 32}}]
                }}"#
            )
        };
        let numbers: Vec<u8> =
            [0.0_f32, 2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let own = Gltf::read(&glb(&text("LINEAR"), &numbers)).unwrap();
        let clip = &own.clips[0];
        assert_eq!((clip.name.as_str(), clip.duration, clip.tracks[0].node), ("rise", 2.0, 1));
        assert_eq!(clip.tracks[0].sample(0.5), Some(Change::Position(Vec3::Y)));
        assert!(Gltf::read(&glb(&text("CUBICSPLINE"), &numbers)).is_err());
    }

    #[test]
    fn a_missing_picture_is_an_error() {
        let text = r#"{"materials": [{"normalTexture": {"index": 0}}], "textures": [{"source": 4}]}"#;
        assert!(Gltf::read(&glb(text, b"")).is_err());
    }
}
