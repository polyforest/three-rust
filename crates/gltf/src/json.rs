//! The file's own description of itself.

use crate::{Gltf, Node, Primitive, geometry, meshopt};
use serde::Deserialize;
use std::{borrow::Cow, collections::BTreeMap, sync::Arc};
use three_core::{Mat4, Quat, Vec3};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", default)]
#[derive(Default)]
struct Document {
    accessors: Vec<Accessor>,
    buffer_views: Vec<View>,
    meshes: Vec<Mesh>,
    nodes: Vec<OwnNode>,
    materials: Vec<Named>,
    extensions_required: Vec<String>,
}

#[derive(Deserialize)]
struct Named {
    #[serde(default)]
    name: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Accessor {
    buffer_view: Option<usize>,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    #[serde(default)]
    normalized: bool,
    count: usize,
    r#type: String,
    sparse: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct View {
    #[serde(default)]
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
    #[serde(default)]
    extensions: ViewExtensions,
}

#[derive(Deserialize, Default)]
struct ViewExtensions {
    #[serde(rename = "EXT_meshopt_compression")]
    meshopt: Option<Packed>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Packed {
    #[serde(default)]
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    byte_stride: usize,
    count: usize,
    mode: String,
    filter: Option<String>,
}

#[derive(Deserialize)]
struct Mesh {
    primitives: Vec<OwnPrimitive>,
}

#[derive(Deserialize)]
struct OwnPrimitive {
    attributes: BTreeMap<String, usize>,
    indices: Option<usize>,
    material: Option<usize>,
    mode: Option<u32>,
}

#[derive(Deserialize)]
struct OwnNode {
    #[serde(default)]
    name: String,
    mesh: Option<usize>,
    #[serde(default)]
    children: Vec<usize>,
    translation: Option<[f32; 3]>,
    rotation: Option<[f32; 4]>,
    scale: Option<[f32; 3]>,
    matrix: Option<[f32; 16]>,
}

type Read<T> = Result<T, &'static str>;

/// The names three.js gives them.
fn attribute(name: &str) -> Option<&'static str> {
    Some(match name {
        "POSITION" => "position",
        "NORMAL" => "normal",
        "TANGENT" => "tangent",
        "TEXCOORD_0" => "uv",
        "TEXCOORD_1" => "uv1",
        "COLOR_0" => "color",
        "JOINTS_0" => "skinIndex",
        "WEIGHTS_0" => "skinWeight",
        "_WIND" => "_wind",
        _ => return None,
    })
}

pub fn read(glb: &[u8]) -> Read<Gltf> {
    let word = |at: usize| glb.get(at..at + 4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]));
    if !glb.starts_with(b"glTF") || word(4) != Some(2) {
        return Err("it is not a glTF 2 binary");
    }
    let (mut text, mut binary, mut at) = (None, &[][..], 12);
    while let (Some(length), Some(kind)) = (word(at), word(at + 4)) {
        let end = (at + 8).checked_add(length as usize).ok_or("it is cut short")?;
        let chunk = glb.get(at + 8..end).ok_or("it is cut short")?;
        match kind {
            0x4e4f_534a => text = Some(chunk),
            0x004e_4942 => binary = chunk,
            _ => {}
        }
        at = end;
    }
    let document: Document =
        serde_json::from_slice(text.ok_or("it has no description")?).map_err(|_| "its description is damaged")?;
    const KNOWN: [&str; 5] = [
        "EXT_meshopt_compression",
        "KHR_mesh_quantization",
        // These concern materials and pictures.
        "KHR_texture_basisu",
        "EXT_texture_webp",
        "KHR_texture_transform",
    ];
    if document.extensions_required.iter().any(|name| !KNOWN.contains(&name.as_str())) {
        return Err("it needs an extension that is not supported");
    }
    let views = document.buffer_views.iter().map(|view| view.bytes(binary)).collect::<Read<Vec<_>>>()?;
    let meshes = document.meshes.iter().map(|mesh| {
        let primitives = mesh.primitives.iter().map(|own| own.build(&document, &views));
        primitives.collect::<Read<Vec<_>>>()
    });
    let meshes = meshes.collect::<Read<Vec<_>>>()?;

    let count = document.nodes.len();
    let mut parents = vec![0; count];
    for child in document.nodes.iter().flat_map(|node| &node.children) {
        *parents.get_mut(*child).ok_or("a node is missing")? += 1;
    }
    let roots: Vec<usize> = (0..count).filter(|at| parents[*at] == 0).collect();
    // With one parent at most, whatever a root does not reach is a circle.
    let mut reached = roots.clone();
    let mut at = 0;
    while let Some(node) = reached.get(at) {
        reached.extend(&document.nodes[*node].children);
        at += 1;
        if at > count {
            break;
        }
    }
    if parents.iter().any(|parents| *parents > 1) || reached.len() != count {
        return Err("its nodes are not a tree");
    }
    let nodes = document.nodes.into_iter().map(|node| {
        let primitives = match node.mesh {
            Some(mesh) => meshes.get(mesh).ok_or("a mesh is missing")?.clone(),
            None => Vec::new(),
        };
        let (scale, rotation, position) = match &node.matrix {
            Some(matrix) => Mat4::from_cols_array(matrix).to_scale_rotation_translation(),
            None => (
                node.scale.map_or(Vec3::ONE, Vec3::from),
                node.rotation.map_or(Quat::IDENTITY, Quat::from_array),
                node.translation.map_or(Vec3::ZERO, Vec3::from),
            ),
        };
        Ok(Node { name: node.name, position, rotation, scale, children: node.children, primitives })
    });
    Ok(Gltf {
        nodes: nodes.collect::<Read<_>>()?,
        roots,
        materials: document.materials.into_iter().map(|own| own.name).collect(),
    })
}

impl View {
    fn bytes<'a>(&self, binary: &'a [u8]) -> Read<Cow<'a, [u8]>> {
        let slice = |buffer: usize, start: usize, length: usize| {
            let end = start.checked_add(length).filter(|_| buffer == 0);
            end.and_then(|end| binary.get(start..end)).ok_or("some of its data is missing")
        };
        let Some(packed) = &self.extensions.meshopt else {
            return slice(self.buffer, self.byte_offset, self.byte_length).map(Cow::Borrowed);
        };
        let data = slice(packed.buffer, packed.byte_offset, packed.byte_length)?;
        if packed.filter.as_deref().is_some_and(|filter| filter != "NONE") {
            return Err("its vertices are filtered");
        }
        let bytes = match (packed.mode.as_str(), packed.byte_stride) {
            ("ATTRIBUTES", stride) => meshopt::vertices(data, packed.count, stride),
            ("TRIANGLES", 2) => meshopt::triangles(data, packed.count)
                .map(|index| index.iter().flat_map(|v| (*v as u16).to_le_bytes()).collect()),
            ("TRIANGLES", 4) => {
                meshopt::triangles(data, packed.count).map(|index| index.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
            _ => return Err("it is packed in a way that is not supported"),
        };
        bytes.map(Cow::Owned).ok_or("its packed data is damaged")
    }
}

impl Accessor {
    fn components(&self) -> Read<usize> {
        match self.r#type.as_str() {
            "SCALAR" => Ok(1),
            "VEC2" => Ok(2),
            "VEC3" => Ok(3),
            "VEC4" => Ok(4),
            _ => Err("it has numbers of an unknown shape"),
        }
    }

    /// Reads its numbers, each from `N` bytes.
    fn each<const N: usize, T>(
        &self,
        document: &Document,
        views: &[Cow<[u8]>],
        read: impl Fn([u8; N]) -> T,
    ) -> Read<Vec<T>> {
        const MISSING: &str = "some of its data is missing";
        if self.sparse.is_some() {
            return Err("it has sparse data, which is not supported");
        }
        let view = self.buffer_view.ok_or(MISSING)?;
        let data = views.get(view).and_then(|data| data.get(self.byte_offset..)).ok_or(MISSING)?;
        let own = &document.buffer_views[view];
        let size = self.components()? * N;
        let stride = own.extensions.meshopt.as_ref().map(|packed| packed.byte_stride).or(own.byte_stride);
        let stride = stride.filter(|_| self.components() != Ok(1)).unwrap_or(size);
        let end = self.count.checked_sub(1).and_then(|last| last.checked_mul(stride)?.checked_add(size));
        if stride < size || end.is_none_or(|end| end > data.len()) {
            return Err(MISSING);
        }
        let mut out = Vec::with_capacity(self.count * size / N);
        for vertex in data.chunks(stride).take(self.count) {
            out.extend(vertex[..size].as_chunks::<N>().0.iter().map(|bytes| read(*bytes)));
        }
        Ok(out)
    }

    fn floats(&self, document: &Document, views: &[Cow<[u8]>]) -> Read<Vec<f32>> {
        let scale = |most: f32| if self.normalized { most } else { 1.0 };
        let [byte, ubyte, short, ushort] = [127.0, 255.0, 32767.0, 65535.0].map(scale);
        let least = if self.normalized { -1.0 } else { f32::MIN };
        match self.component_type {
            5120 => self.each(document, views, |[v]: [u8; 1]| (f32::from(v as i8) / byte).max(least)),
            5121 => self.each(document, views, |[v]: [u8; 1]| f32::from(v) / ubyte),
            5122 => self.each(document, views, |v| (f32::from(i16::from_le_bytes(v)) / short).max(least)),
            5123 => self.each(document, views, |v| f32::from(u16::from_le_bytes(v)) / ushort),
            5126 => self.each(document, views, f32::from_le_bytes),
            _ => Err("it has numbers of an unknown type"),
        }
    }
}

impl OwnPrimitive {
    fn build(&self, document: &Document, views: &[Cow<[u8]>]) -> Read<Primitive> {
        if self.mode.is_some_and(|mode| mode != 4) {
            return Err("it is not made of triangles");
        }
        let find = |at: usize| document.accessors.get(at).ok_or("some of its data is missing");
        let mut attributes = Vec::new();
        let mut count = None;
        for (name, at) in &self.attributes {
            let Some(name) = attribute(name) else { continue };
            let accessor = find(*at)?;
            if *count.get_or_insert(accessor.count) != accessor.count {
                return Err("its vertices are incomplete");
            }
            attributes.push((name, accessor.floats(document, views)?, accessor.components()? as u8));
        }
        if !attributes.iter().any(|(name, _, size)| *name == "position" && *size == 3) {
            return Err("a mesh has no positions");
        }
        let index = self.indices.map(|at| {
            let accessor = find(at)?;
            let index = match accessor.component_type {
                5121 => accessor.each(document, views, |[v]: [u8; 1]| u32::from(v)),
                5123 => accessor.each(document, views, |v| u32::from(u16::from_le_bytes(v))),
                5125 => accessor.each(document, views, u32::from_le_bytes),
                _ => Err("it has numbers of an unknown type"),
            }?;
            let count = count.unwrap_or(0) as u32;
            if index.iter().any(|v| *v >= count) { Err("a triangle has no such corner") } else { Ok(index) }
        });
        Ok(Primitive { geometry: Arc::new(geometry(attributes, index.transpose()?)), material: self.material })
    }
}
