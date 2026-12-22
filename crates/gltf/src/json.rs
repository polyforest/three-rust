//! The file's own description of itself.

use crate::{Alpha, Gltf, Image, Map, Material, Node, Primitive, Skin, geometry, meshopt};
use serde::Deserialize;
use std::{borrow::Cow, collections::BTreeMap, sync::Arc};
use three_core::{Attribute, AttributeData, Clip, Keys, Mat4, Quat, Track, Vec3};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", default)]
#[derive(Default)]
struct Document {
    accessors: Vec<Accessor>,
    buffer_views: Vec<View>,
    meshes: Vec<Mesh>,
    nodes: Vec<OwnNode>,
    materials: Vec<OwnMaterial>,
    textures: Vec<OwnTexture>,
    samplers: Vec<Sampler>,
    images: Vec<OwnImage>,
    skins: Vec<OwnSkin>,
    animations: Vec<OwnAnimation>,
    extensions_required: Vec<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct OwnMaterial {
    name: String,
    pbr_metallic_roughness: Roughness,
    normal_texture: Option<Slot>,
    emissive_texture: Option<Slot>,
    emissive_factor: [f32; 3],
    alpha_mode: String,
    alpha_cutoff: Option<f32>,
    double_sided: bool,
    extensions: MaterialExtensions,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct Roughness {
    base_color_factor: Option<[f32; 4]>,
    metallic_factor: Option<f32>,
    roughness_factor: Option<f32>,
    base_color_texture: Option<Slot>,
    metallic_roughness_texture: Option<Slot>,
}

#[derive(Deserialize)]
struct Slot {
    index: usize,
    scale: Option<f32>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct MaterialExtensions {
    #[serde(rename = "KHR_materials_emissive_strength")]
    glow: Factors,
    #[serde(rename = "KHR_materials_specular")]
    specular: Factors,
    #[serde(rename = "KHR_materials_transmission")]
    transmission: Factors,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct Factors {
    emissive_strength: Option<f32>,
    specular_factor: Option<f32>,
    transmission_factor: Option<f32>,
}

#[derive(Deserialize)]
struct OwnTexture {
    source: Option<usize>,
    sampler: Option<usize>,
    #[serde(default)]
    extensions: BTreeMap<String, serde_json::Value>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct Sampler {
    wrap_s: Option<u32>,
    wrap_t: Option<u32>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct OwnImage {
    name: String,
    mime_type: String,
    buffer_view: Option<usize>,
}

impl OwnMaterial {
    fn build(self, document: &Document) -> Read<Material> {
        let map = |slot: &Option<Slot>| slot.as_ref().map(|own| document.map(own.index)).transpose();
        let (own, extra) = (&self.pbr_metallic_roughness, &self.extensions);
        let glow = extra.glow.emissive_strength.unwrap_or(1.0);
        Ok(Material {
            color: own.base_color_factor.unwrap_or([1.0; 4]),
            metalness: own.metallic_factor.unwrap_or(1.0),
            roughness: own.roughness_factor.unwrap_or(1.0),
            emissive: self.emissive_factor.map(|v| v * glow),
            specular: extra.specular.specular_factor.unwrap_or(1.0),
            transmission: extra.transmission.transmission_factor.unwrap_or(0.0),
            normal_scale: self.normal_texture.as_ref().and_then(|own| own.scale).unwrap_or(1.0),
            alpha: match self.alpha_mode.as_str() {
                "MASK" => Alpha::Mask(self.alpha_cutoff.unwrap_or(0.5)),
                "BLEND" => Alpha::Blend,
                _ => Alpha::Opaque,
            },
            double_sided: self.double_sided,
            map: map(&own.base_color_texture)?,
            normal_map: map(&self.normal_texture)?,
            roughness_map: map(&own.metallic_roughness_texture)?,
            emissive_map: map(&self.emissive_texture)?,
            name: self.name,
        })
    }
}

impl Document {
    fn map(&self, texture: usize) -> Read<Map> {
        const MISSING: &str = "a picture is missing";
        let own = self.textures.get(texture).ok_or(MISSING)?;
        let packed = ["KHR_texture_basisu", "EXT_texture_webp"].iter().find_map(|name| own.extensions.get(*name));
        let packed = packed.and_then(|own| own.get("source")?.as_u64()).map(|at| at as usize);
        let image = packed.or(own.source).filter(|at| *at < self.images.len()).ok_or(MISSING)?;
        let sampler = own.sampler.and_then(|at| self.samplers.get(at));
        // Repeating is what the format does unless told otherwise.
        let repeats = |wrap: Option<u32>| wrap.is_none_or(|own| own != 33071);
        let repeats = sampler.map_or([true; 2], |own| [repeats(own.wrap_s), repeats(own.wrap_t)]);
        Ok(Map { image, repeats })
    }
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
    #[serde(default)]
    targets: Vec<BTreeMap<String, usize>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct OwnSkin {
    joints: Vec<usize>,
    inverse_bind_matrices: Option<usize>,
}

#[derive(Deserialize)]
struct OwnAnimation {
    #[serde(default)]
    name: String,
    channels: Vec<Channel>,
    samplers: Vec<OwnSampler>,
}

#[derive(Deserialize)]
struct Channel {
    sampler: usize,
    target: ChannelTarget,
}

#[derive(Deserialize)]
struct ChannelTarget {
    node: Option<usize>,
    path: String,
}

#[derive(Deserialize)]
struct OwnSampler {
    input: usize,
    output: usize,
    #[serde(default)]
    interpolation: String,
}

#[derive(Deserialize)]
struct OwnNode {
    #[serde(default)]
    name: String,
    mesh: Option<usize>,
    skin: Option<usize>,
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
    let mut document: Document =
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

    let images = document.images.iter().map(|own| {
        let data = own.buffer_view.and_then(|at| views.get(at)).ok_or("a picture is not in the file")?;
        Ok(Image { name: own.name.clone(), kind: own.mime_type.clone(), data: data.as_ref().into() })
    });
    let images = images.collect::<Read<_>>()?;
    let materials = std::mem::take(&mut document.materials);
    let materials = materials.into_iter().map(|own| own.build(&document)).collect::<Read<_>>()?;

    let skins = document.skins.iter().map(|own| own.build(&document, &views)).collect::<Read<Vec<_>>>()?;

    let clips = document.animations.iter().map(|own| own.build(&document, &views)).collect::<Read<Vec<_>>>()?;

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
        if node.skin.is_some_and(|own| own >= skins.len()) {
            return Err("a skin is missing");
        }
        let (scale, rotation, position) = match &node.matrix {
            Some(matrix) => Mat4::from_cols_array(matrix).to_scale_rotation_translation(),
            None => (
                node.scale.map_or(Vec3::ONE, Vec3::from),
                node.rotation.map_or(Quat::IDENTITY, Quat::from_array),
                node.translation.map_or(Vec3::ZERO, Vec3::from),
            ),
        };
        Ok(Node { name: node.name, position, rotation, scale, children: node.children, primitives, skin: node.skin })
    });
    let nodes = nodes.collect::<Read<_>>()?;
    Ok(Gltf { nodes, roots, materials, images, skins, clips })
}

impl OwnAnimation {
    fn build(&self, document: &Document, views: &[Cow<[u8]>]) -> Read<Clip> {
        const MISSING: &str = "some of an animation is missing";
        let find = |at: usize| document.accessors.get(at).ok_or(MISSING);
        let mut tracks = Vec::new();
        for channel in &self.channels {
            let own = self.samplers.get(channel.sampler).ok_or(MISSING)?;
            let Some(node) = channel.target.node else { continue };
            if node >= document.nodes.len() {
                return Err(MISSING);
            }
            let steps = match own.interpolation.as_str() {
                "" | "LINEAR" => false,
                "STEP" => true,
                _ => return Err("it moves along splines, which are not supported"),
            };
            let (times, values) = (find(own.input)?, find(own.output)?);
            let (keys, components) = (values.floats(document, views)?, values.components()?);
            let points = || keys.as_chunks::<3>().0.iter().copied().map(Vec3::from).collect();
            let keys = match (channel.target.path.as_str(), components) {
                ("translation", 3) => Keys::Position(points()),
                ("scale", 3) => Keys::Scale(points()),
                ("rotation", 4) => Keys::Rotation(
                    keys.as_chunks::<4>().0.iter().map(|own| Quat::from_array(*own).normalize()).collect(),
                ),
                // Morph targets are left out.
                ("weights", _) => continue,
                _ => return Err("it moves something in an unknown way"),
            };
            if times.components() != Ok(1) || times.count != values.count {
                return Err(MISSING);
            }
            tracks.push(Track { node, times: times.floats(document, views)?, keys, steps });
        }
        let duration = tracks.iter().filter_map(|own| own.times.last()).copied().fold(0.0, f32::max);
        Ok(Clip { name: self.name.clone(), duration, tracks })
    }
}

impl OwnSkin {
    fn build(&self, document: &Document, views: &[Cow<[u8]>]) -> Read<Skin> {
        const MISSING: &str = "a skin's bones are missing";
        if self.joints.iter().any(|own| *own >= document.nodes.len()) {
            return Err(MISSING);
        }
        let inverses = match self.inverse_bind_matrices {
            None => vec![Mat4::IDENTITY; self.joints.len()],
            Some(at) => {
                let accessor = document.accessors.get(at).filter(|own| own.r#type == "MAT4").ok_or(MISSING)?;
                let numbers = accessor.floats(document, views)?;
                numbers.as_chunks::<16>().0.iter().map(Mat4::from_cols_array).collect()
            }
        };
        if inverses.len() < self.joints.len() {
            Err(MISSING)
        } else {
            Ok(Skin { joints: self.joints.clone(), inverses })
        }
    }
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
        let bytes = match (packed.mode.as_str(), packed.byte_stride) {
            ("ATTRIBUTES", stride) => meshopt::vertices(data, packed.count, stride),
            ("TRIANGLES", 2) => meshopt::triangles(data, packed.count)
                .map(|index| index.iter().flat_map(|v| (*v as u16).to_le_bytes()).collect()),
            ("TRIANGLES", 4) => {
                meshopt::triangles(data, packed.count).map(|index| index.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
            _ => return Err("it is packed in a way that is not supported"),
        };
        let mut bytes = bytes.ok_or("its packed data is damaged")?;
        match (packed.filter.as_deref().unwrap_or("NONE"), packed.byte_stride) {
            ("NONE", _) => {}
            ("QUATERNION", 8) => meshopt::quaternions(&mut bytes),
            ("OCTAHEDRAL", 8) => meshopt::directions(&mut bytes),
            ("OCTAHEDRAL", 4) => meshopt::small_directions(&mut bytes),
            ("EXPONENTIAL", _) => meshopt::exponents(&mut bytes),
            _ => return Err("its numbers are filtered in a way that is not supported"),
        }
        Ok(Cow::Owned(bytes))
    }
}

impl Accessor {
    fn components(&self) -> Read<usize> {
        match self.r#type.as_str() {
            "SCALAR" => Ok(1),
            "VEC2" => Ok(2),
            "VEC3" => Ok(3),
            "VEC4" => Ok(4),
            "MAT4" => Ok(16),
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
        let morphs = self.targets.iter().map(|own| {
            let accessor = find(*own.get("POSITION").ok_or("a morph target has no positions")?)?;
            if accessor.components() != Ok(3) || Some(accessor.count) != count {
                return Err("a morph target is incomplete");
            }
            Ok(Attribute::new(AttributeData::F32(accessor.floats(document, views)?), 3))
        });
        let morphs = morphs.collect::<Read<_>>()?;
        let geometry = Arc::new(geometry(attributes, index.transpose()?));
        Ok(Primitive { geometry, material: self.material, morphs })
    }
}
