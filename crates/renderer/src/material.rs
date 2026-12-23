use crate::quick::Map;
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::{
        OnceLock, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};
use three_core::Color;
use three_tsl::{Node, Ty, property};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Side {
    #[default]
    Front,
    Back,
    Double,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Blending {
    #[default]
    Normal,
    Additive,
    Multiply,
    /// Its colour already has its opacity in it, and light may be added on top.
    Premultiplied,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Shading {
    /// `MeshBasicMaterial`: its own colour, unlit.
    Basic,
    /// `MeshLambertMaterial`: matt, and lit by lights alone, not by what is around.
    Lambert,
    /// Matt, and lit by what is around too.
    Matt,
    /// `MeshStandardMaterial`.
    #[default]
    Standard,
}

/// How a mesh looks. The nodes and settings are fixed once it draws; its numbers (`color`,
/// `roughness` and any others) can change at any time.
pub struct Material {
    id: u64,
    pub shading: Shading,
    pub side: Side,
    pub transparent: bool,
    pub blending: Blending,
    pub depth_test: bool,
    pub depth_write: bool,
    pub fog: bool,
    /// Drawn at half the size each way, which takes a quarter of the time, and then laid over the picture along the
    /// edges of what stands in it. For what is soft and takes long. All of these are laid over together, where the last
    /// of them would be drawn. Nothing hides them, so they have to find how deep the picture is by themselves, and they
    /// need [`Blending::Premultiplied`].
    pub half_size: bool,
    /// Drawn through the tone curve. Off for colours meant for the display.
    pub tone_mapped: bool,
    /// Its colour is what the display shows, already encoded: added glows, for example.
    pub encoded: bool,
    pub alpha_test: bool,
    pub vertex_colors: bool,
    /// Lit by its faces, whatever its normals.
    pub flat_shading: bool,
    /// Statements that move `position_local` and `normal_local`.
    pub position_node: Option<Node>,
    /// The vertex in view space, in place of where the object puts it: `face_camera()` for sprites.
    pub view_position_node: Option<Node>,
    /// The vertex in clip space, in place of the usual projection.
    pub vertex_node: Option<Node>,
    /// The depth of each fragment, from 0 near the camera to 1, in place of the surface's.
    pub depth_node: Option<Node>,
    /// In place of `color`: three components or four.
    pub color_node: Option<Node>,
    pub opacity_node: Option<Node>,
    /// In view space.
    pub normal_node: Option<Node>,
    pub roughness_node: Option<Node>,
    pub metalness_node: Option<Node>,
    pub emissive_node: Option<Node>,
    pub ambient_occlusion_node: Option<Node>,
    /// The light that leaves the surface, in place of [`outgoing_light`], which it can read.
    pub output_node: Option<Node>,
    /// Fragments where this is false aren't drawn, nor cast a shadow.
    pub mask_node: Option<Node>,
    /// Its shadow is that of all of it, whatever `mask_node` says.
    pub whole_shadow: bool,
    /// `polygonOffsetFactor` and `polygonOffsetUnits`: below 0 brings it closer in depth.
    pub depth_offset: (f32, i32),
    look: OnceLock<u64>,
    values: RwLock<Map<&'static str, [f32; 4]>>,
}

/// What an `output_node` has to work with: the light that would have left the surface.
pub fn outgoing_light() -> Node {
    property("outgoingLight", Ty::VEC3)
}
/// How much of that is lights shining back from it.
pub fn direct_specular() -> Node {
    property("directSpecular", Ty::VEC3)
}

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Another material that looks the same, to change without touching the first.
impl Clone for Material {
    fn clone(&self) -> Self {
        Self { id: next_id(), look: OnceLock::new(), values: RwLock::new(self.values.read().unwrap().clone()), ..*self }
    }
}

impl Default for Material {
    fn default() -> Self {
        let values = Map::from_iter([
            ("color", [1.0; 4]),
            ("opacity", [1.0; 4]),
            ("roughness", [1.0; 4]),
            ("metalness", [0.0; 4]),
            ("emissive", [0.0; 4]),
            ("alphaTest", [0.0; 4]),
        ]);
        Self {
            id: next_id(),
            shading: Shading::Standard,
            side: Side::Front,
            transparent: false,
            blending: Blending::Normal,
            depth_test: true,
            depth_write: true,
            fog: true,
            half_size: false,
            tone_mapped: true,
            encoded: false,
            alpha_test: false,
            vertex_colors: false,
            flat_shading: false,
            position_node: None,
            view_position_node: None,
            vertex_node: None,
            depth_node: None,
            color_node: None,
            opacity_node: None,
            normal_node: None,
            roughness_node: None,
            metalness_node: None,
            emissive_node: None,
            ambient_occlusion_node: None,
            output_node: None,
            mask_node: None,
            whole_shadow: false,
            depth_offset: (0.0, 0),
            look: OnceLock::new(),
            values: RwLock::new(values),
        }
    }
}

impl Material {
    pub fn standard(color: Color, roughness: f32, metalness: f32) -> Self {
        let material = Self::default();
        material.set_color("color", color);
        material.set("roughness", roughness);
        material.set("metalness", metalness);
        material
    }
    pub fn basic(color: Color) -> Self {
        let material = Self { shading: Shading::Basic, ..Self::default() };
        material.set_color("color", color);
        material
    }
    /// Changes settings and nodes while the material is being made:
    /// `Material::basic(color).with(|m| m.fog = false)`.
    pub fn with(mut self, change: impl FnOnce(&mut Self)) -> Self {
        change(&mut self);
        self
    }
    pub fn id(&self) -> u64 {
        self.id
    }
    /// The same for materials that differ in nothing but their numbers, which share their shaders.
    pub(crate) fn look(&self) -> u64 {
        *self.look.get_or_init(|| {
            let mut hasher = DefaultHasher::new();
            (self.shading, self.side, self.blending, self.depth_offset.0.to_bits(), self.depth_offset.1)
                .hash(&mut hasher);
            [
                self.transparent,
                self.depth_test,
                self.depth_write,
                self.fog,
                self.tone_mapped,
                self.encoded,
                self.alpha_test,
                self.vertex_colors,
                self.flat_shading,
                self.whole_shadow,
                self.half_size,
            ]
            .hash(&mut hasher);
            [
                self.position_node,
                self.view_position_node,
                self.vertex_node,
                self.depth_node,
                self.color_node,
                self.opacity_node,
                self.normal_node,
                self.roughness_node,
                self.metalness_node,
                self.emissive_node,
                self.ambient_occlusion_node,
                self.output_node,
                self.mask_node,
            ]
            .map(|node| node.map(Node::id))
            .hash(&mut hasher);
            hasher.finish()
        })
    }
    /// Sets a number that `material_reference(name, …)` reads.
    pub fn set(&self, name: &'static str, value: f32) {
        self.set_vector(name, [value, 0.0, 0.0, 0.0]);
    }
    pub fn set_color(&self, name: &'static str, color: Color) {
        self.set_vector(name, [color.r, color.g, color.b, 1.0]);
    }
    pub fn set_vector(&self, name: &'static str, value: [f32; 4]) {
        self.values.write().unwrap().insert(name, value);
    }
    pub(crate) fn value(&self, name: &str) -> [f32; 4] {
        self.values.read().unwrap().get(name).copied().unwrap_or_default()
    }
}
