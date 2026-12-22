use glam::{Mat4, Vec3};
use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

#[derive(Clone, Debug, PartialEq)]
pub enum AttributeData {
    F32(Vec<f32>),
    /// Read by shaders as 0 to 1.
    Unorm8(Vec<u8>),
    /// Read by shaders as −1 to 1.
    Snorm8(Vec<i8>),
    Unorm16(Vec<u16>),
    Snorm16(Vec<i16>),
}

impl AttributeData {
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Unorm8(v) => v.len(),
            Self::Snorm8(v) => v.len(),
            Self::Unorm16(v) => v.len(),
            Self::Snorm16(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Numbers for each vertex, shared between geometries by cloning the `Arc` it is kept in.
#[derive(Clone, Debug, PartialEq)]
pub struct Attribute {
    pub data: AttributeData,
    /// Components a vertex.
    pub size: u8,
}

impl Attribute {
    /// # Panics
    /// If the data doesn't divide into vertices, or WebGPU has no such format.
    pub fn new(data: AttributeData, size: u8) -> Self {
        assert!(data.len().is_multiple_of(size as usize), "{} values in vertices of {size}", data.len());
        let narrow = !matches!(data, AttributeData::F32(_));
        assert!(!narrow || size == 2 || size == 4, "WebGPU has no packed format of {size} components");
        Self { data, size }
    }
    pub fn count(&self) -> usize {
        self.data.len() / self.size as usize
    }
}

/// A box, and a sphere round it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
    pub center: Vec3,
    pub radius: f32,
}

/// The shape of a mesh. It doesn't change once made: build another and swap it.
#[derive(Clone, Debug)]
pub struct Geometry {
    id: u64,
    attributes: BTreeMap<&'static str, Arc<Attribute>>,
    index: Option<Arc<Vec<u32>>>,
    /// What of the index is its own, if it isn't all.
    part: Option<Range<u32>>,
    bounds: Option<Bounds>,
}

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Geometry {
    /// Triangles of `position`, and their normals and texture coordinates if they have any.
    pub fn new(position: Vec<f32>, normal: Vec<f32>, uv: Vec<f32>, index: Option<Vec<u32>>) -> Self {
        let mut geometry =
            Self::with_attributes([("position", Attribute::new(AttributeData::F32(position), 3))], index);
        for (name, data, size) in [("normal", normal, 3), ("uv", uv, 2)] {
            if !data.is_empty() {
                geometry.attributes.insert(name, Arc::new(Attribute::new(AttributeData::F32(data), size)));
            }
        }
        geometry
    }

    pub fn with_attributes(
        attributes: impl IntoIterator<Item = (&'static str, Attribute)>,
        index: Option<Vec<u32>>,
    ) -> Self {
        let attributes = attributes.into_iter().map(|(n, a)| (n, Arc::new(a))).collect();
        Self::of(attributes, index.map(Arc::new))
    }
    fn of(attributes: BTreeMap<&'static str, Arc<Attribute>>, index: Option<Arc<Vec<u32>>>) -> Self {
        let bounds = attributes.get("position").and_then(|p| Bounds::around(p));
        Self { id: next_id(), attributes, index, part: None, bounds }
    }

    /// Another with one attribute of its own. They share the rest, on the GPU too.
    pub fn with(&self, name: &'static str, attribute: Attribute) -> Self {
        let mut attributes = self.attributes.clone();
        attributes.insert(name, Arc::new(attribute));
        Self::of(attributes, self.index.clone())
    }

    /// Other triangles between the same corners, which stay shared: a simpler shape, for example.
    pub fn with_index(&self, index: Vec<u32>) -> Self {
        Self::of(self.attributes.clone(), Some(Arc::new(index)))
    }

    /// Some of its triangles, by where they are in the index, with bounds of their own. All else stays shared, on the
    /// GPU too: a large surface can be culled by its parts.
    ///
    /// # Panics
    /// If it has no index, or not that many.
    pub fn part(&self, range: Range<u32>) -> Self {
        let index = self.index.as_ref().expect("an index");
        let own = &index[range.start as usize..range.end as usize];
        let bounds = self.attribute("position").and_then(|p| Bounds::within(p, own));
        let (attributes, index) = (self.attributes.clone(), self.index.clone());
        Self { id: next_id(), attributes, index, part: Some(range), bounds }
    }

    /// Never reused, for renderers to key their buffers by.
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn attribute(&self, name: &str) -> Option<&Arc<Attribute>> {
        self.attributes.get(name)
    }
    pub fn attributes(&self) -> impl Iterator<Item = (&'static str, &Arc<Attribute>)> {
        self.attributes.iter().map(|(name, a)| (*name, a))
    }
    /// The whole of it, even if this is a [`part`](Self::part) of the triangles.
    pub fn index(&self) -> Option<&Arc<Vec<u32>>> {
        self.index.as_ref()
    }
    /// Where in the index its triangles are.
    pub fn drawn(&self) -> Option<Range<u32>> {
        self.part.clone().or_else(|| self.index.as_ref().map(|own| 0..own.len() as u32))
    }
    /// Its own part of the index.
    pub(crate) fn own_index(&self) -> Option<&[u32]> {
        let index = self.index.as_ref()?;
        Some(self.part.as_ref().map_or(index, |own| &index[own.start as usize..own.end as usize]))
    }
    pub fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref()
    }
    pub fn vertex_count(&self) -> usize {
        self.attributes.get("position").map_or(0, |p| p.count())
    }
}

impl Bounds {
    fn around(position: &Attribute) -> Option<Self> {
        let AttributeData::F32(values) = &position.data else { return None };
        Self::of(|| values.chunks_exact(position.size as usize).map(|p| Vec3::new(p[0], p[1], p[2])))
    }
    /// Only of some of the vertices.
    fn within(position: &Attribute, index: &[u32]) -> Option<Self> {
        let AttributeData::F32(values) = &position.data else { return None };
        let at = |i: &u32| Vec3::from_slice(&values[*i as usize * position.size as usize..]);
        Self::of(|| index.iter().map(at))
    }
    fn of<P: Iterator<Item = Vec3>>(points: impl Fn() -> P) -> Option<Self> {
        let first = points().next()?;
        let (min, max) = points().fold((first, first), |(min, max), p| (min.min(p), max.max(p)));
        let center = (min + max) * 0.5;
        let radius = points().map(|p| p.distance_squared(center)).fold(0.0, f32::max).sqrt();
        Some(Self { min, max, center, radius })
    }
    /// Nothing, if there are no points.
    pub fn of_points(points: &[Vec3]) -> Option<Self> {
        Self::of(|| points.iter().copied())
    }
    /// Round all copies of what these are the bounds of.
    pub fn of_copies(&self, copies: &[Mat4]) -> Option<Self> {
        let spheres = || {
            copies.iter().map(|copy| {
                let scale = [copy.x_axis, copy.y_axis, copy.z_axis].map(|a| a.length_squared());
                let largest = scale[0].max(scale[1]).max(scale[2]).sqrt();
                (copy.transform_point3(self.center), self.radius * largest)
            })
        };
        let boxes = spheres().map(|(center, radius)| (center - radius, center + radius));
        let (min, max) = boxes.reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))?;
        let center = (min + max) * 0.5;
        let radius = spheres().map(|(own, radius)| own.distance(center) + radius).fold(0.0, f32::max);
        Some(Self { min, max, center, radius })
    }
}
