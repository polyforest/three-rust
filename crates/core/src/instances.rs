use crate::{Attribute, AttributeData, Bounds};
use glam::Mat4;
use std::{
    collections::BTreeMap,
    sync::{
        RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

/// Attributes with one value for each copy of a mesh, which can change every frame.
#[derive(Debug)]
pub struct Instances {
    id: u64,
    bounds: Option<Bounds>,
    state: RwLock<State>,
}

#[derive(Debug)]
struct State {
    version: u64,
    count: u32,
    attributes: BTreeMap<&'static str, Attribute>,
}

fn rows(matrices: &[Mat4]) -> impl Iterator<Item = (&'static str, Attribute)> {
    ["instanceRow0", "instanceRow1", "instanceRow2"].into_iter().enumerate().map(|(row, name)| {
        let data = matrices.iter().flat_map(|m| m.row(row).to_array()).collect();
        (name, Attribute::new(AttributeData::F32(data), 4))
    })
}

impl Instances {
    pub fn new(count: u32, attributes: impl IntoIterator<Item = (&'static str, Attribute)>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let state = State { version: 0, count, attributes: attributes.into_iter().collect() };
        Self { id: NEXT.fetch_add(1, Ordering::Relaxed), bounds: None, state: RwLock::new(state) }
    }
    /// `InstancedMesh`: a matrix for each copy.
    pub fn matrices(matrices: &[Mat4]) -> Self {
        Self::new(matrices.len() as u32, rows(matrices))
    }
    /// Culls the copies together by these bounds. Without any, they are culled by those of one of them.
    pub fn within(self, bounds: Bounds) -> Self {
        Self { bounds: Some(bounds), ..self }
    }
    pub fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref()
    }
    /// Moves every copy, and draws as many as there are matrices.
    pub fn set_matrices(&self, matrices: &[Mat4]) {
        self.update(|attributes| attributes.extend(rows(matrices)));
        self.set_count(matrices.len() as u32);
    }
    /// Moves one copy.
    ///
    /// # Panics
    /// If the copies have no matrices, or there is no such copy.
    pub fn set_matrix(&self, copy: usize, matrix: Mat4) {
        self.update(|attributes| {
            for (row, name) in ["instanceRow0", "instanceRow1", "instanceRow2"].into_iter().enumerate() {
                let own = attributes.get_mut(name).map(|own| &mut own.data);
                let Some(AttributeData::F32(own)) = own else { panic!("copies without matrices") };
                own[copy * 4..][..4].copy_from_slice(&matrix.row(row).to_array());
            }
        });
    }
    /// The matrix of every copy that is drawn. Copies without one have none.
    pub fn to_matrices(&self) -> Vec<Mat4> {
        let state = self.state.read().unwrap();
        let row = |name| match state.attributes.get(name).map(|own: &Attribute| &own.data) {
            Some(AttributeData::F32(own)) => own.as_chunks::<4>().0,
            _ => &[],
        };
        let [x, y, z] = ["instanceRow0", "instanceRow1", "instanceRow2"].map(row);
        let rows = x.iter().zip(y).zip(z).take(state.count as usize);
        rows.map(|((x, y), z)| Mat4::from_cols_array_2d(&[*x, *y, *z, [0.0, 0.0, 0.0, 1.0]]).transpose()).collect()
    }
    pub fn id(&self) -> u64 {
        self.id
    }
    /// How many copies to draw.
    pub fn count(&self) -> u32 {
        self.state.read().unwrap().count
    }
    pub fn set_count(&self, count: u32) {
        self.state.write().unwrap().count = count;
    }
    /// Changes values. They upload again before the next draw.
    pub fn update(&self, change: impl FnOnce(&mut BTreeMap<&'static str, Attribute>)) {
        let mut state = self.state.write().unwrap();
        state.version += 1;
        change(&mut state.attributes);
    }
    /// The version of the values, and the values.
    pub fn read<R>(&self, read: impl FnOnce(u64, &BTreeMap<&'static str, Attribute>) -> R) -> R {
        let state = self.state.read().unwrap();
        read(state.version, &state.attributes)
    }
}
