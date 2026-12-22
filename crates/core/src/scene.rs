use crate::{Color, Geometry, Instances, Projection, Shown};
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;

/// Names an object in its [`Scene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ObjectId {
    slot: u32,
    generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Light {
    /// Shines from its place towards `target`.
    Directional {
        color: Color,
        intensity: f32,
        target: Vec3,
        shadow: Option<Shadow>,
    },
    Hemisphere {
        sky: Color,
        ground: Color,
        intensity: f32,
    },
    Point {
        color: Color,
        intensity: f32,
        distance: f32,
        decay: f32,
    },
    Spot {
        color: Color,
        intensity: f32,
        distance: f32,
        decay: f32,
        angle: f32,
        penumbra: f32,
        target: Vec3,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shadow {
    pub map_size: [u32; 2],
    /// Always orthographic for a directional light.
    pub camera: Projection,
    pub bias: f32,
    pub normal_bias: f32,
    pub radius: f32,
    pub intensity: f32,
}

/// Something in the scene. `M` is the renderer's material.
#[derive(Clone, Debug)]
pub struct Object<M> {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub visible: bool,
    pub frustum_culled: bool,
    pub cast_shadow: bool,
    /// It isn't seen itself, but only its shadow: that of a simpler shape, for example.
    pub shadow_only: bool,
    pub receive_shadow: bool,
    /// Lower ones draw first, whatever their depth.
    pub render_order: i32,
    pub mesh: Option<(Arc<Geometry>, M)>,
    /// Copies of the mesh, which are culled together.
    pub instances: Option<Arc<Instances>>,
    pub light: Option<Light>,
    /// `occlusionTest`: has the GPU count how much of it shows. That is worth it for something large that takes a lot
    /// of work before it is drawn.
    pub occlusion_test: Option<Arc<Shown>>,
}

impl<M> Default for Object<M> {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            visible: true,
            frustum_culled: true,
            cast_shadow: false,
            shadow_only: false,
            receive_shadow: false,
            render_order: 0,
            mesh: None,
            instances: None,
            light: None,
            occlusion_test: None,
        }
    }
}

impl<M> Object<M> {
    pub fn mesh(geometry: Arc<Geometry>, material: M) -> Self {
        Self { mesh: Some((geometry, material)), ..Self::default() }
    }
    pub fn light(light: Light) -> Self {
        Self { light: Some(light), ..Self::default() }
    }
    pub fn at(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }
}

struct Entry<M> {
    object: Object<M>,
    parent: Option<ObjectId>,
    children: Vec<ObjectId>,
    world: Mat4,
}

struct Slot<M> {
    generation: u32,
    entry: Option<Entry<M>>,
}

/// A tree of objects.
pub struct Scene<M> {
    slots: Vec<Slot<M>>,
    free: Vec<u32>,
    roots: Vec<ObjectId>,
}

impl<M> Default for Scene<M> {
    fn default() -> Self {
        Self { slots: Vec::new(), free: Vec::new(), roots: Vec::new() }
    }
}

impl<M> Scene<M> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an object at the top of the tree.
    pub fn add(&mut self, object: Object<M>) -> ObjectId {
        let id = self.insert(object, None);
        self.roots.push(id);
        id
    }

    /// Adds an object that moves with `parent`.
    ///
    /// # Panics
    /// If `parent` was removed.
    pub fn add_to(&mut self, parent: ObjectId, object: Object<M>) -> ObjectId {
        assert!(self.get(parent).is_some(), "the parent isn't in this scene");
        let id = self.insert(object, Some(parent));
        self.entry_mut(parent).unwrap().children.push(id);
        id
    }

    fn insert(&mut self, object: Object<M>, parent: Option<ObjectId>) -> ObjectId {
        let entry = Some(Entry { object, parent, children: Vec::new(), world: Mat4::IDENTITY });
        if let Some(slot) = self.free.pop() {
            let own = &mut self.slots[slot as usize];
            own.entry = entry;
            return ObjectId { slot, generation: own.generation };
        }
        self.slots.push(Slot { generation: 0, entry });
        ObjectId { slot: self.slots.len() as u32 - 1, generation: 0 }
    }

    /// Removes an object and everything under it.
    pub fn remove(&mut self, id: ObjectId) {
        let Some(entry) = self.entry(id) else { return };
        match entry.parent {
            Some(parent) => self.entry_mut(parent).unwrap().children.retain(|c| *c != id),
            None => self.roots.retain(|r| *r != id),
        }
        let mut doomed = vec![id];
        while let Some(id) = doomed.pop() {
            let slot = &mut self.slots[id.slot as usize];
            slot.generation += 1;
            doomed.extend(slot.entry.take().unwrap().children);
            self.free.push(id.slot);
        }
    }

    /// `attach`: hangs an object from another, or from nothing, without moving it. A turned object in
    /// a parent that is stretched more one way than another can't keep its exact shape.
    ///
    /// # Panics
    /// If `parent` was removed, or is the object or something under it.
    pub fn attach(&mut self, id: ObjectId, parent: Option<ObjectId>) {
        let Some(place) = self.current_matrix(id) else { return };
        let frame = parent.map_or(Mat4::IDENTITY, |parent| {
            assert!(parent != id && !self.descendants(id).contains(&parent), "an object can't hang from itself");
            self.current_matrix(parent).expect("the parent isn't in this scene")
        });
        match self.entry(id).unwrap().parent {
            Some(old) => self.entry_mut(old).unwrap().children.retain(|c| *c != id),
            None => self.roots.retain(|r| *r != id),
        }
        match parent {
            Some(parent) => self.entry_mut(parent).unwrap().children.push(id),
            None => self.roots.push(id),
        }
        let entry = self.entry_mut(id).unwrap();
        entry.parent = parent;
        let own = &mut entry.object;
        (own.scale, own.rotation, own.position) = (frame.inverse() * place).to_scale_rotation_translation();
    }

    fn entry(&self, id: ObjectId) -> Option<&Entry<M>> {
        let slot = self.slots.get(id.slot as usize)?;
        slot.entry.as_ref().filter(|_| slot.generation == id.generation)
    }
    fn entry_mut(&mut self, id: ObjectId) -> Option<&mut Entry<M>> {
        let slot = self.slots.get_mut(id.slot as usize)?;
        slot.entry.as_mut().filter(|_| slot.generation == id.generation)
    }

    pub fn get(&self, id: ObjectId) -> Option<&Object<M>> {
        self.entry(id).map(|e| &e.object)
    }
    pub fn get_mut(&mut self, id: ObjectId) -> Option<&mut Object<M>> {
        self.entry_mut(id).map(|e| &mut e.object)
    }

    /// Where an object stood at the last [`update_world`](Self::update_world).
    pub fn world_matrix(&self, id: ObjectId) -> Option<Mat4> {
        self.entry(id).map(|e| e.world)
    }

    /// Where an object stands now, even if it or what it hangs from has moved since the last
    /// [`update_world`](Self::update_world).
    pub fn current_matrix(&self, id: ObjectId) -> Option<Mat4> {
        let mut entry = self.entry(id)?;
        let mut matrix = entry.object.matrix();
        while let Some(parent) = entry.parent {
            entry = self.entry(parent)?;
            matrix = entry.object.matrix() * matrix;
        }
        Some(matrix)
    }

    /// Everything in the scene, also what is hidden, in no particular order.
    pub fn ids(&self) -> impl Iterator<Item = ObjectId> + '_ {
        let own = |(slot, own): (usize, &Slot<M>)| {
            own.entry.as_ref().map(|_| ObjectId { slot: slot as u32, generation: own.generation })
        };
        self.slots.iter().enumerate().filter_map(own)
    }

    /// Those directly under an object.
    pub fn children(&self, id: ObjectId) -> &[ObjectId] {
        self.entry(id).map_or(&[], |own| &own.children)
    }
    /// Everything under an object, parents before children.
    pub fn descendants(&self, id: ObjectId) -> Vec<ObjectId> {
        let mut all: Vec<_> = self.entry(id).map_or(Vec::new(), |e| e.children.clone());
        let mut next = 0;
        while let Some(id) = all.get(next) {
            let children = self.entry(*id).unwrap().children.clone();
            all.extend(children);
            next += 1;
        }
        all
    }

    /// Works out where everything visible stands. Call it once a frame, before drawing.
    pub fn update_world(&mut self) {
        let mut open: Vec<_> = self.roots.iter().map(|id| (*id, Mat4::IDENTITY)).collect();
        while let Some((id, parent)) = open.pop() {
            let entry = self.slots[id.slot as usize].entry.as_mut().unwrap();
            if entry.object.visible {
                entry.world = parent * entry.object.matrix();
                open.extend(entry.children.iter().map(|child| (*child, entry.world)));
            }
        }
    }

    /// Visits what is visible, parents before children, with its world matrix.
    pub fn visit(&self, mut visit: impl FnMut(ObjectId, &Object<M>, &Mat4)) {
        let mut open: Vec<_> = self.roots.iter().rev().copied().collect();
        while let Some(id) = open.pop() {
            let entry = self.slots[id.slot as usize].entry.as_ref().unwrap();
            if entry.object.visible {
                visit(id, &entry.object, &entry.world);
                open.extend(entry.children.iter().rev());
            }
        }
    }
}
