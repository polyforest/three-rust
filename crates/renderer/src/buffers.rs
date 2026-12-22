//! Vertex and index buffers, and the one buffer that holds every uniform of a frame.

use crate::quick::Map;
use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{Arc, Weak},
};
use three_core::{Attribute, AttributeData, Geometry, Instances};
use webgpu::*;

pub(crate) struct Uploaded {
    pub buffers: Map<&'static str, GpuBuffer>,
    pub index: Option<(GpuBuffer, GpuIndexFormat)>,
    /// Which vertices, or which indices when there are any.
    pub drawn: Range<u32>,
}

struct InstanceBuffers {
    owner: Weak<Instances>,
    version: u64,
    buffer: Option<GpuBuffer>,
}

#[derive(Default)]
pub(crate) struct Buffers {
    geometries: Map<u64, (Weak<Geometry>, Uploaded)>,
    instances: Map<u64, InstanceBuffers>,
    /// Attributes shared between geometries are uploaded once.
    shared: Map<usize, (Weak<Attribute>, GpuBuffer)>,
    /// So are indices.
    indices: Map<usize, (Weak<Vec<u32>>, GpuBuffer)>,
    /// What changed since the last frame: all of it in a row, and where each part goes.
    changed: Vec<u8>,
    parts: Vec<(GpuBuffer, Range<u64>)>,
}

fn bytes(attribute: &Attribute) -> Vec<u8> {
    let mut bytes: Vec<u8> = match &attribute.data {
        AttributeData::F32(v) => v.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        AttributeData::Unorm8(v) => v.clone(),
        AttributeData::Snorm8(v) => v.iter().map(|v| *v as u8).collect(),
        AttributeData::Unorm16(v) => v.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        AttributeData::Snorm16(v) => v.iter().flat_map(|v| v.to_ne_bytes()).collect(),
    };
    // Strides must divide by four.
    let vertex = bytes.len() / attribute.count().max(1);
    if !vertex.is_multiple_of(4) {
        bytes = bytes.chunks(vertex).flat_map(|v| v.iter().copied().chain([0, 0])).collect();
    }
    bytes
}

pub(crate) fn format(attribute: &Attribute) -> (GpuVertexFormat, u64) {
    use GpuVertexFormat as F;
    match (&attribute.data, attribute.size) {
        (AttributeData::F32(_), 1) => (F::Float32, 4),
        (AttributeData::F32(_), 2) => (F::Float32x2, 8),
        (AttributeData::F32(_), 3) => (F::Float32x3, 12),
        (AttributeData::F32(_), _) => (F::Float32x4, 16),
        (AttributeData::Unorm8(_), 2) => (F::Unorm8x2, 4),
        (AttributeData::Unorm8(_), _) => (F::Unorm8x4, 4),
        (AttributeData::Snorm8(_), 2) => (F::Snorm8x2, 4),
        (AttributeData::Snorm8(_), _) => (F::Snorm8x4, 4),
        (AttributeData::Unorm16(_), 2) => (F::Unorm16x2, 4),
        (AttributeData::Unorm16(_), _) => (F::Unorm16x4, 8),
        (AttributeData::Snorm16(_), 2) => (F::Snorm16x2, 4),
        (AttributeData::Snorm16(_), _) => (F::Snorm16x4, 8),
    }
}

/// Everything about each copy, one copy after another. WebGPU only promises eight vertex buffers, which a model
/// and its copies would exceed with a buffer for each attribute.
fn interleave(attributes: &BTreeMap<&'static str, Attribute>, into: &mut Vec<u8>) {
    let stride = attributes.values().map(|own| format(own).1).sum::<u64>() as usize;
    let count = attributes.values().map(Attribute::count).min().unwrap_or(0);
    let start = into.len();
    into.resize(start + stride * count, 0);
    let data = &mut into[start..];
    let mut offset = 0;
    for own in attributes.values() {
        let size = format(own).1 as usize;
        if let AttributeData::F32(values) = &own.data {
            for (copy, value) in data.chunks_exact_mut(stride).zip(values.chunks_exact(own.size.into())) {
                for (to, v) in copy[offset..offset + size].as_chunks_mut::<4>().0.iter_mut().zip(value) {
                    *to = v.to_ne_bytes();
                }
            }
        } else {
            for (copy, value) in data.chunks_exact_mut(stride).zip(bytes(own).chunks_exact(size)) {
                copy[offset..offset + size].copy_from_slice(value);
            }
        }
        offset += size;
    }
}

fn create(device: &GpuDevice, label: &str, data: &[u8], usage: GpuBufferUsage) -> GpuBuffer {
    let buffer = device.create_buffer(&GpuBufferDescriptor {
        label: Some(label),
        size: (data.len() as u64).next_multiple_of(4).max(16),
        usage: usage | GpuBufferUsage::COPY_DST,
        mapped_at_creation: false,
    });
    write(device, &buffer, data);
    buffer
}

fn write(device: &GpuDevice, buffer: &GpuBuffer, data: &[u8]) {
    let whole = data.len() / 4 * 4;
    device.queue.write_buffer(buffer, 0, &data[..whole]);
    if whole < data.len() {
        let mut last = [0; 4];
        last[..data.len() - whole].copy_from_slice(&data[whole..]);
        device.queue.write_buffer(buffer, whole as u64, &last);
    }
}

impl Buffers {
    pub fn upload(&mut self, device: &GpuDevice, geometry: &Arc<Geometry>) {
        if self.geometries.contains_key(&geometry.id()) {
            return;
        }
        let mut buffers = Map::default();
        for (name, attribute) in geometry.attributes() {
            let key = Arc::as_ptr(attribute) as usize;
            let known = self.shared.get(&key).filter(|(owner, _)| owner.strong_count() > 0);
            let buffer = match known {
                Some((_, buffer)) => buffer.clone(),
                None => {
                    let buffer = create(device, name, &bytes(attribute), GpuBufferUsage::VERTEX);
                    self.shared.insert(key, (Arc::downgrade(attribute), buffer.clone()));
                    buffer
                }
            };
            buffers.insert(name, buffer);
        }
        let index = geometry.index().map(|index| {
            // Half the memory where it fits. (65535 restarts strips.)
            let small = geometry.vertex_count() < 65535;
            let format = if small { GpuIndexFormat::Uint16 } else { GpuIndexFormat::Uint32 };
            let key = Arc::as_ptr(index) as usize;
            if let Some((_, buffer)) = self.indices.get(&key).filter(|(owner, _)| owner.strong_count() > 0) {
                return (buffer.clone(), format);
            }
            let data: Vec<u8> = match small {
                true => index.iter().flat_map(|i| (*i as u16).to_ne_bytes()).collect(),
                false => index.iter().flat_map(|i| i.to_ne_bytes()).collect(),
            };
            let buffer = create(device, "index", &data, GpuBufferUsage::INDEX);
            self.indices.insert(key, (Arc::downgrade(index), buffer.clone()));
            (buffer, format)
        });
        let drawn = geometry.drawn().unwrap_or(0..geometry.vertex_count() as u32);
        self.geometries.insert(geometry.id(), (Arc::downgrade(geometry), Uploaded { buffers, index, drawn }));
    }

    pub fn upload_instances(&mut self, device: &GpuDevice, instances: &Arc<Instances>) {
        let own = self.instances.entry(instances.id()).or_insert_with(|| InstanceBuffers {
            owner: Arc::downgrade(instances),
            version: u64::MAX,
            buffer: None,
        });
        instances.read(|version, attributes| {
            if version == own.version {
                return;
            }
            own.version = version;
            let start = self.changed.len();
            interleave(attributes, &mut self.changed);
            match &own.buffer {
                Some(buffer) if buffer.size() >= (self.changed.len() - start) as u64 => {
                    self.parts.push((buffer.clone(), start as u64..self.changed.len() as u64));
                }
                _ => {
                    own.buffer = Some(create(device, "copies", &self.changed[start..], GpuBufferUsage::VERTEX));
                    self.changed.truncate(start);
                }
            }
        });
    }
    /// Sends what changed. A write for each part would make the driver allocate as many buffers.
    pub fn send(&mut self, device: &GpuDevice, encoder: &mut GpuCommandEncoder) {
        if self.parts.is_empty() {
            return;
        }
        let whole = device.create_buffer(&GpuBufferDescriptor {
            label: Some("what changed"),
            size: self.changed.len() as u64,
            usage: GpuBufferUsage::COPY_SRC,
            mapped_at_creation: true,
        });
        whole.get_mapped_range_mut(..).expect("it was made mapped").copy_from_slice(&self.changed);
        whole.unmap();
        for (buffer, part) in self.parts.drain(..) {
            encoder.copy_buffer_to_buffer(&whole, part.start, &buffer, 0, part.end - part.start);
        }
        self.changed.clear();
    }

    pub fn geometry(&self, id: u64) -> &Uploaded {
        &self.geometries[&id].1
    }
    pub fn copies(&self, id: u64) -> Option<&GpuBuffer> {
        self.instances.get(&id)?.buffer.as_ref()
    }

    /// Frees what nothing in the program holds any more.
    pub fn sweep(&mut self) {
        self.geometries.retain(|_, (owner, _)| owner.strong_count() > 0);
        self.instances.retain(|_, own| own.owner.strong_count() > 0);
        self.shared.retain(|_, (owner, _)| owner.strong_count() > 0);
        self.indices.retain(|_, (owner, _)| owner.strong_count() > 0);
    }
}

/// Blocks of uniforms, gathered through a frame and uploaded in one write.
pub(crate) struct UniformArena {
    pub buffer: GpuBuffer,
    /// Moves when the buffer is replaced by a larger one.
    pub generation: u64,
    data: Vec<u8>,
    align: usize,
}

impl UniformArena {
    pub fn new(device: &GpuDevice) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment as usize;
        Self { buffer: Self::allocate(device, 1 << 18), generation: 0, data: Vec::new(), align }
    }
    fn allocate(device: &GpuDevice, size: u64) -> GpuBuffer {
        device.create_buffer(&GpuBufferDescriptor {
            label: Some("uniforms"),
            size,
            usage: GpuBufferUsage::UNIFORM | GpuBufferUsage::COPY_DST,
            mapped_at_creation: false,
        })
    }
    pub fn begin(&mut self) {
        self.data.clear();
    }
    /// Makes room for a block, to fill, and says where it is.
    pub fn block(&mut self, size: u32) -> (u32, &mut [u8]) {
        let start = self.data.len();
        self.data.resize(start + (size as usize).next_multiple_of(self.align), 0);
        (start as u32, &mut self.data[start..start + size as usize])
    }
    pub fn upload(&mut self, device: &GpuDevice) {
        if self.data.len() as u64 > self.buffer.size() {
            self.buffer = Self::allocate(device, (self.data.len() as u64).next_power_of_two());
            self.generation += 1;
        }
        if !self.data.is_empty() {
            device.queue.write_buffer(&self.buffer, 0, &self.data);
        }
    }
}
