//! Counts how much of a picture some things take up. The GPU knows a few frames later.

use std::sync::Arc;
use three_core::Shown;
use webgpu::*;

/// The most that can be counted in a picture.
pub(crate) const MOST: usize = 32;
/// How many pictures the GPU may still be busy with.
const BUSY: usize = 4;
const SIZE: u64 = MOST as u64 * 8;

/// What is counted in one picture.
struct Count {
    set: GpuQuerySet,
    resolved: GpuBuffer,
    bytes: GpuBuffer,
    /// What it is about, and how many samples the picture has.
    own: Vec<Arc<Shown>>,
    samples: f32,
    promise: Option<Promise<Result<Vec<u8>, String>>>,
}

#[derive(Default)]
pub(crate) struct Counts(Vec<Count>);

/// One that isn't in use.
#[derive(Clone, Copy)]
pub(crate) struct Free(usize);

impl Counts {
    /// Tells everyone what has been counted by now.
    pub fn poll(&mut self) {
        for count in &mut self.0 {
            let Some(bytes) = count.promise.as_ref().and_then(Promise::try_take) else { continue };
            count.promise = None;
            // A device that was lost is told of elsewhere.
            let Ok(bytes) = bytes else { continue };
            for (own, samples) in count.own.drain(..).zip(bytes.as_chunks::<8>().0) {
                own.set(u64::from_le_bytes(*samples) as f32 / count.samples);
            }
        }
    }

    /// Counts these in a picture with so many samples, unless the GPU is still busy with too many others.
    pub fn start(&mut self, device: &GpuDevice, own: Vec<Arc<Shown>>, samples: f32) -> Option<Free> {
        if own.is_empty() {
            return None;
        }
        let at = self.0.iter().position(|own| own.promise.is_none()).unwrap_or(self.0.len());
        if at == self.0.len() {
            if at == BUSY {
                return None;
            }
            let buffer = |label, usage| {
                device.create_buffer(&GpuBufferDescriptor {
                    label: Some(label),
                    size: SIZE,
                    usage: usage | GpuBufferUsage::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            self.0.push(Count {
                set: device.create_query_set(&GpuQuerySetDescriptor {
                    label: Some("what shows"),
                    ty: GpuQueryType::Occlusion,
                    count: MOST as u32,
                }),
                resolved: buffer("what showed", GpuBufferUsage::QUERY_RESOLVE | GpuBufferUsage::COPY_SRC),
                bytes: buffer("how much showed", GpuBufferUsage::MAP_READ),
                own: Vec::new(),
                samples,
                promise: None,
            });
        }
        (self.0[at].own, self.0[at].samples) = (own, samples);
        Some(Free(at))
    }
    pub fn set(&self, at: Free) -> &GpuQuerySet {
        &self.0[at.0].set
    }
    /// After the last pass of the picture.
    pub fn resolve(&self, at: Free, encoder: &mut GpuCommandEncoder) {
        let own = &self.0[at.0];
        encoder.resolve_query_set(&own.set, 0..own.own.len() as u32, &own.resolved, 0);
        encoder.copy_buffer_to_buffer(&own.resolved, 0, &own.bytes, 0, SIZE);
    }
    /// Once that is on its way to the GPU.
    pub fn read(&mut self, at: Free, device: &GpuDevice) {
        let own = &mut self.0[at.0];
        own.promise = Some(device.read_buffer(&own.bytes));
    }
}
