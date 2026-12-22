//! Maps for keys of ours that are looked up for every object of every frame. Nobody can choose those to collide.

use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
};

pub(crate) type Map<K, V> = HashMap<K, V, BuildHasherDefault<Quick>>;

/// Multiplies, and turns what comes of it round.
#[derive(Default)]
pub(crate) struct Quick(u64);

impl Quick {
    fn add(&mut self, own: u64) {
        self.0 = (self.0.rotate_left(5) ^ own).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for Quick {
    fn write(&mut self, own: &[u8]) {
        let (whole, rest) = own.as_chunks::<8>();
        whole.iter().for_each(|own| self.add(u64::from_ne_bytes(*own)));
        if !rest.is_empty() {
            let mut last = [0; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_ne_bytes(last));
        }
    }
    fn write_u8(&mut self, own: u8) {
        self.add(own.into());
    }
    fn write_u32(&mut self, own: u32) {
        self.add(own.into());
    }
    fn write_u64(&mut self, own: u64) {
        self.add(own);
    }
    fn write_usize(&mut self, own: usize) {
        self.add(own as u64);
    }
    /// A map chooses its bucket by the lowest bits, but the highest of a product know the most.
    fn finish(&self) -> u64 {
        self.0.rotate_left(44)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::HashSet, hash::BuildHasher};

    #[test]
    fn numbers_in_a_row_go_everywhere() {
        let own = BuildHasherDefault::<Quick>::default();
        let buckets: HashSet<_> = (0..4096_u64).map(|i| own.hash_one((i, 7_u64)) & 0xfff).collect();
        assert!(buckets.len() > 2000, "{} of 4096 buckets", buckets.len());
        assert_ne!(own.hash_one("color"), own.hash_one("normal"));
    }
}
