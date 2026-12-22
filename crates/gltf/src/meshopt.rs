//! Unpacks `EXT_meshopt_compression`: vertices of codec version 0 and triangles of version 1.
//! Ported from meshoptimizer (MIT, Arseny Kapoulkine).

/// Reads forward, and gives `None` past the end.
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let (own, rest) = self.0.split_at_checked(count)?;
        self.0 = rest;
        Some(own)
    }
    fn byte(&mut self) -> Option<u8> {
        self.take(1).map(|own| own[0])
    }
    /// Seven bits a byte, the lowest first.
    fn varint(&mut self) -> Option<u32> {
        let mut value = 0;
        for shift in (0..35).step_by(7) {
            let byte = self.byte()?;
            value |= u32::from(byte & 127).wrapping_shl(shift);
            if byte < 128 {
                return Some(value);
            }
        }
        None
    }
}

const GROUP: usize = 16;

/// Sixteen bytes, each of 0, 2, 4 or 8 bits. One of all ones stands for a byte that follows.
fn group(data: &mut Bytes, mode: u8, out: &mut [u8; GROUP]) -> Option<()> {
    let bits = match mode {
        0 => {
            *out = [0; GROUP];
            return Some(());
        }
        3 => {
            out.copy_from_slice(data.take(GROUP)?);
            return Some(());
        }
        1 => 2,
        _ => 4,
    };
    let packed = data.take(GROUP * bits / 8)?;
    let full = (1_u8 << bits) - 1;
    for (i, out) in out.iter_mut().enumerate() {
        let at = i * bits;
        let own = packed[at / 8] >> (8 - bits - at % 8) & full;
        *out = if own == full { data.byte()? } else { own };
    }
    Some(())
}

/// `None` if the data is damaged or of another version.
pub fn vertices(data: &[u8], count: usize, stride: usize) -> Option<Vec<u8>> {
    if stride == 0 || stride > 256 || !stride.is_multiple_of(4) {
        return None;
    }
    let (body, tail) = data.split_at_checked(data.len().checked_sub(stride.max(32))?)?;
    let mut data = Bytes(body);
    if data.byte()? != 0xa0 {
        return None;
    }
    let mut last = tail[tail.len() - stride..].to_vec();
    // Every vertex takes some space, so a damaged count cannot ask for all the memory.
    if count > body.len().saturating_mul(4 * GROUP) {
        return None;
    }
    let mut out = vec![0; count.checked_mul(stride)?];
    let most = ((8192 / stride) & !(GROUP - 1)).min(256);
    for block in out.chunks_mut(most * stride) {
        let groups = (block.len() / stride).div_ceil(GROUP);
        for (k, last) in last.iter_mut().enumerate() {
            let modes = data.take(groups.div_ceil(4))?;
            for (i, vertices) in block.chunks_mut(GROUP * stride).enumerate() {
                let mut deltas = [0; GROUP];
                group(&mut data, modes[i / 4] >> (i % 4 * 2) & 3, &mut deltas)?;
                for (vertex, delta) in vertices.chunks_exact_mut(stride).zip(deltas) {
                    *last = last.wrapping_add((delta >> 1) ^ (delta & 1).wrapping_neg());
                    vertex[k] = *last;
                }
            }
        }
    }
    Some(out)
}

/// The last sixteen of something.
struct Recent<T>([T; 16], usize);

impl<T: Copy> Recent<T> {
    fn push(&mut self, value: T) {
        self.0[self.1 & 15] = value;
        self.1 += 1;
    }
    /// 1 is the latest.
    fn back(&self, by: u8) -> T {
        self.0[self.1.wrapping_sub(by as usize) & 15]
    }
}

/// `None` if the data is damaged or of another version.
pub fn triangles(data: &[u8], count: usize) -> Option<Vec<u32>> {
    let (body, table) = data.split_last_chunk::<16>()?;
    let mut data = Bytes(body);
    if data.byte()? != 0xe1 || !count.is_multiple_of(3) {
        return None;
    }
    let codes = data.take(count / 3)?;
    let mut edges = Recent([[0_u32; 2]; 16], 0);
    let mut corners = Recent([0_u32; 16], 0);
    let (mut next, mut last) = (0_u32, 0_u32);
    let mut out = Vec::with_capacity(count);
    let new = |next: &mut u32| {
        *next = next.wrapping_add(1);
        next.wrapping_sub(1)
    };
    let far = |data: &mut Bytes, last: &mut u32| {
        let v = data.varint()?;
        *last = last.wrapping_add((v >> 1) ^ (v & 1).wrapping_neg());
        Some(*last)
    };
    for code in codes {
        let (high, low) = (code >> 4, code & 15);
        let [a, b, c] = if high < 15 {
            // It shares an edge with a recent one.
            let [a, b] = edges.back(high + 1);
            let c = match low {
                0 => new(&mut next),
                1..13 => corners.back(low + 1),
                13 => last.wrapping_sub(1),
                14 => last.wrapping_add(1),
                _ => far(&mut data, &mut last)?,
            };
            if low >= 13 {
                last = c;
            }
            if low == 0 || low >= 13 {
                corners.push(c);
            }
            [a, b, c]
        } else {
            let others = if low < 14 { table[low as usize] } else { data.byte()? };
            // The table never says so, only a byte of its own.
            let whole = low >= 14;
            if whole && others == 0 {
                next = 0;
            }
            let mut a = if low == 15 { 0 } else { new(&mut next) };
            let mut read = |back: u8| match back {
                0 => new(&mut next),
                _ => corners.back(back),
            };
            let (second, third) = (others >> 4, others & 15);
            let (mut b, mut c) = (read(second), read(third));
            // Those that are written in full come after the rest is known.
            if low == 15 {
                a = far(&mut data, &mut last)?;
            }
            if whole && second == 15 {
                b = far(&mut data, &mut last)?;
            }
            if whole && third == 15 {
                c = far(&mut data, &mut last)?;
            }
            corners.push(a);
            if second == 0 || whole && second == 15 {
                corners.push(b);
            }
            if third == 0 || whole && third == 15 {
                corners.push(c);
            }
            edges.push([b, a]);
            [a, b, c]
        };
        edges.push([c, b]);
        edges.push([a, c]);
        out.extend([a, b, c]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Packed by meshoptimizer itself: see `fixtures/make.mjs`.
    const VERTICES: &[u8] = include_bytes!("../fixtures/vertices.bin");
    const TRIANGLES: &[u8] = include_bytes!("../fixtures/triangles.bin");

    #[test]
    fn unpacks_what_meshoptimizer_packed() {
        let packed = include_bytes!("../fixtures/vertices.packed");
        assert!(vertices(packed, VERTICES.len() / 12, 12).unwrap() == VERTICES);
        let expected: Vec<u32> = TRIANGLES.as_chunks().0.iter().map(|v| u32::from_le_bytes(*v)).collect();
        assert_eq!(triangles(include_bytes!("../fixtures/triangles.packed"), expected.len()).unwrap(), expected);
    }

    #[test]
    fn refuses_damaged_data() {
        let (v, t) = (include_bytes!("../fixtures/vertices.packed"), include_bytes!("../fixtures/triangles.packed"));
        for cut in [0, 1, 20, 200] {
            assert!(vertices(&v[..cut], VERTICES.len() / 12, 12).is_none());
            assert!(triangles(&t[..cut], TRIANGLES.len() / 4).is_none());
        }
        assert!(vertices(v, usize::MAX, 12).is_none());
        // Whatever is in them, they end.
        for i in 0..2000 {
            let mut damaged = t.to_vec();
            damaged[1 + i * 7 % (t.len() - 1)] ^= (i % 255 + 1) as u8;
            let _ = triangles(&damaged, TRIANGLES.len() / 4);
        }
    }
}
