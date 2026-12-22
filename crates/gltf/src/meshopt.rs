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

/// Rounds as JavaScript does.
fn rounded(value: f64) -> i16 {
    (value + 0.5).floor() as i16
}

/// `QUATERNION`: three of four numbers, and which of them is left out.
pub fn quaternions(data: &mut [u8]) {
    for own in data.as_chunks_mut::<8>().0 {
        let [x, y, z, w] = [0, 2, 4, 6].map(|at| i16::from_le_bytes([own[at], own[at + 1]]));
        let scale = std::f64::consts::FRAC_1_SQRT_2 / f64::from(w | 3);
        let [x, y, z] = [x, y, z].map(|v| f64::from(v) * scale);
        let left = (1.0 - x * x - y * y - z * z).max(0.0).sqrt();
        for (i, value) in [left, x, y, z].into_iter().enumerate() {
            let at = ((w & 3) as usize + i) % 4 * 2;
            own[at..at + 2].copy_from_slice(&rounded(value * 32767.0).to_le_bytes());
        }
    }
}

/// A point on an octahedron, as a direction whose length is `most`.
fn unfolded([x, y, one]: [f64; 3], most: f64) -> [i16; 3] {
    let (x, y) = (x / one, y / one);
    let z = 1.0 - x.abs() - y.abs();
    let fold = (-z).max(0.0);
    let [x, y] = [x, y].map(|v| if v >= 0.0 { v - fold } else { v + fold });
    let length = most / (x * x + y * y + z * z).sqrt();
    [x, y, z].map(|v| rounded(v * length))
}

/// `OCTAHEDRAL` in 16 bits a number.
pub fn directions(data: &mut [u8]) {
    for own in data.as_chunks_mut::<8>().0 {
        let packed = [0, 2, 4].map(|at| f64::from(i16::from_le_bytes([own[at], own[at + 1]])));
        for (i, value) in unfolded(packed, 32767.0).into_iter().enumerate() {
            own[i * 2..i * 2 + 2].copy_from_slice(&value.to_le_bytes());
        }
    }
}

/// `OCTAHEDRAL` in 8 bits a number.
pub fn small_directions(data: &mut [u8]) {
    for own in data.as_chunks_mut::<4>().0 {
        let packed = [0, 1, 2].map(|at| f64::from(own[at] as i8));
        for (own, value) in own.iter_mut().zip(unfolded(packed, 127.0)) {
            *own = value as i8 as u8;
        }
    }
}

/// `EXPONENTIAL`: whole numbers of 24 bits, and by which power of two to multiply them.
pub fn exponents(data: &mut [u8]) {
    for own in data.as_chunks_mut::<4>().0 {
        let packed = i32::from_le_bytes(*own);
        let value = 2_f64.powi(packed >> 24) * f64::from(packed << 8 >> 8);
        *own = (value as f32).to_le_bytes();
    }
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

    /// Three packed halves and what the original makes of them, one after another.
    #[test]
    fn undoes_what_meshoptimizer_filtered() {
        let all = include_bytes!("../fixtures/filtered.bin");
        let mut parts = all.chunks(400 * 8);
        let whole = |own: &[u8]| own.as_chunks().0.iter().map(|v| f32::from(i16::from_le_bytes(*v))).collect();
        let small = |own: &[u8]| own.iter().map(|v| f32::from(*v as i8)).collect();
        let float = |own: &[u8]| own.as_chunks().0.iter().map(|v| f32::from_le_bytes(*v) * 1e4).collect();
        type Kind<'a> = (fn(&mut [u8]), &'a dyn Fn(&[u8]) -> Vec<f32>);
        let kinds: [Kind; 4] =
            [(quaternions, &whole), (directions, &whole), (exponents, &float), (small_directions, &small)];
        for (undo, read) in kinds {
            let mut packed = parts.next().unwrap().to_vec();
            let expected = parts.next().unwrap();
            undo(&mut packed);
            // The original works in 32 bits, so a number may be rounded the other way.
            let (own, theirs) = (read(&packed), read(expected));
            assert_eq!(own.len(), theirs.len());
            assert!(own.iter().zip(&theirs).all(|(a, b)| (a - b).abs() <= 1.0));
        }
        assert!(parts.next().is_none());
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
