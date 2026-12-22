//! Shapes three.js makes from curves and outlines, and its rounded box.

use crate::{Attribute, AttributeData, Color, Geometry};
use glam::{DMat3, DVec2, DVec3, Mat3, Mat4, Vec2, Vec3};
use std::{
    collections::HashMap,
    f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU},
};

/// A path in the plane, for [`Geometry::extrude`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outline {
    points: Vec<DVec2>,
    holes: Vec<Vec<DVec2>>,
}

impl Outline {
    pub fn new(points: impl IntoIterator<Item = [f64; 2]>) -> Self {
        Self { points: points.into_iter().map(DVec2::from).collect(), holes: Vec::new() }
    }
    pub fn line_to(mut self, x: f64, y: f64) -> Self {
        self.push(DVec2::new(x, y));
        self
    }
    /// A quadratic curve from the last point, bent by `control`, in `segments` lines.
    ///
    /// # Panics
    /// If there is no last point.
    pub fn quadratic_to(mut self, control: [f64; 2], end: [f64; 2], segments: u32) -> Self {
        let start = *self.points.last().expect("a point to start from");
        let (control, end) = (DVec2::from(control), DVec2::from(end));
        for i in 0..=segments {
            let t = i as f64 / segments as f64;
            let at: DVec2 = start * (1.0 - t) * (1.0 - t) + control * 2.0 * (1.0 - t) * t + end * t * t;
            self.push(at);
        }
        self
    }
    /// Closes the path, as `closePath` does.
    pub fn close(mut self) -> Self {
        if let Some(first) = self.points.first().copied() {
            self.push(first);
        }
        self
    }
    pub fn hole(mut self, hole: Outline) -> Self {
        self.holes.push(hole.points);
        self
    }
    /// Mirrored in the y axis.
    pub fn mirrored(mut self) -> Self {
        self.points.iter_mut().chain(self.holes.iter_mut().flatten()).for_each(|p| p.x = -p.x);
        self
    }
    fn push(&mut self, at: DVec2) {
        if self.points.last() != Some(&at) {
            self.points.push(at);
        }
    }
}

/// `ExtrudeGeometry`'s options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Extrusion {
    pub depth: f64,
    pub bevel_size: f64,
    pub bevel_thickness: f64,
    /// 0 for no bevel.
    pub bevel_segments: u32,
}

/// `CatmullRomCurve3`: a centripetal curve through its points.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve(Vec<DVec3>);

impl Curve {
    /// # Panics
    /// With fewer than two points.
    pub fn new(points: impl IntoIterator<Item = Vec3>) -> Self {
        let points: Vec<_> = points.into_iter().map(|p| p.as_dvec3()).collect();
        assert!(points.len() > 1, "a curve needs two points");
        Self(points)
    }

    fn point(&self, t: f64) -> DVec3 {
        let (p, l) = (&self.0, self.0.len());
        let along = (l - 1) as f64 * t;
        let (mut i, mut weight) = (along.floor() as usize, along.fract());
        if weight == 0.0 && i == l - 1 {
            (i, weight) = (l - 2, 1.0);
        }
        let p0 = if i > 0 { p[i - 1] } else { p[0] * 2.0 - p[1] };
        let (p1, p2) = (p[i], p[i + 1]);
        let p3 = if i + 2 < l { p[i + 2] } else { p[l - 1] * 2.0 - p[l - 2] };
        let apart = |a: DVec3, b: DVec3| a.distance_squared(b).powf(0.25);
        let (mut d0, mut d1, mut d2) = (apart(p0, p1), apart(p1, p2), apart(p2, p3));
        if d1 < 1e-4 {
            d1 = 1.0;
        }
        if d0 < 1e-4 {
            d0 = d1;
        }
        if d2 < 1e-4 {
            d2 = d1;
        }
        let t1 = ((p1 - p0) / d0 - (p2 - p0) / (d0 + d1) + (p2 - p1) / d1) * d1;
        let t2 = ((p2 - p1) / d1 - (p3 - p1) / (d1 + d2) + (p3 - p2) / d2) * d1;
        let c2 = p1 * -3.0 + p2 * 3.0 - t1 * 2.0 - t2;
        let c3 = p1 * 2.0 - p2 * 2.0 + t1 + t2;
        p1 + (t1 + (c2 + c3 * weight) * weight) * weight
    }

    fn lengths(&self) -> Vec<f64> {
        let (mut last, mut sum) = (self.point(0.0), 0.0);
        let steps = (0..=200).map(|i| {
            let at = self.point(i as f64 / 200.0);
            sum += at.distance(last);
            last = at;
            sum
        });
        steps.collect()
    }

    /// From a fraction of the length to the curve's own parameter.
    fn along(lengths: &[f64], u: f64) -> f64 {
        let wanted = u * lengths[200];
        let next = lengths.partition_point(|l| *l <= wanted);
        if next > 200 {
            return 1.0;
        }
        let (before, after) = (lengths[next - 1], lengths[next]);
        ((next - 1) as f64 + (wanted - before) / (after - before)) / 200.0
    }

    fn tangent(&self, t: f64) -> DVec3 {
        (self.point((t + 0.0001).min(1.0)) - self.point((t - 0.0001).max(0.0))).normalize_or_zero()
    }
}

/// A curve on which everything goes by how far along it is, as in `getPointAt`.
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    curve: Curve,
    lengths: Vec<f64>,
}

impl Path {
    pub fn new(curve: Curve) -> Self {
        Self { lengths: curve.lengths(), curve }
    }
    pub fn length(&self) -> f64 {
        self.lengths[200]
    }
    /// A point and which way the curve goes on from there, `part` of the length from its start.
    pub fn at(&self, part: f64) -> [DVec3; 2] {
        let t = Curve::along(&self.lengths, part.clamp(0.0, 1.0));
        [self.curve.point(t), self.curve.tangent(t)]
    }
}

/// Triangles that don't share corners.
#[derive(Default)]
struct Loose {
    position: Vec<f32>,
    uv: Vec<f32>,
}

impl Loose {
    fn build(self) -> Geometry {
        let mut normal = Vec::with_capacity(self.position.len());
        for face in self.position.as_chunks::<9>().0 {
            let [a, b, c] = [0, 3, 6].map(|i| DVec3::new(face[i] as f64, face[i + 1] as f64, face[i + 2] as f64));
            let n = (c - b).cross(a - b).normalize_or_zero().as_vec3().to_array();
            normal.extend([n, n, n].iter().flatten());
        }
        Geometry::new(self.position, normal, self.uv, None)
    }
}

fn area(points: &[DVec2]) -> f64 {
    let next = points.iter().cycle().skip(1);
    points.iter().zip(next).map(|(a, b)| a.perp_dot(*b)).sum::<f64>() * 0.5
}

/// `mergeOverlappingPoints`, which drops the first point if the last one is on it.
fn merge_points(points: &mut Vec<DVec2>) {
    let mut last = points[0];
    let mut i = 1;
    while i <= points.len() {
        let at = i % points.len();
        let size = points[at].abs().max_element().max(last.abs().max_element());
        if points[at].distance_squared(last) <= 1e-20 * size * size {
            points.remove(at);
        } else {
            last = points[at];
            i += 1;
        }
    }
}

/// Which way a corner moves as its sides move out by 1.
fn bevel(at: DVec2, before: DVec2, after: DVec2) -> DVec2 {
    let (from, to) = (at - before, after - at);
    if from.perp_dot(to).abs() > f64::EPSILON {
        let a = before + from.normalize().perp();
        let b = after + to.normalize().perp();
        let along = (b - a).perp_dot(to) / from.perp_dot(to);
        let moved = a + from * along - at;
        return if moved.length_squared() <= 2.0 { moved } else { moved / (moved.length_squared() / 2.0).sqrt() };
    }
    let onwards = if from.x.abs() > f64::EPSILON {
        from.x.signum() == to.x.signum() && to.x.abs() > f64::EPSILON
    } else {
        from.y.signum() == to.y.signum()
    };
    if onwards { from.perp() / from.length() } else { from / (from.length_squared() / 2.0).sqrt() }
}

fn bevels(points: &[DVec2]) -> impl Iterator<Item = DVec2> {
    let l = points.len();
    (0..l).map(move |i| bevel(points[i], points[(i + l - 1) % l], points[(i + 1) % l]))
}

impl Geometry {
    /// `ExtrudeGeometry` of one shape, along z.
    ///
    /// # Panics
    /// If the outline has no points.
    pub fn extrude(outline: &Outline, options: Extrusion) -> Self {
        let mut rings = vec![outline.points.clone()];
        rings.extend(outline.holes.iter().cloned());
        if area(&rings[0]) >= 0.0 {
            rings[0].reverse();
            rings[1..].iter_mut().filter(|hole| area(hole) < 0.0).for_each(|hole| hole.reverse());
        }
        rings.iter_mut().for_each(merge_points);
        let corners: Vec<DVec2> = rings.iter().flatten().copied().collect();
        let moves: Vec<DVec2> = rings.iter().flat_map(|ring| bevels(ring)).collect();
        let count = corners.len() as u32;

        // Layers of corners, from the back.
        let segments = options.bevel_segments;
        let (size, thickness) = if segments > 0 { (options.bevel_size, options.bevel_thickness) } else { (0.0, 0.0) };
        let mut layers = Vec::new();
        let step = |b: u32| {
            let (sin, cos) = (b as f64 / segments as f64 * FRAC_PI_2).sin_cos();
            (size * sin, thickness * cos)
        };
        layers.extend((0..segments).map(step).map(|(out, z)| (out, -z)));
        layers.extend([(size, 0.0), (size, options.depth)]);
        layers.extend((0..segments).rev().map(step).map(|(out, z)| (out, options.depth + z)));
        let point = |i: u32| {
            let (out, z) = layers[(i / count) as usize];
            let at = corners[(i % count) as usize] + moves[(i % count) as usize] * out;
            at.extend(z)
        };

        let mut faces: Vec<u32> = Vec::new();
        let mut starts = Vec::new();
        let mut start = 0;
        for ring in &rings {
            starts.push(start);
            start += ring.len() as u32;
        }
        earcut::Earcut::new().earcut(corners.iter().map(|p| p.to_array()), &starts[1..], &mut faces);

        let mut mesh = Loose::default();
        let mut add = |at: DVec3, uv: [f64; 2]| {
            mesh.position.extend(at.as_vec3().to_array());
            mesh.uv.extend(uv.map(|v| v as f32));
        };
        let last = count * (layers.len() as u32 - 1);
        for face in faces.as_chunks::<3>().0 {
            for i in [face[2], face[1], face[0]] {
                add(point(i), point(i).truncate().to_array());
            }
        }
        for i in faces {
            add(point(i + last), point(i + last).truncate().to_array());
        }
        for (ring, start) in rings.iter().zip(starts) {
            let l = ring.len() as u32;
            for j in (0..l).rev() {
                let k = (j + l - 1) % l;
                for layer in 0..layers.len() as u32 - 1 {
                    let (low, high) = (start + count * layer, start + count * (layer + 1));
                    let quad = [low + j, low + k, high + k, high + j].map(point);
                    // The wall's texture runs along whichever axis it follows more.
                    let along_x = (quad[0].y - quad[1].y).abs() < (quad[0].x - quad[1].x).abs();
                    for i in [0, 1, 3, 1, 2, 3] {
                        let at = quad[i];
                        add(at, [if along_x { at.x } else { at.y }, 1.0 - at.z]);
                    }
                }
            }
        }
        mesh.build()
    }

    /// `RoundedBoxGeometry`.
    pub fn rounded_cuboid(size: Vec3, segments: u32, radius: f32) -> Self {
        let size = size.as_dvec3();
        let radius = (radius as f64).min(size.min_element() / 2.0);
        let total = segments * 2 + 1;
        let cube = Self::cuboid_segments(Vec3::ONE, [total; 3]).loose();
        if total == 1 {
            return cube.transformed(Mat4::from_scale(size.as_vec3()));
        }
        let AttributeData::F32(cube) = &cube.attribute("position").unwrap().data else { unreachable!() };
        let inner = size / 2.0 - radius;
        let half = 0.5 / total as f64;
        let (mut position, mut normal, mut uv) = (Vec::new(), Vec::new(), Vec::new());
        // three.js's `Math.sign`, which is 0 at 0.
        let sign = |v: DVec3| DVec3::from(v.to_array().map(|v| if v == 0.0 { 0.0 } else { v.signum() }));
        let sides = cube.len() / 6;
        for (i, p) in cube.as_chunks::<3>().0.iter().enumerate() {
            let p = Vec3::from(*p).as_dvec3();
            let n = (p - sign(p) * half).normalize();
            position.extend((inner * sign(p) + n * radius).as_vec3().to_array());
            normal.extend(n.as_vec3().to_array());
            // Each side's axis and way out, and the axes its texture runs along, turned round or not.
            let (axis, out, u, turn_u, v, turn_v) = [
                (0, 1.0, 2, false, 1, true),
                (0, -1.0, 2, true, 1, true),
                (1, 1.0, 0, true, 2, false),
                (1, -1.0, 0, true, 2, true),
                (2, 1.0, 0, true, 1, true),
                (2, -1.0, 0, false, 1, true),
            ][i * 3 / sides];
            for (along, turned) in [(u, turn_u), (v, turn_v)] {
                // What is left once the side's axis and this one are taken.
                let flat = {
                    let mut n = n;
                    n[3 - axis - along] = 0.0;
                    n.normalize()
                };
                let (arc, middle) = (PI * radius / 2.0, (size[along] - 2.0 * radius).max(0.0));
                let ratio = 0.5 * arc / (arc + middle);
                let turn = 1.0 - (flat[axis] * out).clamp(-1.0, 1.0).acos() / FRAC_PI_4;
                let at = if flat[along] > 0.0 {
                    turn * ratio
                } else {
                    middle / (arc + middle) + ratio + ratio * (1.0 - turn)
                };
                uv.push(if turned { 1.0 - at } else { at } as f32);
            }
        }
        Self::new(position, normal, uv, None)
    }

    /// `TubeGeometry` along an open curve.
    pub fn tube(path: &Curve, tubular: u32, radius: f32, radial: u32) -> Self {
        let lengths = path.lengths();
        let at = |i: u32| Curve::along(&lengths, i as f64 / tubular as f64);
        let mut tangent = path.tangent(at(0));
        // Start square to the axis the curve leaves least along.
        let a = tangent.abs();
        let mut least = a.x;
        let mut axis = DVec3::X;
        if a.y <= least {
            (least, axis) = (a.y, DVec3::Y);
        }
        if a.z <= least {
            axis = DVec3::Z;
        }
        let mut n = tangent.cross(tangent.cross(axis).normalize());
        let (mut position, mut normal, mut uv, mut index) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..=tubular {
            let next = path.tangent(at(i));
            let turn = tangent.cross(next);
            if turn.length() > f64::EPSILON {
                let angle = tangent.dot(next).clamp(-1.0, 1.0).acos();
                n = DMat3::from_axis_angle(turn.normalize(), angle) * n;
            }
            tangent = next;
            let b = tangent.cross(n);
            let center = path.point(at(i));
            for j in 0..=radial {
                let (sin, cos) = (j as f64 / radial as f64 * TAU).sin_cos();
                let out = (n * -cos + b * sin).normalize();
                normal.extend(out.as_vec3().to_array());
                position.extend((center + out * radius as f64).as_vec3().to_array());
                uv.extend([i as f32 / tubular as f32, j as f32 / radial as f32]);
            }
        }
        for j in 1..=tubular {
            for i in 1..=radial {
                let (low, high) = ((radial + 1) * (j - 1) + i, (radial + 1) * j + i);
                index.extend([low - 1, high - 1, low, high - 1, high, low]);
            }
        }
        Self::new(position, normal, uv, Some(index))
    }

    /// `LatheGeometry`: points of radius and height, turned round y.
    ///
    /// # Panics
    /// With fewer than two points.
    pub fn lathe(points: &[[f32; 2]], segments: u32) -> Self {
        let l = points.len();
        assert!(l > 1, "a lathe needs two points");
        let points: Vec<_> = points.iter().map(|p| Vec2::from(*p).as_dvec2()).collect();
        let faces: Vec<_> = points.windows(2).map(|p| DVec2::new(p[1].y - p[0].y, p[0].x - p[1].x)).collect();
        // three.js leaves the last one at its own length.
        let normals: Vec<_> = (0..l)
            .map(|j| match j {
                0 => faces[0].normalize(),
                _ if j == l - 1 => faces[j - 1],
                _ => (faces[j] + faces[j - 1]).normalize(),
            })
            .collect();
        let (mut position, mut normal, mut uv, mut index) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..=segments {
            let (sin, cos) = (i as f64 / segments as f64 * TAU).sin_cos();
            for (j, (p, n)) in points.iter().zip(&normals).enumerate() {
                position.extend(DVec3::new(p.x * sin, p.y, p.x * cos).as_vec3().to_array());
                normal.extend(DVec3::new(n.x * sin, n.y, n.x * cos).as_vec3().to_array());
                uv.extend([i as f32 / segments as f32, j as f32 / (l - 1) as f32]);
            }
        }
        let l = l as u32;
        for i in 0..segments {
            for a in i * l..i * l + l - 1 {
                let (b, c, d) = (a + l, a + l + 1, a + 1);
                index.extend([a, b, d, c, d, b]);
            }
        }
        Self::new(position, normal, uv, Some(index))
    }

    /// `RingGeometry` of one band, from `start` through `length` radians.
    pub fn ring(inner: f32, outer: f32, segments: u32, start: f32, length: f32) -> Self {
        let (mut position, mut uv, mut index) = (Vec::new(), Vec::new(), Vec::new());
        for r in [inner, outer].map(f64::from) {
            for i in 0..=segments {
                let (sin, cos) = (start as f64 + i as f64 / segments as f64 * length as f64).sin_cos();
                position.extend([(r * cos) as f32, (r * sin) as f32, 0.0]);
                uv.extend([r * cos, r * sin].map(|v| ((v / outer as f64 + 1.0) / 2.0) as f32));
            }
        }
        for a in 0..segments {
            let (b, c, d) = (a + segments + 1, a + segments + 2, a + 1);
            index.extend([a, b, d, b, c, d]);
        }
        let normal = [0.0, 0.0, 1.0].repeat(position.len() / 3);
        Self::new(position, normal, uv, Some(index))
    }

    /// `CircleGeometry`.
    pub fn circle(radius: f32, segments: u32) -> Self {
        let (mut position, mut uv, mut index) = (vec![0.0; 3], vec![0.5; 2], Vec::new());
        for i in 0..=segments {
            let (sin, cos) = (i as f64 / segments as f64 * TAU).sin_cos();
            position.extend([(radius as f64 * cos) as f32, (radius as f64 * sin) as f32, 0.0]);
            uv.extend([cos, sin].map(|v| ((v + 1.0) / 2.0) as f32));
        }
        for i in 1..=segments {
            index.extend([i, i + 1, 0]);
        }
        let normal = [0.0, 0.0, 1.0].repeat(position.len() / 3);
        Self::new(position, normal, uv, Some(index))
    }

    /// `IcosahedronGeometry`: a ball of triangles that share no corners, each edge cut into `detail + 1`.
    pub fn icosahedron(radius: f32, detail: u32) -> Self {
        const FACES: [[usize; 3]; 20] = [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        let t = f64::midpoint(1.0, 5.0_f64.sqrt());
        let corners = [
            [-1.0, t, 0.0],
            [1.0, t, 0.0],
            [-1.0, -t, 0.0],
            [1.0, -t, 0.0],
            [0.0, -1.0, t],
            [0.0, 1.0, t],
            [0.0, -1.0, -t],
            [0.0, 1.0, -t],
            [t, 0.0, -1.0],
            [t, 0.0, 1.0],
            [-t, 0.0, -1.0],
            [-t, 0.0, 1.0],
        ]
        .map(DVec3::from);
        Self::polyhedron(&corners, &FACES, radius, detail)
    }

    /// `OctahedronGeometry`.
    pub fn octahedron(radius: f32, detail: u32) -> Self {
        const FACES: [[usize; 3]; 8] =
            [[0, 2, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 2, 5], [1, 5, 3], [1, 3, 4], [1, 4, 2]];
        let corners = [DVec3::X, -DVec3::X, DVec3::Y, -DVec3::Y, DVec3::Z, -DVec3::Z];
        Self::polyhedron(&corners, &FACES, radius, detail)
    }

    /// `DodecahedronGeometry`.
    pub fn dodecahedron(radius: f32, detail: u32) -> Self {
        // Three triangles to each of its twelve sides.
        const SIDES: [[usize; 5]; 12] = [
            [3, 11, 7, 15, 13],
            [7, 19, 17, 6, 15],
            [17, 4, 8, 10, 6],
            [8, 0, 16, 2, 10],
            [0, 12, 1, 18, 16],
            [6, 10, 2, 13, 15],
            [2, 16, 18, 3, 13],
            [18, 1, 9, 11, 3],
            [4, 14, 12, 0, 8],
            [11, 9, 5, 19, 7],
            [19, 5, 14, 4, 17],
            [1, 12, 14, 5, 9],
        ];
        let t = f64::midpoint(1.0, 5.0_f64.sqrt());
        let r = 1.0 / t;
        let mut corners = Vec::new();
        for x in [-1.0, 1.0] {
            for y in [-1.0, 1.0] {
                corners.extend([DVec3::new(x, y, -1.0), DVec3::new(x, y, 1.0)]);
            }
        }
        for of in [|a, b| DVec3::new(0.0, a, b), |a, b| DVec3::new(a, b, 0.0), |a, b| DVec3::new(b, 0.0, a)] {
            corners.extend(
                [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].map(|(a, b): (f64, f64)| of(a * r, b * t)),
            );
        }
        let faces: Vec<_> =
            SIDES.iter().flat_map(|[a, b, c, d, e]| [[*a, *b, *c], [*a, *c, *d], [*a, *d, *e]]).collect();
        Self::polyhedron(&corners, &faces, radius, detail)
    }

    fn polyhedron(corners: &[DVec3], faces: &[[usize; 3]], radius: f32, detail: u32) -> Self {
        let azimuth = |p: DVec3| p.z.atan2(-p.x);
        let cuts = detail + 1;
        let (mut position, mut normal, mut uv) = (Vec::new(), Vec::new(), Vec::new());
        for face in faces {
            let [a, b, c] = face.map(|i| corners[i]);
            let at = |i: u32, j: u32| {
                let up = f64::from(i) / f64::from(cuts);
                let (a, b) = (a.lerp(c, up), b.lerp(c, up));
                let point = if j == 0 && i == cuts { a } else { a.lerp(b, f64::from(j) / f64::from(cuts - i)) };
                point.normalize() * f64::from(radius)
            };
            for i in 0..cuts {
                for j in 0..2 * (cuts - i) - 1 {
                    let k = j / 2;
                    let own = if j % 2 == 0 {
                        [at(i, k + 1), at(i + 1, k), at(i, k)]
                    } else {
                        [at(i, k + 1), at(i + 1, k + 1), at(i + 1, k)]
                    };
                    let flat = (own[2] - own[1]).cross(own[0] - own[1]).normalize();
                    let middle = azimuth((own[0] + own[1] + own[2]) / 3.0);
                    let mut across = own.map(|p| match azimuth(p) / TAU + 0.5 {
                        _ if p.x == 0.0 && p.z == 0.0 => middle / TAU + 0.5,
                        1.0 if middle < 0.0 => 0.0,
                        own => own,
                    });
                    // Where it goes round past the seam.
                    let [least, most] = [f64::min, f64::max].map(|own| own(own(across[0], across[1]), across[2]));
                    if most > 0.9 && least < 0.1 {
                        across.iter_mut().filter(|own| **own < 0.2).for_each(|own| *own += 1.0);
                    }
                    for (p, u) in own.into_iter().zip(across) {
                        position.extend(p.as_vec3().to_array());
                        normal.extend(if detail == 0 { flat } else { p.normalize() }.as_vec3().to_array());
                        let v = (-p.y).atan2(p.x.hypot(p.z)) / PI + 0.5;
                        uv.extend([u as f32, (1.0 - v) as f32]);
                    }
                }
            }
        }
        Self::new(position, normal, uv, None)
    }

    /// `computeVertexNormals`: smooth over shared corners, by the areas of the triangles that meet there.
    pub fn with_normals(&self) -> Self {
        let Some(AttributeData::F32(position)) = self.attribute("position").map(|own| &own.data) else {
            return self.clone();
        };
        let points: Vec<_> = position.as_chunks::<3>().0.iter().map(|p| Vec3::from(*p).as_dvec3()).collect();
        let mut sums = vec![DVec3::ZERO; points.len()];
        let mut add = |own: [usize; 3]| {
            let [a, b, c] = own.map(|i| points[i]);
            let normal = (c - b).cross(a - b);
            own.into_iter().for_each(|i| sums[i] += normal);
        };
        match self.own_index() {
            Some(index) => index.as_chunks::<3>().0.iter().for_each(|own| add(own.map(|i| i as usize))),
            None => (0..points.len() / 3).for_each(|i| add([i * 3, i * 3 + 1, i * 3 + 2])),
        }
        let normal = sums.iter().flat_map(|own| own.normalize_or_zero().as_vec3().to_array()).collect();
        let kept = self.attributes().filter(|(name, _)| *name != "normal").map(|(name, own)| (name, (**own).clone()));
        let attributes = kept.chain([("normal", Attribute::new(AttributeData::F32(normal), 3))]);
        Self::with_attributes(attributes.collect::<Vec<_>>(), self.own_index().map(<[u32]>::to_vec))
    }

    /// `mergeVertices` of the positions alone: corners in one place become one. It has no other attributes.
    pub fn welded(&self) -> Self {
        let Some(AttributeData::F32(all)) = self.attribute("position").map(|own| &own.data) else {
            return self.clone();
        };
        let all = all.as_chunks::<3>().0;
        let (mut known, mut position, mut index) = (HashMap::new(), Vec::new(), Vec::new());
        let mut add = |p: &[f32; 3]| {
            let place = p.map(|v| (f64::from(v) * 1e4 + 0.5) as i64);
            index.push(*known.entry(place).or_insert_with(|| {
                position.extend(p);
                position.len() as u32 / 3 - 1
            }));
        };
        match self.own_index() {
            Some(own) => own.iter().for_each(|i| add(&all[*i as usize])),
            None => all.iter().for_each(add),
        }
        Self::new(position, Vec::new(), Vec::new(), Some(index))
    }

    /// `toNonIndexed`: triangles that share no corners.
    pub fn loose(&self) -> Self {
        let Some(index) = self.own_index() else { return self.clone() };
        fn pick<T: Copy>(data: &[T], size: usize, index: &[u32]) -> Vec<T> {
            index.iter().flat_map(|i| &data[*i as usize * size..][..size]).copied().collect()
        }
        let attributes = self.attributes().map(|(name, own)| {
            let size = own.size as usize;
            let data = match &own.data {
                AttributeData::F32(v) => AttributeData::F32(pick(v, size, index)),
                AttributeData::Unorm8(v) => AttributeData::Unorm8(pick(v, size, index)),
                AttributeData::Snorm8(v) => AttributeData::Snorm8(pick(v, size, index)),
                AttributeData::Unorm16(v) => AttributeData::Unorm16(pick(v, size, index)),
                AttributeData::Snorm16(v) => AttributeData::Snorm16(pick(v, size, index)),
            };
            (name, Attribute::new(data, own.size))
        });
        Self::with_attributes(attributes.collect::<Vec<_>>(), None)
    }

    /// The same shape with every vertex in one colour, and no texture coordinates.
    pub fn painted(&self, color: Color) -> Self {
        let [r, g, b] = color.to_array();
        let colors = AttributeData::F32([r, g, b, 1.0].repeat(self.vertex_count()));
        let kept = self.attributes().filter(|(name, _)| !matches!(*name, "uv" | "color"));
        let attributes = kept.map(|(name, own)| (name, (**own).clone()));
        let attributes = attributes.chain([("color", Attribute::new(colors, 4))]);
        Self::with_attributes(attributes.collect::<Vec<_>>(), self.own_index().map(<[u32]>::to_vec))
    }

    /// `applyMatrix4`, for positions and normals of 32-bit floats.
    pub fn transformed(&self, matrix: Mat4) -> Self {
        let turn = Mat3::from_mat4(matrix).inverse().transpose();
        let attributes = self.attributes().map(|(name, own)| {
            let change: &dyn Fn(Vec3) -> Vec3 = match name {
                "position" => &|p| matrix.transform_point3(p),
                "normal" => &|n| (turn * n).normalize_or_zero(),
                _ => return (name, (**own).clone()),
            };
            let AttributeData::F32(data) = &own.data else { return (name, (**own).clone()) };
            let data = data.as_chunks::<3>().0.iter().flat_map(|v| change(Vec3::from(*v)).to_array()).collect();
            (name, Attribute::new(AttributeData::F32(data), 3))
        });
        Self::with_attributes(attributes.collect::<Vec<_>>(), self.own_index().map(<[u32]>::to_vec))
    }

    /// `mergeGeometries`: one shape of several with the same attributes, of 32-bit floats.
    ///
    /// # Panics
    /// If their attributes differ.
    pub fn merged(parts: &[Self]) -> Self {
        let names: Vec<_> = parts[0].attributes().map(|(name, own)| (name, own.size)).collect();
        let attributes = names.iter().map(|(name, size)| {
            let mut data = Vec::new();
            for part in parts {
                match part.attribute(name).map(|own| (&own.data, own.size)) {
                    Some((AttributeData::F32(own), s)) if s == *size => data.extend_from_slice(own),
                    _ => panic!("the shapes differ in {name}"),
                }
            }
            (*name, Attribute::new(AttributeData::F32(data), *size))
        });
        let mut index = Vec::new();
        let mut start = 0;
        for part in parts {
            let count = part.vertex_count() as u32;
            match part.own_index() {
                Some(own) => index.extend(own.iter().map(|i| i + start)),
                None => index.extend(start..start + count),
            }
            start += count;
        }
        Self::with_attributes(attributes.collect::<Vec<_>>(), Some(index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `new CatmullRomCurve3(…)` with its `getLength`, `getPointAt` and `getTangentAt`.
    #[test]
    fn paths_go_by_their_length() {
        let points = [[0.0, 0.0], [1.0, 0.0], [2.0, 2.0], [5.0, 2.0]];
        let own = Path::new(Curve::new(points.map(|[x, z]| Vec3::new(x, 0.0, z))));
        assert!((own.length() - 6.339946046271366).abs() < 1e-9);
        let [at, onwards] = own.at(0.3);
        assert!(at.distance(DVec3::new(1.3890474229464551, 0.0, 0.7739153995025543)) < 1e-9, "{at}");
        assert!(onwards.distance(DVec3::new(0.2817152820793965, 0.0, 0.9594980457733753)) < 1e-9, "{onwards}");
        assert!(own.at(0.0)[0].length() < 1e-9 && own.at(1.0)[0].distance(DVec3::new(5.0, 0.0, 2.0)) < 1e-9);
    }

    #[test]
    fn polyhedra_are_those_of_three() {
        let sums = |own: &Geometry| {
            ["position", "normal", "uv"].map(|name| {
                let AttributeData::F32(own) = &own.attribute(name).unwrap().data else { panic!("floats") };
                own.iter().enumerate().map(|(i, v)| f64::from(*v) * (i % 7 + 1) as f64).sum::<f64>()
            })
        };
        for (own, count, wanted) in [
            (Geometry::octahedron(1.5, 1), 96, [6.546, 4.364, 377.375]),
            (Geometry::dodecahedron(1.5, 0), 108, [-1.360, 8.134, 451.949]),
            (Geometry::icosahedron(1.5, 1), 240, [-26.121, -17.414, 978.064]),
        ] {
            assert_eq!(own.vertex_count(), count);
            for (own, wanted) in sums(&own).into_iter().zip(wanted) {
                assert!((own - wanted).abs() < 0.002, "{own} is not {wanted}");
            }
        }
    }
}
