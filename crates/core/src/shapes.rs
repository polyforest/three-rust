//! three.js's built-in geometries, vertex for vertex.

use crate::Geometry;
use glam::{Vec2, Vec3};
use std::f64::consts::{PI, TAU};

#[derive(Default)]
struct Mesh {
    position: Vec<f32>,
    normal: Vec<f32>,
    uv: Vec<f32>,
    index: Vec<u32>,
}

impl Mesh {
    fn vertex(&mut self, p: [f64; 3], n: [f64; 3], uv: [f64; 2]) {
        self.position.extend(p.map(|v| v as f32));
        self.normal.extend(n.map(|v| v as f32));
        self.uv.extend(uv.map(|v| v as f32));
    }
    fn count(&self) -> u32 {
        self.position.len() as u32 / 3
    }
    fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.index.extend([a, b, d, b, c, d]);
    }
    fn build(self) -> Geometry {
        Geometry::new(self.position, self.normal, self.uv, Some(self.index))
    }
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let length = v.iter().map(|c| c * c).sum::<f64>().sqrt();
    if length == 0.0 { v } else { v.map(|c| c / length) }
}

impl Geometry {
    pub fn cuboid(size: Vec3) -> Self {
        Self::cuboid_segments(size, [1, 1, 1])
    }

    /// `BoxGeometry`, with each side split into segments along x, y and z.
    pub fn cuboid_segments(size: Vec3, segments: [u32; 3]) -> Self {
        let mut mesh = Mesh::default();
        let size = size.to_array().map(f64::from);
        // Axes across, down and out of each side, and which way the first two run.
        for (u, v, w, du, dv, out) in [
            (2, 1, 0, -1.0, -1.0, 1.0),
            (2, 1, 0, 1.0, -1.0, -1.0),
            (0, 2, 1, 1.0, 1.0, 1.0),
            (0, 2, 1, 1.0, -1.0, -1.0),
            (0, 1, 2, 1.0, -1.0, 1.0),
            (0, 1, 2, -1.0, -1.0, -1.0),
        ] {
            let start = mesh.count();
            let (nx, ny) = (segments[u], segments[v]);
            for iy in 0..=ny {
                for ix in 0..=nx {
                    let (s, t) = (ix as f64 / nx as f64, iy as f64 / ny as f64);
                    let (mut p, mut n) = ([0.0; 3], [0.0; 3]);
                    p[u] = (s - 0.5) * size[u] * du;
                    p[v] = (t - 0.5) * size[v] * dv;
                    p[w] = size[w] / 2.0 * out;
                    n[w] = out;
                    mesh.vertex(p, n, [s, 1.0 - t]);
                }
            }
            for iy in 0..ny {
                for ix in 0..nx {
                    let a = start + ix + (nx + 1) * iy;
                    let b = a + nx + 1;
                    mesh.quad(a, b, b + 1, a + 1);
                }
            }
        }
        mesh.build()
    }

    /// `PlaneGeometry`: in x and y, facing +z.
    pub fn plane(size: Vec2, segments: [u32; 2]) -> Self {
        let mut mesh = Mesh::default();
        let [nx, ny] = segments;
        for iy in 0..=ny {
            for ix in 0..=nx {
                let (s, t) = (ix as f64 / nx as f64, iy as f64 / ny as f64);
                let p = [(s - 0.5) * size.x as f64, (0.5 - t) * size.y as f64, 0.0];
                mesh.vertex(p, [0.0, 0.0, 1.0], [s, 1.0 - t]);
            }
        }
        for iy in 0..ny {
            for ix in 0..nx {
                let a = ix + (nx + 1) * iy;
                let b = a + nx + 1;
                mesh.quad(a, b, b + 1, a + 1);
            }
        }
        mesh.build()
    }

    pub fn sphere(radius: f32, width_segments: u32, height_segments: u32) -> Self {
        let mut mesh = Mesh::default();
        let (nx, ny, r) = (width_segments.max(3), height_segments.max(2), radius as f64);
        for iy in 0..=ny {
            let v = iy as f64 / ny as f64;
            // The poles' texture coordinates sit between their neighbours'.
            let shift = if iy == 0 {
                0.5 / nx as f64
            } else if iy == ny {
                -0.5 / nx as f64
            } else {
                0.0
            };
            for ix in 0..=nx {
                let u = ix as f64 / nx as f64;
                let ring = (v * PI).sin();
                let p = [-r * (u * TAU).cos() * ring, r * (v * PI).cos(), r * (u * TAU).sin() * ring];
                mesh.vertex(p, unit(p), [u + shift, 1.0 - v]);
            }
        }
        for iy in 0..ny {
            for ix in 0..nx {
                let b = iy * (nx + 1) + ix;
                let (a, c) = (b + 1, b + nx + 1);
                let d = c + 1;
                if iy != 0 {
                    mesh.index.extend([a, b, d]);
                }
                if iy != ny - 1 {
                    mesh.index.extend([b, c, d]);
                }
            }
        }
        mesh.build()
    }

    /// `CylinderGeometry`, closed at both ends, along y.
    pub fn cylinder(top: f32, bottom: f32, height: f32, radial: u32, segments: u32) -> Self {
        Self::barrel(top, bottom, height, radial, segments, true)
    }

    /// `CylinderGeometry`, open at both ends, along y.
    pub fn open_cylinder(top: f32, bottom: f32, height: f32, radial: u32, segments: u32) -> Self {
        Self::barrel(top, bottom, height, radial, segments, false)
    }

    fn barrel(top: f32, bottom: f32, height: f32, radial: u32, segments: u32, closed: bool) -> Self {
        let mut mesh = Mesh::default();
        let (top, bottom, height) = (top as f64, bottom as f64, height as f64);
        let slope = (bottom - top) / height;
        let row = radial + 1;
        for y in 0..=segments {
            let v = y as f64 / segments as f64;
            let r = v * (bottom - top) + top;
            for x in 0..=radial {
                let u = x as f64 / radial as f64;
                let (sin, cos) = (u * TAU).sin_cos();
                mesh.vertex([r * sin, -v * height + height / 2.0, r * cos], unit([sin, slope, cos]), [u, 1.0 - v]);
            }
        }
        for x in 0..radial {
            for y in 0..segments {
                let a = y * row + x;
                let (b, c, d) = (a + row, a + row + 1, a + 1);
                if top > 0.0 || y != 0 {
                    mesh.index.extend([a, b, d]);
                }
                if bottom > 0.0 || y != segments - 1 {
                    mesh.index.extend([b, c, d]);
                }
            }
        }
        for (r, sign) in [(top, 1.0), (bottom, -1.0)] {
            if r <= 0.0 || !closed {
                continue;
            }
            let center = mesh.count();
            for _ in 0..radial {
                mesh.vertex([0.0, height / 2.0 * sign, 0.0], [0.0, sign, 0.0], [0.5, 0.5]);
            }
            let rim = mesh.count();
            for x in 0..=radial {
                let (sin, cos) = (x as f64 / radial as f64 * TAU).sin_cos();
                let p = [r * sin, height / 2.0 * sign, r * cos];
                mesh.vertex(p, [0.0, sign, 0.0], [cos * 0.5 + 0.5, sin * 0.5 * sign + 0.5]);
            }
            for x in 0..radial {
                let (c, i) = (center + x, rim + x);
                mesh.index.extend(if sign > 0.0 { [i, i + 1, c] } else { [i + 1, i, c] });
            }
        }
        mesh.build()
    }

    pub fn cone(radius: f32, height: f32, radial: u32) -> Self {
        Self::cylinder(0.0, radius, height, radial, 1)
    }

    /// `TorusGeometry`: round z.
    pub fn torus(radius: f32, tube: f32, radial: u32, tubular: u32) -> Self {
        Self::torus_arc(radius, tube, radial, tubular, TAU)
    }

    /// Part of a torus, from the x axis round by `arc`.
    pub fn torus_arc(radius: f32, tube: f32, radial: u32, tubular: u32, arc: f64) -> Self {
        let mut mesh = Mesh::default();
        let (radius, tube) = (radius as f64, tube as f64);
        for j in 0..=radial {
            for i in 0..=tubular {
                let (u, v) = (i as f64 / tubular as f64 * arc, j as f64 / radial as f64 * TAU);
                let ring = radius + tube * v.cos();
                let p = [ring * u.cos(), ring * u.sin(), tube * v.sin()];
                let center = [radius * u.cos(), radius * u.sin(), 0.0];
                let n = unit([p[0] - center[0], p[1] - center[1], p[2]]);
                mesh.vertex(p, n, [i as f64 / tubular as f64, j as f64 / radial as f64]);
            }
        }
        for j in 1..=radial {
            for i in 1..=tubular {
                let row = tubular + 1;
                mesh.quad(row * j + i - 1, row * (j - 1) + i - 1, row * (j - 1) + i, row * j + i);
            }
        }
        mesh.build()
    }
}
