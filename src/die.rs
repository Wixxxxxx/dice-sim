//! Geometry and mass properties of a drilled die.
//!
//! Faces are laid out as on a western die: opposite faces sum to seven and
//! 1-2-3 run counter-clockwise about their shared corner. In the body frame
//! 1, 2, 3 face +x, +y, +z.

use std::f64::consts::PI;

use glam::{DMat3, DVec3};

use crate::shape::{Cuboid, RoundedBox};

/// Outward normal of the face showing `i + 1` pips.
pub const FACE_NORMALS: [DVec3; 6] = [
    DVec3::X,
    DVec3::Y,
    DVec3::Z,
    DVec3::NEG_Z,
    DVec3::NEG_Y,
    DVec3::NEG_X,
];

/// Pip positions on each face, in units of the pip spacing along the two
/// in-plane axes that follow the face's axis cyclically.
const PIP_LAYOUT: [&[(f64, f64)]; 6] = [
    &[(0.0, 0.0)],
    &[(-1.0, -1.0), (1.0, 1.0)],
    &[(-1.0, -1.0), (0.0, 0.0), (1.0, 1.0)],
    &[(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)],
    &[
        (-1.0, -1.0),
        (-1.0, 1.0),
        (0.0, 0.0),
        (1.0, -1.0),
        (1.0, 1.0),
    ],
    &[
        (-1.0, -1.0),
        (-1.0, 0.0),
        (-1.0, 1.0),
        (1.0, -1.0),
        (1.0, 0.0),
        (1.0, 1.0),
    ],
];

/// Dimensions of a die, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DieSpec {
    /// Half the face-to-face width.
    pub half_width: f64,
    /// Radius of the rounded edges and corners.
    pub fillet: f64,
    /// Radius of a pip where it breaks the surface.
    pub pip_radius: f64,
    /// Depth of a pip. Zero gives an undrilled, perfectly fair die.
    pub pip_depth: f64,
    /// Distance from the face centre to the outer pips, along each axis.
    pub pip_spacing: f64,
    /// kg/m^3.
    pub density: f64,
    /// Multiplies the centre-of-mass offset that the drilling produces.
    /// 1 is a real die; larger values are a hypothetical loaded die, useful
    /// because the true bias is tiny and takes millions of rolls to resolve.
    pub load: f64,
}

impl Default for DieSpec {
    /// A 16 mm acrylic die with unfilled, spherical-bottomed pips.
    fn default() -> Self {
        Self {
            half_width: 8.0e-3,
            fillet: 1.8e-3,
            pip_radius: 1.6e-3,
            pip_depth: 1.0e-3,
            pip_spacing: 3.9e-3,
            density: 1190.0,
            load: 1.0,
        }
    }
}

impl DieSpec {
    pub fn undrilled() -> Self {
        Self {
            pip_depth: 0.0,
            ..Self::default()
        }
    }

    /// Centres of every pip's rim on the (undrilled) surface, with the face
    /// normal they are drilled along.
    pub fn pips(&self) -> impl Iterator<Item = (DVec3, DVec3)> + use<> {
        let spec = *self;
        FACE_NORMALS
            .iter()
            .zip(PIP_LAYOUT)
            .flat_map(move |(&n, layout)| {
                let axis = n.abs();
                // Cyclic successors of the face axis: x -> y -> z -> x.
                let u = DVec3::new(axis.z, axis.x, axis.y);
                let v = DVec3::new(axis.y, axis.z, axis.x);
                layout.iter().map(move |&(a, b)| {
                    (n * spec.half_width + (u * a + v * b) * spec.pip_spacing, n)
                })
            })
    }
}

/// Volume, first and second moments (`∫ x xᵀ dV`) of a solid at unit density.
#[derive(Clone, Copy)]
struct Moments {
    volume: f64,
    first: DVec3,
    second: DMat3,
}

fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// Closed form for a cube of half-width `b` swept by a ball of radius `r`:
/// the core, six slabs, twelve quarter-cylinders and eight ball octants.
fn rounded_cube_moments(b: f64, r: f64) -> Moments {
    let (b2, b3) = (b * b, b * b * b);
    let (r2, r3, r4, r5) = (r * r, r.powi(3), r.powi(4), r.powi(5));

    let volume = 8.0 * b3 + 24.0 * b2 * r + 6.0 * PI * b * r2 + 4.0 / 3.0 * PI * r3;

    // ∫ x² dV, the same on every axis.
    let core = 8.0 * b3 * b2 / 3.0;
    let slabs_x = 8.0 * b2 * ((b + r).powi(3) - b3) / 3.0;
    let slabs_yz = 16.0 * b2 * r * b2 / 3.0;
    let edges_along_x = PI * r2 * 2.0 * b3 / 3.0;
    let edges_across_x = 16.0 * b * (b2 * PI * r2 / 4.0 + 2.0 * b * r3 / 3.0 + PI * r4 / 16.0);
    let corners = 8.0 * (b2 * PI * r3 / 6.0 + 2.0 * b * PI * r4 / 16.0 + PI * r5 / 30.0);
    let xx = core + slabs_x + slabs_yz + edges_along_x + edges_across_x + corners;

    Moments {
        volume,
        first: DVec3::ZERO,
        second: DMat3::from_diagonal(DVec3::splat(xx)),
    }
}

/// Spherical cap of rim radius `a` and depth `d`, drilled into a flat face at
/// `rim` against its outward normal `n`.
fn cap_moments(rim: DVec3, n: DVec3, a: f64, d: f64) -> Moments {
    // The squared radius of the slice at depth s is quadratic in s, so every
    // integrand below is a polynomial of degree <= 4 and 3-point
    // Gauss-Legendre is exact.
    let sphere = (a * a + d * d) / (2.0 * d);
    let k = 0.6f64.sqrt();
    let (mut volume, mut s1, mut s2, mut radial) = (0.0, 0.0, 0.0, 0.0);
    for (x, w) in [(-k, 5.0 / 9.0), (0.0, 8.0 / 9.0), (k, 5.0 / 9.0)] {
        let s = 0.5 * d * (1.0 + x);
        let from_centre = s + sphere - d;
        let rho2 = sphere * sphere - from_centre * from_centre;
        let da = PI * rho2 * w * 0.5 * d;
        volume += da;
        s1 += da * s;
        s2 += da * s * s;
        radial += da * rho2 / 4.0;
    }

    let first = rim * volume - n * s1;
    let nn = outer(n, n);
    let second = outer(rim, rim) * volume - (outer(rim, n) + outer(n, rim)) * s1
        + nn * s2
        + (DMat3::IDENTITY - nn) * radial;
    Moments {
        volume,
        first,
        second,
    }
}

/// A die with its mass properties worked out.
#[derive(Clone, Copy, Debug)]
pub struct Die {
    pub spec: DieSpec,
    pub mass: f64,
    /// Centre of mass relative to the geometric centre, body frame.
    pub com: DVec3,
    /// Inertia tensor about the centre of mass, body frame.
    pub inertia: DMat3,
}

impl Die {
    pub fn new(spec: DieSpec) -> Self {
        let mut m = rounded_cube_moments(spec.half_width - spec.fillet, spec.fillet);
        if spec.pip_depth > 0.0 {
            for (rim, n) in spec.pips() {
                let cap = cap_moments(rim, n, spec.pip_radius, spec.pip_depth);
                m.volume -= cap.volume;
                m.first -= cap.first;
                m.second -= cap.second;
            }
        }

        let com = m.first / m.volume;
        // Parallel axis on the raw second moment, then I = tr(S) 1 - S.
        let s = m.second - outer(com, com) * m.volume;
        let trace = s.x_axis.x + s.y_axis.y + s.z_axis.z;
        Self {
            spec,
            mass: m.volume * spec.density,
            com: com * spec.load,
            inertia: (DMat3::IDENTITY * trace - s) * spec.density,
        }
    }

    /// Half-width of the sharp core cube that the fillets are swept around.
    pub fn core_half(&self) -> f64 {
        self.spec.half_width - self.spec.fillet
    }

    /// Collision shape, in a body frame whose origin is the centre of mass.
    /// The pips are concave, so against anything flat they do not matter: the
    /// convex hull of the drilled die is the undrilled one.
    pub fn shape(&self) -> RoundedBox {
        RoundedBox {
            core: Cuboid {
                center: -self.com,
                half_extents: DVec3::splat(self.core_half()),
            },
            radius: self.spec.fillet,
        }
    }

    /// Height of the centre of mass above a plane the die is touching, when
    /// `down` (unit, body frame) is the direction towards the plane. Times
    /// `m g`, this is the potential landscape that decides every roll.
    pub fn com_height(&self, down: DVec3) -> f64 {
        self.core_half() * down.abs().element_sum() + self.spec.fillet - self.com.dot(down)
    }

    /// Lowest centre-of-mass height from which the die can still tip over an
    /// edge on to another face. Below this energy the result is decided.
    pub fn min_saddle_height(&self) -> f64 {
        let b = self.core_half();
        let c = self.com.abs();
        // The nearest edge is the one the centre of mass leans towards most.
        let d = DVec3::splat(b) - c;
        let edge = |u: f64, v: f64| u.hypot(v);
        edge(d.x, d.y).min(edge(d.y, d.z)).min(edge(d.z, d.x)) + self.spec.fillet
    }
}

/// Index of the face whose normal is closest to `dir` (body frame).
pub fn nearest_face(dir: DVec3) -> usize {
    (0..6)
        .max_by(|&a, &b| {
            FACE_NORMALS[a]
                .dot(dir)
                .total_cmp(&FACE_NORMALS[b].dot(dir))
        })
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force midpoint integration over a voxel grid.
    fn voxel_moments(spec: &DieSpec, n: usize) -> (f64, DVec3, DMat3) {
        let a = spec.half_width;
        let h = 2.0 * a / n as f64;
        let b = a - spec.fillet;
        let sphere = (spec.pip_radius.powi(2) + spec.pip_depth.powi(2)) / (2.0 * spec.pip_depth);
        let pips: Vec<DVec3> = spec
            .pips()
            .map(|(p, nrm)| p + nrm * (sphere - spec.pip_depth))
            .collect();
        let (mut vol, mut first, mut second) = (0.0, DVec3::ZERO, DMat3::ZERO);
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let p = DVec3::new(i as f64, j as f64, k as f64) * h + (0.5 * h - a);
                    let q = (p.abs() - b).max(DVec3::ZERO);
                    let drilled = || pips.iter().any(|c| c.distance_squared(p) < sphere * sphere);
                    if q.length_squared() <= spec.fillet.powi(2) && !drilled() {
                        vol += 1.0;
                        first += p;
                        second += outer(p, p);
                    }
                }
            }
        }
        let dv = h * h * h;
        (vol * dv, first * dv, second * dv)
    }

    #[test]
    fn mass_properties_match_voxel_integration() {
        let spec = DieSpec::default();
        let die = Die::new(spec);
        let (vol, first, second) = voxel_moments(&spec, 240);
        let com = first / vol;

        assert!((die.mass / (vol * spec.density) - 1.0).abs() < 1e-3);
        assert!(
            (die.com - com).length() < 0.02 * com.length(),
            "{} {com}",
            die.com
        );
        let s = second - outer(com, com) * vol;
        let tr = s.x_axis.x + s.y_axis.y + s.z_axis.z;
        let inertia = (DMat3::IDENTITY * tr - s) * spec.density;
        let scale = inertia.x_axis.x;
        assert!(die.inertia.abs_diff_eq(inertia, 2e-3 * scale));
    }

    #[test]
    fn centre_of_mass_leans_to_the_low_faces() {
        let c = Die::new(DieSpec::default()).com;
        // Pip deficits are 5, 3 and 1 on the 1-6, 2-5 and 3-4 axes.
        assert!((c.x / c.z - 5.0).abs() < 1e-9 && (c.y / c.z - 3.0).abs() < 1e-9);
        assert!(c.z > 0.0);
        assert!(Die::new(DieSpec::undrilled()).com.length() < 1e-18);
    }

    #[test]
    fn opposite_faces_sum_to_seven_and_have_the_right_pips() {
        for i in 0..6 {
            assert_eq!(FACE_NORMALS[i], -FACE_NORMALS[5 - i]);
            let on_face = DieSpec::default()
                .pips()
                .filter(|(_, n)| *n == FACE_NORMALS[i]);
            assert_eq!(on_face.count(), i + 1);
        }
    }
}
