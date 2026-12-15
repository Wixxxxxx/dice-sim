//! GJK distance queries and contact generation.

use glam::DVec3;

use crate::rigid_body::RigidBody;
use crate::shape::{Cuboid, Support};

/// Separation of two disjoint convex shapes.
#[derive(Clone, Copy, Debug)]
pub struct Separation {
    pub distance: f64,
    /// Unit vector from `b` towards `a`.
    pub normal: DVec3,
    pub point_a: DVec3,
    pub point_b: DVec3,
}

/// A vertex of the Minkowski difference, with the points that produced it.
#[derive(Clone, Copy, Default)]
struct Vertex {
    w: DVec3,
    a: DVec3,
    b: DVec3,
}

/// Up to four vertices with the barycentric weights of the point on their
/// hull closest to the origin.
#[derive(Clone, Copy, Default)]
struct Simplex {
    v: [Vertex; 4],
    weight: [f64; 4],
    len: usize,
}

impl Simplex {
    fn of(parts: &[(Vertex, f64)]) -> Self {
        let mut s = Self::default();
        for &(v, w) in parts {
            s.v[s.len] = v;
            s.weight[s.len] = w;
            s.len += 1;
        }
        s
    }

    fn blend(&self, f: impl Fn(&Vertex) -> DVec3) -> DVec3 {
        (0..self.len).map(|i| f(&self.v[i]) * self.weight[i]).sum()
    }

    fn closest(&self) -> DVec3 {
        self.blend(|v| v.w)
    }
}

/// Distance between two convex shapes, or `None` if they overlap.
///
/// Walks a simplex inside the Minkowski difference `a - b` towards the
/// origin, keeping at each step only the vertices that support the closest
/// point.
pub fn gjk(a: &impl Support, b: &impl Support) -> Option<Separation> {
    let vertex = |d: DVec3| {
        let (pa, pb) = (a.support(d), b.support(-d));
        Vertex {
            w: pa - pb,
            a: pa,
            b: pb,
        }
    };

    let mut simplex = Simplex::of(&[(vertex(DVec3::Z), 1.0)]);
    let mut p = simplex.closest();
    for _ in 0..64 {
        let d2 = p.length_squared();
        let next = vertex(-p);
        // `p·w / |p|` is a lower bound on the distance, so this is a
        // certificate that `p` is optimal to ~1e-12 relative.
        if d2 - p.dot(next.w) <= 1e-12 * d2 {
            break;
        }
        // Cycling on a vertex we already hold means round-off has won.
        if simplex.v[..simplex.len].iter().any(|v| v.w == next.w) {
            break;
        }
        let [v0, v1, v2, _] = simplex.v;
        let reduced = match simplex.len {
            1 => closest_on_segment(v0, next),
            2 => closest_on_triangle(v0, v1, next),
            _ => closest_on_tetrahedron([v0, v1, v2, next])?,
        };
        let q = reduced.closest();
        if q.length_squared() >= d2 {
            break;
        }
        (simplex, p) = (reduced, q);
        if p.length_squared() < 1e-24 {
            return None;
        }
    }

    let distance = p.length();
    if distance < 1e-12 {
        return None;
    }
    Some(Separation {
        distance,
        normal: p / distance,
        point_a: simplex.blend(|v| v.a),
        point_b: simplex.blend(|v| v.b),
    })
}

fn closest_on_segment(a: Vertex, b: Vertex) -> Simplex {
    let ab = b.w - a.w;
    let t = -a.w.dot(ab) / ab.length_squared();
    if t <= 0.0 {
        Simplex::of(&[(a, 1.0)])
    } else if t >= 1.0 {
        Simplex::of(&[(b, 1.0)])
    } else {
        Simplex::of(&[(a, 1.0 - t), (b, t)])
    }
}

/// Voronoi-region walk (Ericson, *Real-Time Collision Detection*, §5.1.5).
fn closest_on_triangle(a: Vertex, b: Vertex, c: Vertex) -> Simplex {
    let (ab, ac) = (b.w - a.w, c.w - a.w);
    let (d1, d2) = (-ab.dot(a.w), -ac.dot(a.w));
    if d1 <= 0.0 && d2 <= 0.0 {
        return Simplex::of(&[(a, 1.0)]);
    }
    let (d3, d4) = (-ab.dot(b.w), -ac.dot(b.w));
    if d3 >= 0.0 && d4 <= d3 {
        return Simplex::of(&[(b, 1.0)]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return closest_on_segment(a, b);
    }
    let (d5, d6) = (-ab.dot(c.w), -ac.dot(c.w));
    if d6 >= 0.0 && d5 <= d6 {
        return Simplex::of(&[(c, 1.0)]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return closest_on_segment(a, c);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 >= d3 && d5 >= d6 {
        return closest_on_segment(b, c);
    }
    let sum = va + vb + vc;
    Simplex::of(&[(a, va / sum), (b, vb / sum), (c, vc / sum)])
}

/// `None` if the origin is inside.
fn closest_on_tetrahedron(v: [Vertex; 4]) -> Option<Simplex> {
    let mut best: Option<(f64, Simplex)> = None;
    for [i, j, k, opposite] in [[0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2], [1, 3, 2, 0]] {
        let n = (v[j].w - v[i].w).cross(v[k].w - v[i].w);
        let origin_side = -v[i].w.dot(n);
        let inner_side = (v[opposite].w - v[i].w).dot(n);
        // Only faces that separate the origin from the solid can hold the
        // closest point. A flat tetrahedron has no inside, so take them all.
        let flat = inner_side.abs() <= 1e-12 * n.length() * v[opposite].w.distance(v[i].w);
        if flat || origin_side * inner_side < 0.0 {
            let s = closest_on_triangle(v[i], v[j], v[k]);
            let d2 = s.closest().length_squared();
            if best.is_none_or(|(b, _)| d2 < b) {
                best = Some((d2, s));
            }
        }
    }
    best.map(|(_, s)| s)
}

/// One point of contact between the die and something static.
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    /// On the die's surface, world space.
    pub point: DVec3,
    /// Out of the static shape, into the die.
    pub normal: DVec3,
    /// Negative when penetrating.
    pub gap: f64,
}

/// Whether the body's bounding sphere comes within `margin` of the box. A
/// cheap test that skips GJK for a die in mid-air.
fn nearby(body: &RigidBody, other: &Cuboid, margin: f64) -> bool {
    let core = &body.shape.core;
    let reach = core.center.length() + core.half_extents.length() + body.shape.radius + margin;
    body.position
        .distance_squared(other.closest_point(body.position))
        <= reach * reach
}

/// Signed gap between the body and a static box, or infinity if they are
/// clearly apart. Overlapping cores report a penetration of the full fillet.
pub fn gap(body: &RigidBody, other: &Cuboid) -> f64 {
    if !nearby(body, other, 0.0) {
        return f64::INFINITY;
    }
    gjk(&body.core(), other).map_or(0.0, |s| s.distance) - body.shape.radius
}

/// Append every contact between the body and a static box closer than `band`.
///
/// GJK gives the separating normal and one witness point, but a die on its
/// face touches at four corners and on its edge at two. So every core corner
/// lying in the same supporting plane is reported as well.
pub fn collide(body: &RigidBody, other: &Cuboid, band: f64, out: &mut Vec<Contact>) {
    if !nearby(body, other, band) {
        return;
    }
    let core = body.core();
    let Some(s) = gjk(&core, other) else { return };
    let radius = body.shape.radius;
    if s.distance - radius > band {
        return;
    }
    let before = out.len();
    for v in core.vertices() {
        let height = (v - s.point_b).dot(s.normal);
        let over_face = v.distance(other.closest_point(v)) <= height + 1e-9;
        if height - radius <= band && over_face {
            out.push(Contact {
                point: v - s.normal * radius,
                normal: s.normal,
                gap: height - radius,
            });
        }
    }
    if out.len() == before {
        out.push(Contact {
            point: s.point_a - s.normal * radius,
            normal: s.normal,
            gap: s.distance - radius,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use glam::{DMat3, DQuat};

    struct Obb(DVec3, DMat3, DVec3);
    impl Support for Obb {
        fn support(&self, d: DVec3) -> DVec3 {
            self.0 + self.1 * self.2.copysign(self.1.transpose() * d)
        }
    }

    #[test]
    fn face_edge_and_corner_distances_are_exact() {
        let a = Cuboid::cube(1.0);
        let at = |x: f64, y: f64, z: f64| Cuboid {
            center: DVec3::new(x, y, z),
            half_extents: DVec3::ONE,
        };
        for (b, expected) in [
            (at(3.0, 0.2, 0.1), 1.0),
            (at(3.0, 3.0, 0.1), 2f64.sqrt()),
            (at(3.0, -3.0, 3.0), 3f64.sqrt()),
        ] {
            let s = gjk(&a, &b).unwrap();
            assert!((s.distance - expected).abs() < 1e-12, "{s:?}");
            assert!((s.point_a - s.point_b).distance(s.normal * expected) < 1e-12);
        }
        assert!(gjk(&a, &at(1.5, 0.5, -0.5)).is_none());
    }

    #[test]
    fn small_box_over_a_large_slab_matches_the_vertex_height() {
        // The scale ratio of a die on a casino table, with the closed-form
        // answer available: the lowest corner's height.
        let table = Cuboid {
            center: DVec3::new(0.0, 0.0, -0.05),
            half_extents: DVec3::new(1.2, 0.7, 0.05),
        };
        let mut rng = Rng::new(1);
        for _ in 0..20_000 {
            let r = DMat3::from_quat(rng.orientation());
            let h = DVec3::splat(6.2e-3);
            let p = DVec3::new(rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), 0.02);
            let expected = p.z - (r.transpose() * DVec3::Z).abs().dot(h);
            let s = gjk(&Obb(p, r, h), &table).unwrap();
            assert!(
                (s.distance - expected).abs() < 1e-12,
                "{}",
                s.distance - expected
            );
            assert!(s.normal.distance(DVec3::Z) < 1e-9);
        }
    }

    #[test]
    fn random_box_pairs_satisfy_the_optimality_certificate() {
        let mut rng = Rng::new(2);
        let mut separated = 0;
        for _ in 0..50_000 {
            let mut obb = |spread: f64| {
                let q: DQuat = rng.orientation();
                let mut v = || {
                    DVec3::new(
                        rng.range(-spread, spread),
                        rng.range(-spread, spread),
                        rng.range(-spread, spread),
                    )
                };
                Obb(v(), DMat3::from_quat(q), v().abs() / spread + 0.1)
            };
            let (a, b) = (obb(2.0), obb(2.0));
            let Some(s) = gjk(&a, &b) else { continue };
            separated += 1;
            // Upper bound: the witnesses really are that far apart. Lower
            // bound: the plane through them really separates the shapes.
            assert!((s.point_a.distance(s.point_b) - s.distance).abs() < 1e-9);
            let slab = (a.support(-s.normal) - b.support(s.normal)).dot(s.normal);
            assert!((slab - s.distance).abs() < 1e-6, "{slab} {}", s.distance);
        }
        assert!(separated > 10_000);
    }
}
