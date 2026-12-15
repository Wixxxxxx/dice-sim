//! Time stepping: free flight, time of impact, and the contact solver.

use glam::{DMat3, DVec3};

use crate::collision::{Contact, collide, gap};
use crate::die::Die;
use crate::rigid_body::RigidBody;
use crate::shape::Cuboid;

pub const GRAVITY: DVec3 = DVec3::new(0.0, 0.0, -9.81);
/// Fixed simulation step. Impacts are located *within* a step, so this only
/// has to resolve the tumbling, not the collisions.
pub const DT: f64 = 1.0 / 4000.0;

/// Surfaces closer than this are touching.
const CONTACT_BAND: f64 = 5e-6;
/// How deep a new contact may go before the step is cut short at the impact.
const PENETRATION: f64 = 1e-6;
/// Impacts resolved in one step before falling back to position correction.
const MAX_IMPACTS: usize = 16;
const MAX_SWEEPS: usize = 200;
/// The solver stops when no contact's velocity changes by more than this.
const CONVERGED: f64 = 1e-9;

/// Half the density of air times the drag coefficient of a tumbling cube.
const HALF_RHO_CD: f64 = 0.5 * 1.2 * 1.05;

/// How the die and the felt interact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Coefficient of restitution for a brisk impact.
    pub restitution: f64,
    /// Impact speed (m/s) over which restitution fades to zero. Slow contacts
    /// on cloth do not bounce; this is also what lets the die come to rest.
    pub restitution_speed: f64,
    /// Coulomb friction coefficient.
    pub friction: f64,
    /// Effective radius (m) of the contact patch in the cloth. Resists
    /// pivoting about the normal with a torque of up to this times the normal
    /// force. Rolling resistance is deliberately absent: as a dry threshold it
    /// would let a die balance on its edge, which dice do not do.
    pub patch_radius: f64,
}

impl Default for Material {
    /// Plausible values for acrylic on felt over a hard table; not measured.
    fn default() -> Self {
        Self {
            restitution: 0.45,
            restitution_speed: 0.05,
            friction: 0.35,
            patch_radius: 2.0e-4,
        }
    }
}

impl Material {
    fn restitution_at(&self, speed: f64) -> f64 {
        self.restitution * (1.0 - (-speed / self.restitution_speed).exp())
    }
}

/// A single die among static boxes.
pub struct World {
    pub die: RigidBody,
    pub statics: Vec<Cuboid>,
    pub material: Material,
    pub gravity: DVec3,
    pub drag: bool,
    /// Simulated seconds.
    pub time: f64,
    contacts: Vec<Contact>,
}

/// A table top at z = 0, big enough that nothing thrown here leaves it.
pub fn table_top() -> Cuboid {
    Cuboid {
        center: DVec3::new(0.0, 0.0, -0.05),
        half_extents: DVec3::new(5.0, 5.0, 0.05),
    }
}

impl World {
    pub fn new(die: &Die, material: Material, statics: Vec<Cuboid>) -> Self {
        Self {
            die: RigidBody::new(die),
            statics,
            material,
            gravity: GRAVITY,
            drag: true,
            time: 0.0,
            contacts: Vec::with_capacity(16),
        }
    }

    /// Kinetic plus potential energy, with the table top as zero height.
    pub fn energy(&self) -> f64 {
        self.die.kinetic_energy() - self.die.mass * self.gravity.dot(self.die.position)
    }

    pub fn contacts(&self) -> &[Contact] {
        &self.contacts
    }

    pub fn step(&mut self, dt: f64) {
        self.time += dt;
        if self.drag {
            self.apply_drag(dt);
        }

        // Gravity enters in one of two ways. In flight the parabola is exact.
        // In contact the whole remaining impulse goes in first, so that the
        // solver can cancel it; `kicked` remembers that it has.
        let mut kicked = false;
        let mut remaining = dt;
        for _ in 0..MAX_IMPACTS {
            self.find_contacts();
            if !self.contacts.is_empty() {
                let kick = if kicked {
                    DVec3::ZERO
                } else {
                    self.gravity * remaining
                };
                kicked = true;
                self.resolve(kick);
            }

            let g = if kicked { DVec3::ZERO } else { self.gravity };
            let start = self.die.clone();
            let advance = |t: f64| {
                let mut b = start.clone();
                b.position += b.linear_velocity * t + g * (0.5 * t * t);
                b.linear_velocity += g * t;
                b.rotate(t);
                b
            };

            self.die = advance(remaining);
            if self.min_gap(&self.die) >= -PENETRATION {
                return;
            }

            // Something was hit on the way. Bisect for the moment of impact:
            // `lo` is always clear, `hi` always through the surface.
            let (mut lo, mut hi) = (0.0, remaining);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                let g = self.min_gap(&advance(mid));
                if g < -PENETRATION {
                    hi = mid;
                } else {
                    lo = mid;
                    // Close enough to register as contact on the next pass.
                    if g <= 0.0 {
                        break;
                    }
                }
            }
            self.die = advance(lo);
            remaining -= lo;
        }
        self.push_out();
    }

    fn apply_drag(&mut self, dt: f64) {
        // Mean projected area of a convex body is a quarter of its surface.
        let a = self.die.shape.core.half_extents.x + self.die.shape.radius;
        let k = HALF_RHO_CD * 6.0 * a * a / self.die.mass;
        let speed = self.die.linear_velocity.length();
        // Exact solution of v' = -k v², so it can never reverse the motion.
        self.die.linear_velocity /= 1.0 + k * speed * dt;
    }

    /// Smallest signed gap to any static shape.
    fn min_gap(&self, body: &RigidBody) -> f64 {
        self.statics
            .iter()
            .map(|s| gap(body, s))
            .fold(f64::INFINITY, f64::min)
    }

    fn find_contacts(&mut self) {
        self.contacts.clear();
        for s in &self.statics {
            collide(&self.die, s, CONTACT_BAND, &mut self.contacts);
        }
    }

    /// Last resort for a step with too many impacts to resolve one by one.
    fn push_out(&mut self) {
        self.find_contacts();
        if let Some(c) = self.contacts.iter().min_by(|a, b| a.gap.total_cmp(&b.gap))
            && c.gap < 0.0
        {
            self.die.position -= c.normal * c.gap;
        }
    }

    /// Impulses at the current contacts: first whatever impact is happening,
    /// then support against `kick`, the velocity gravity is about to add.
    ///
    /// Newton's restitution law combined with friction can *create* energy in
    /// some configurations. A perfectly plastic impact never does, so the
    /// impact is solved in two phases: compression finds the plastic impulses,
    /// then restitution raises them until each contact separates at `e` times
    /// its approach speed, but only as far as energy conservation allows.
    /// Admissible impulses form a convex set, so every point on the way still
    /// respects the friction cones.
    fn resolve(&mut self, kick: DVec3) {
        let inv_mass = 1.0 / self.die.mass;
        let inv_inertia = self.die.inv_inertia_world();
        let incoming = Motion {
            v: self.die.linear_velocity,
            w: inv_inertia * self.die.angular_momentum,
        };
        let mut solver = Solver {
            inv_mass,
            inv_inertia,
            friction: self.material.friction,
            patch: self.material.patch_radius,
            motion: incoming,
            points: self
                .contacts
                .iter()
                .map(|c| {
                    let r = c.point - self.die.position;
                    let approach = -incoming.at(r).dot(c.normal).min(0.0);
                    let bounce = approach * self.material.restitution_at(approach);
                    Point::new(r, c.normal, bounce, inv_mass, &inv_inertia)
                })
                .collect(),
        };
        let inertia = inv_inertia.inverse();
        let dot = |a: &Motion, b: &Motion| self.die.mass * a.v.dot(b.v) + a.w.dot(inertia * b.w);

        solver.solve(false);
        if solver.points.iter().any(|p| p.bounce > CONVERGED) {
            let plastic = solver.motion;
            solver.solve(true);
            let gain = solver.motion - plastic;
            // Largest s in [0, 1] with |plastic + s gain|² <= |incoming|².
            let a = dot(&gain, &gain);
            let b = dot(&plastic, &gain);
            let c = dot(&plastic, &plastic) - dot(&incoming, &incoming);
            let s = if a + 2.0 * b + c <= 0.0 {
                1.0
            } else {
                ((-b + (b * b - a * c).max(0.0).sqrt()) / a).clamp(0.0, 1.0)
            };
            solver.motion.v = plastic.v + gain.v * s;
            solver.motion.w = plastic.w + gain.w * s;
        }

        // The impact is over; its impulses have no bearing on resting loads.
        for p in &mut solver.points {
            (p.normal, p.tangent, p.spin) = (0.0, DVec3::ZERO, 0.0);
        }
        solver.motion.v += kick;
        solver.solve(false);

        self.die.linear_velocity = solver.motion.v;
        self.die.angular_momentum = inertia * solver.motion.w;
    }
}

#[derive(Clone, Copy)]
struct Motion {
    v: DVec3,
    w: DVec3,
}

impl Motion {
    fn at(&self, r: DVec3) -> DVec3 {
        self.v + self.w.cross(r)
    }
}

impl std::ops::Sub for Motion {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            w: self.w - o.w,
        }
    }
}

/// A contact with its accumulated impulses.
struct Point {
    r: DVec3,
    n: DVec3,
    /// Separation speed wanted by the restitution phase.
    bounce: f64,
    /// Effective masses along the normal, in the tangent plane, and in pivot.
    mass_n: f64,
    mass_t: f64,
    inertia: f64,
    normal: f64,
    tangent: DVec3,
    spin: f64,
}

impl Point {
    fn new(r: DVec3, n: DVec3, bounce: f64, inv_mass: f64, inv_inertia: &DMat3) -> Self {
        let response =
            |a: DVec3, b: DVec3| inv_mass * a.dot(b) + r.cross(a).dot(*inv_inertia * r.cross(b));
        // Largest eigenvalue of the 2x2 tangential response: the step size
        // for which projecting on to the friction disc is sure to converge.
        let (t, u) = n.any_orthonormal_pair();
        let (tt, uu, tu) = (response(t, t), response(u, u), response(t, u));
        let k_t = 0.5 * (tt + uu) + (0.25 * (tt - uu).powi(2) + tu * tu).sqrt();
        Self {
            r,
            n,
            bounce,
            mass_n: 1.0 / response(n, n),
            mass_t: 1.0 / k_t,
            inertia: 1.0 / n.dot(*inv_inertia * n),
            normal: 0.0,
            tangent: DVec3::ZERO,
            spin: 0.0,
        }
    }
}

/// Projected Gauss-Seidel over all contacts, run to convergence. Stopping
/// early would favour whichever corner happens to be visited last, which in an
/// experiment about bias is not a rounding detail.
struct Solver {
    inv_mass: f64,
    inv_inertia: DMat3,
    friction: f64,
    patch: f64,
    motion: Motion,
    points: Vec<Point>,
}

impl Solver {
    fn solve(&mut self, restitution: bool) {
        for _ in 0..MAX_SWEEPS {
            let mut change = 0f64;
            for p in &mut self.points {
                let target = if restitution { p.bounce } else { 0.0 };
                let vn = self.motion.at(p.r).dot(p.n);
                let normal = (p.normal + (target - vn) * p.mass_n).max(0.0);
                let dj = p.n * (normal - p.normal);
                p.normal = normal;
                self.motion.v += dj * self.inv_mass;
                self.motion.w += self.inv_inertia * p.r.cross(dj);
                change = change.max(dj.length() / p.mass_n);

                let v = self.motion.at(p.r);
                let vt = v - p.n * v.dot(p.n);
                let tangent =
                    (p.tangent - vt * p.mass_t).clamp_length_max(self.friction * p.normal);
                let dj = tangent - p.tangent;
                p.tangent = tangent;
                self.motion.v += dj * self.inv_mass;
                self.motion.w += self.inv_inertia * p.r.cross(dj);
                change = change.max(dj.length() / p.mass_t);

                let limit = self.patch * p.normal;
                let spin = (p.spin - self.motion.w.dot(p.n) * p.inertia).clamp(-limit, limit);
                let dl = spin - p.spin;
                p.spin = spin;
                self.motion.w += self.inv_inertia * (p.n * dl);
                change = change.max(dl.abs() / p.inertia * p.r.length());
            }
            if change < CONVERGED {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::die::DieSpec;
    use crate::rng::Rng;
    use glam::DQuat;

    fn world(material: Material) -> World {
        let mut w = World::new(&Die::new(DieSpec::undrilled()), material, vec![table_top()]);
        w.drag = false;
        w
    }

    #[test]
    fn free_flight_follows_the_exact_parabola() {
        let mut w = world(Material::default());
        w.die.position = DVec3::new(0.0, 0.0, 2.0);
        w.die.linear_velocity = DVec3::new(1.0, -0.5, 1.5);
        let start = w.die.clone();
        for _ in 0..1600 {
            w.step(DT);
        }
        let t = 1600.0 * DT;
        let expected = start.position + start.linear_velocity * t + GRAVITY * (0.5 * t * t);
        assert!(w.die.position.distance(expected) < 1e-12);
    }

    #[test]
    fn flat_drop_rebounds_to_e_squared_of_its_height() {
        let m = Material {
            restitution: 0.6,
            restitution_speed: 1e-3,
            ..Material::default()
        };
        let mut w = world(m);
        let h = 0.1;
        w.die.position.z = 8e-3 + h;
        let impact = (2.0 * h / 9.81f64).sqrt();
        let mut apex = 0f64;
        while w.time < impact * 2.15 {
            w.step(DT);
            if w.time > impact * 1.05 {
                apex = apex.max(w.die.position.z - 8e-3);
            }
        }
        assert!((apex / h - 0.36).abs() < 2e-3, "{}", apex / h);
    }

    #[test]
    fn friction_holds_below_the_cone_and_slides_above_it() {
        // Tilting gravity is a ramp without having to build one.
        for (slope, slides) in [(0.30, false), (0.50, true)] {
            let mut w = world(Material {
                friction: 0.4,
                ..Material::default()
            });
            w.die.position.z = 8e-3;
            w.gravity = DVec3::new(slope, 0.0, -1.0) * 9.81;
            for _ in 0..2000 {
                w.step(DT);
            }
            let expected = if slides { 0.5 * 0.1 * 9.81 * 0.25 } else { 0.0 };
            assert!(
                (w.die.position.x - expected).abs() < 1e-4,
                "{slope}: {} vs {expected}",
                w.die.position.x
            );
        }
    }

    /// Tipping over a stuck edge is a pendulum with a closed-form speed. The
    /// energy drift here is the error of the contact integrator.
    #[test]
    fn tipping_over_an_edge_conserves_energy() {
        let mut w = world(Material {
            friction: 100.0,
            patch_radius: 0.0,
            ..Material::default()
        });
        let tilt = DQuat::from_rotation_y(0.7);
        w.die.orientation = tilt;
        let down = tilt.inverse() * DVec3::NEG_Z;
        let die = Die::new(DieSpec::undrilled());
        w.die.position.z = die.com_height(down);
        let e0 = w.energy();
        let drop = |w: &World| e0 - w.die.mass * 9.81 * w.die.position.z;
        let mut worst = 0f64;
        // Until just before the face slaps down.
        while w.die.orientation.to_scaled_axis().y > 0.05 {
            w.step(DT);
            worst = worst.max((w.energy() - e0).abs());
            assert!(w.time < 1.0);
        }
        assert!(worst < 0.01 * drop(&w), "{worst} of {}", drop(&w));
    }

    #[test]
    fn collisions_never_create_energy() {
        let die = Die::new(DieSpec::default());
        let mut rng = Rng::new(3);
        for _ in 0..200 {
            let m = Material {
                restitution: rng.range(0.0, 1.0),
                friction: rng.range(0.0, 1.0),
                ..Material::default()
            };
            let mut w = World::new(&die, m, vec![table_top()]);
            w.die.position.z = 0.05;
            w.die.orientation = rng.orientation();
            w.die
                .set_angular_velocity(rng.direction() * rng.range(0.0, 80.0));
            w.die.linear_velocity = rng.direction();
            let start = w.energy();
            let (mut last, mut gained) = (start, 0.0);
            for _ in 0..4000 {
                w.step(DT);
                let e = w.energy();
                gained += (e - last).max(0.0);
                last = e;
            }
            // Pivoting is integrated to first order, which is worth a few
            // parts in 10^4 over the fastest rolls and ~10^-9 in the typical.
            assert!(gained < 1e-3 * start, "gained {gained} of {start}");
            assert!(last < start);
        }
    }

    #[test]
    fn die_never_sinks_into_the_table() {
        let die = Die::new(DieSpec::default());
        let mut rng = Rng::new(4);
        for _ in 0..200 {
            let mut w = World::new(&die, Material::default(), vec![table_top()]);
            w.die.position.z = 0.1;
            w.die.orientation = rng.orientation();
            w.die.set_angular_velocity(rng.direction() * 60.0);
            for _ in 0..4000 {
                w.step(DT);
                let down = w.die.orientation.inverse() * DVec3::NEG_Z;
                let gap = w.die.position.z - die.com_height(down);
                assert!(gap > -2.0 * PENETRATION, "{gap}");
            }
        }
    }
}
