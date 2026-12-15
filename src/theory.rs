//! Analytic predictions of the roll probabilities, with no fitted constants.
//!
//! Two results are used. One is exact for a die released gently, where it
//! simply tips over: [`quasi_static`]. The other holds for *any* way of
//! throwing, to first order in the offset. A cube's rotation symmetry leaves
//! only one way for a vector `c` to act on six face probabilities,
//!
//! ```text
//! P(face) = 1/6 + κ · (how far c leans away from that face) / b
//! ```
//!
//! so the dynamics can only choose `κ`. The faces must be ranked by how far
//! the drilling moved the centre of mass along their axis, in the pip ratio
//! 5 : 3 : 1. See [`bias_slope`] and [`symmetric_law`].
//!
//! Write `c` for the centre of mass relative to the die's centre and `b` for
//! the half-width of the sharp core cube inside the fillets. With `n` the
//! direction of "down" seen from the die, the centre of mass sits at height
//!
//! ```text
//! h(n) = b (|n_x| + |n_y| + |n_z|) + r - c·n
//! ```
//!
//! and everything the drilling does to a roll enters through `c`.

use glam::DVec3;

use crate::die::{Die, FACE_NORMALS};

/// d P / d(c/b) for the quasi-static theory at c = 0, exactly 1/(π√3): to
/// first order a face comes up with probability 1/6 + κ c·(−n)/b.
pub const QUASI_STATIC_SLOPE: f64 = 0.183_776_298_473_930_7;

/// The face the die settles on if it tips over without ever building up
/// speed, from rest with body direction `up` pointing up.
///
/// A die on a corner falls directly away from the vertical through its centre
/// of mass until it meets an edge, then falls along that edge to a face. Both
/// legs follow great circles through corner directions, so the basins are the
/// faces of the core cube as seen from the centre of mass. The fillet radius
/// only adds a constant to `h` and drops out.
pub fn quasi_static_face(die: &Die, up: DVec3) -> usize {
    // First face of the core cube hit by a ray going down from `c`.
    let b = die.core_half();
    let down = -up;
    let hit = (0..6)
        .max_by(|&i, &j| {
            let inverse_time = |k: usize| {
                let n = FACE_NORMALS[k];
                n.dot(down) / (b - die.com.dot(n))
            };
            inverse_time(i).total_cmp(&inverse_time(j))
        })
        .unwrap();
    5 - hit
}

/// Probability of each face for a quasi-static drop from a uniformly random
/// orientation: the solid angle of the opposite core face over 4π.
pub fn quasi_static(die: &Die) -> [f64; 6] {
    let b = die.core_half();
    std::array::from_fn(|up| {
        let n = FACE_NORMALS[5 - up];
        let distance = b - die.com.dot(n);
        // Distances to the four sides of the square, in its own plane.
        let axis = n.abs();
        let u = DVec3::new(axis.z, axis.x, axis.y);
        let v = DVec3::new(axis.y, axis.z, axis.x);
        let sides = |t: DVec3| [b - die.com.dot(t), b + die.com.dot(t)];
        // Solid angle of a rectangle with one corner on the perpendicular.
        let quadrant = |x: f64, y: f64| {
            (x * y / (distance * (x * x + y * y + distance * distance).sqrt())).atan()
        };
        let solid_angle: f64 = sides(u)
            .into_iter()
            .flat_map(|x| sides(v).map(|y| quadrant(x, y)))
            .sum();
        solid_angle / (4.0 * std::f64::consts::PI)
    })
}

/// Least-squares slope `κ` of `P = 1/6 + κ c·(−n)/b` through a set of
/// probabilities.
///
/// All the bias a centre-of-mass offset can cause is, to first order, in this
/// one number, which makes it the sharpest single test of theory against
/// simulation.
pub fn bias_slope(die: &Die, p: &[f64; 6]) -> f64 {
    let x = offsets(die);
    let dot: f64 = x.iter().zip(p).map(|(x, p)| x * p).sum();
    dot / x.iter().map(|x| x * x).sum::<f64>()
}

/// Standard error of [`bias_slope`] for `rolls` independent rolls.
pub fn bias_slope_error(die: &Die, rolls: u64) -> f64 {
    // Multinomial covariance p(δ - p) with p = 1/6; the cross terms cancel
    // because the offsets of opposite faces are equal and opposite.
    let sum: f64 = offsets(die).iter().map(|x| x * x).sum();
    (1.0 / (6.0 * rolls as f64 * sum)).sqrt()
}

/// Face probabilities of the first-order symmetry law with slope `kappa`.
pub fn symmetric_law(die: &Die, kappa: f64) -> [f64; 6] {
    offsets(die).map(|x| 1.0 / 6.0 + kappa * x)
}

/// How far the centre of mass leans away from each face, in units of `b`.
fn offsets(die: &Die) -> [f64; 6] {
    FACE_NORMALS.map(|n| -die.com.dot(n) / die.core_half())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::die::{DieSpec, nearest_face};
    use crate::rng::Rng;

    fn loaded() -> Die {
        Die::new(DieSpec {
            load: 30.0,
            ..DieSpec::default()
        })
    }

    #[test]
    fn solid_angles_match_the_basins_they_describe() {
        let die = loaded();
        let p = quasi_static(&die);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let mut rng = Rng::new(8);
        let n = 400_000;
        let mut counts = [0u32; 6];
        for _ in 0..n {
            counts[quasi_static_face(&die, rng.direction())] += 1;
        }
        for i in 0..6 {
            let f = counts[i] as f64 / n as f64;
            assert!(
                (f - p[i]).abs() < 4.0 * (p[i] / n as f64).sqrt(),
                "{f} {}",
                p[i]
            );
        }
    }

    /// The claim behind `quasi_static_face`: rolling downhill on `h` from any
    /// orientation ends on the face it names.
    #[test]
    fn basins_agree_with_gradient_descent_on_the_height() {
        let die = loaded();
        let mut rng = Rng::new(9);
        let (mut wrong, n) = (0, 2000);
        for _ in 0..n {
            let up = rng.direction();
            let mut down = -up;
            for step in 0..6000 {
                let eps = 2e-3 * (1.0 - step as f64 / 6000.0);
                let grad = down.signum() * die.core_half() - die.com;
                let tangent = grad - down * grad.dot(down);
                down = (down - tangent.normalize_or_zero() * eps).normalize();
            }
            wrong += (5 - nearest_face(down) != quasi_static_face(&die, up)) as u32;
        }
        // Finite steps blur the basin boundaries slightly.
        assert!(wrong < n / 100, "{wrong} of {n}");
    }

    #[test]
    fn slope_is_the_derivative_of_the_solid_angle() {
        let die = Die::new(DieSpec {
            load: 0.01,
            ..DieSpec::default()
        });
        let k = bias_slope(&die, &quasi_static(&die));
        assert!((k - QUASI_STATIC_SLOPE).abs() < 1e-6, "{k}");
        let exact = 1.0 / (std::f64::consts::PI * 3f64.sqrt());
        assert!((QUASI_STATIC_SLOPE - exact).abs() < 1e-15);
    }

    #[test]
    fn an_undrilled_die_is_fair() {
        for p in quasi_static(&Die::new(DieSpec::undrilled())) {
            assert!((p - 1.0 / 6.0).abs() < 1e-12);
        }
    }
}
