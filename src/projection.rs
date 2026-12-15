//! Mollweide projection of the sphere on to the rectangle [-1, 1]².
//!
//! It is equal-area, which is the whole point: on a basin map drawn this way
//! the fraction of the ellipse a colour covers *is* that face's probability
//! for a uniformly random release orientation.

use std::f64::consts::{FRAC_PI_4, PI};

use glam::DVec3;

/// Longitude at the centre of the map. An eighth of a turn keeps the seam at
/// the map's edge from cutting a face in half.
const CENTRAL_MERIDIAN: f64 = FRAC_PI_4;

/// Direction at map position `(x, y)`, or `None` outside the ellipse.
pub fn unproject(x: f64, y: f64) -> Option<DVec3> {
    if x * x + y * y >= 1.0 {
        return None;
    }
    let theta = y.asin();
    let z = (2.0 * theta + (2.0 * theta).sin()) / PI;
    let lon = CENTRAL_MERIDIAN + PI * x / theta.cos();
    let r = (1.0 - z * z).max(0.0).sqrt();
    Some(DVec3::new(r * lon.cos(), r * lon.sin(), z))
}

/// Map position of a unit direction.
pub fn project(d: DVec3) -> (f64, f64) {
    // Solve 2θ + sin 2θ = π z. Bisection, since Newton stalls at the poles.
    let (mut lo, mut hi) = (-PI / 2.0, PI / 2.0);
    for _ in 0..50 {
        let t = 0.5 * (lo + hi);
        if 2.0 * t + (2.0 * t).sin() < PI * d.z {
            lo = t;
        } else {
            hi = t;
        }
    }
    let theta = 0.5 * (lo + hi);
    let lon = (d.y.atan2(d.x) - CENTRAL_MERIDIAN + PI).rem_euclid(2.0 * PI) - PI;
    (lon / PI * theta.cos(), theta.sin())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn round_trips_and_preserves_area() {
        let mut rng = Rng::new(7);
        let (mut inner, n) = (0, 200_000);
        for _ in 0..n {
            let d = rng.direction();
            let (x, y) = project(d);
            assert!(unproject(x, y).unwrap().distance(d) < 1e-6);
            inner += (x * x + y * y < 0.25) as u32;
        }
        // Uniform directions must land uniformly on the ellipse.
        assert!((inner as f64 / n as f64 - 0.25).abs() < 0.004);
    }
}
