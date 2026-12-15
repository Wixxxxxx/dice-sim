use glam::DVec3;

/// A convex shape described only by its furthest point along a direction.
/// This is all GJK needs to know about a shape.
pub trait Support {
    fn support(&self, direction: DVec3) -> DVec3;
}

/// Axis-aligned box.
#[derive(Clone, Copy, Debug)]
pub struct Cuboid {
    pub center: DVec3,
    pub half_extents: DVec3,
}

impl Support for Cuboid {
    fn support(&self, direction: DVec3) -> DVec3 {
        // Maximizing dot(p, direction) over a box is separable per axis: the
        // winning corner takes the sign of `direction` on each axis.
        self.center + self.half_extents.copysign(direction)
    }
}

impl Cuboid {
    pub fn cube(half_extent: f64) -> Self {
        Self {
            center: DVec3::ZERO,
            half_extents: DVec3::splat(half_extent),
        }
    }

    pub fn vertices(&self) -> [DVec3; 8] {
        std::array::from_fn(|i| {
            let sign = |bit: usize| if i >> bit & 1 == 1 { 1.0 } else { -1.0 };
            self.center + self.half_extents * DVec3::new(sign(0), sign(1), sign(2))
        })
    }

    pub fn closest_point(&self, p: DVec3) -> DVec3 {
        p.clamp(
            self.center - self.half_extents,
            self.center + self.half_extents,
        )
    }
}

/// A box with rounded edges and corners: the Minkowski sum of `core` and a
/// ball of `radius`. Collision runs GJK on the sharp core and subtracts the
/// radius, so the fillets are exact spheres and cylinders, not facets.
#[derive(Clone, Copy, Debug)]
pub struct RoundedBox {
    pub core: Cuboid,
    pub radius: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_returns_the_matching_corner() {
        let b = Cuboid {
            center: DVec3::new(0.0, 0.0, 10.0),
            half_extents: DVec3::new(1.0, 2.0, 3.0),
        };
        let p = b.support(DVec3::new(0.3, -5.0, 0.01));
        assert_eq!(p, DVec3::new(1.0, -2.0, 13.0));
    }
}
