use glam::{Mat3, Vec3};

// convex shape described only by its furthest point along a
// local space cenetered on the body origin
pub trait Support {
    fn support(&self, direction: Vec3) -> Vec3;
}

/// Axis-aligned box, centered on the origin, in local body space.
///
/// The only shape so far. When a second shape (Sphere, Capsule, ...)
/// shows up, wrap these in a `Shape` enum at that point — `RigidBody`
/// needs a single sized type to store a shape without generics or a
/// `Box<dyn ...>`, and `match`ing on the enum gives exhaustiveness
/// checking and natural pairwise dispatch for collision routines.
pub struct Cuboid {
    pub half_extents: Vec3,
}

impl Support for Cuboid {
    fn support(&self, direction: Vec3) -> Vec3 {
        // Maximizing dot(p, direction) subject to -h_i <= p_i <= h_i is
        // separable per axis: the maximizing corner has, on each axis,
        // the half-extent's magnitude with the sign of `direction`'s
        // component on that axis — exactly what copysign computes,
        // without needing to check all 8 corners.
        self.half_extents.copysign(direction)
    }
}

impl Cuboid {
    /// A cube: equal half-extent on every axis.
    pub fn cube(half_extent: f32) -> Self {
        Self {
            half_extents: Vec3::splat(half_extent),
        }
    }

    /// Inertia tensor about the center of mass, in local space, for the
    /// given total mass.
    pub fn local_inertia_tensor(&self, mass: f32) -> Mat3 {
        let h: Vec3 = self.half_extents;
        let i: Vec3 = Vec3::new(
            (1.0 / 3.0) * mass * (h.y * h.y + h.z * h.z),
            (1.0 / 3.0) * mass * (h.x * h.x + h.z * h.z),
            (1.0 / 3.0) * mass * (h.x * h.x + h.y * h.y),
        );
        Mat3::from_diagonal(i)
    }

    /// The 8 corners of the box, in local space
    pub fn local_vertices(&self) -> [Vec3; 8] {
        const SIGNS: [Vec3; 8] = [
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(1.0, 1.0, -1.0),
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(1.0, -1.0, 1.0),
            Vec3::new(-1.0, 1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
        ];
        SIGNS.map(|s| s * self.half_extents)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_support_returns_the_matching_corner() {
        let cube = Cuboid::cube(1.0);

        // pushing in a direction with all-positive components should
        // return the all-positive corner, regardless of magnitude
        let p = cube.support(Vec3::new(0.3, 5.0, 0.01));
        assert!(p.abs_diff_eq(Vec3::new(1.0, 1.0, 1.0), 1e-6));

        let p = cube.support(Vec3::new(-0.3, 5.0, -0.01));
        assert!(p.abs_diff_eq(Vec3::new(-1.0, 1.0, -1.0), 1e-6));
    }

    #[test]
    fn non_uniform_box_support_uses_each_axis_half_extent() {
        let b = Cuboid {
            half_extents: Vec3::new(1.0, 2.0, 3.0),
        };

        let p = b.support(Vec3::new(1.0, -1.0, 1.0));
        assert!(p.abs_diff_eq(Vec3::new(1.0, -2.0, 3.0), 1e-6));
    }
}
