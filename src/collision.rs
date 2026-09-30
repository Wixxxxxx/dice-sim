use crate::{RigidBody, shape::Support};
use glam::Vec3;

pub fn gjk<A: Support, B: Support>(a: &A, b: &B) -> GjkResult {
    GjkResult::Intersecting
}

enum GjkResult {
    Intersecting,
    NotIntersecting,
}

impl Support for RigidBody {
    fn support(&self, direction: Vec3) -> Vec3 {
        let local_dir: Vec3 = self.orientation.inverse() * direction;
        self.position + self.orientation * self.shape.support(local_dir)
    }
}
