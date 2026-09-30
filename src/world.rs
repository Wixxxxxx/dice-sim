use glam::Vec3;

use crate::RigidBody;

pub const EARTH_GRAVITY: Vec3 = Vec3::new(0.0, 0.0, -9.81);

struct World {
    gravity: Vec3,
    bodies: Vec<RigidBody>,
}

impl World {
    pub fn new(gravity: Vec3) -> Self {
        Self {
            gravity,
            bodies: Vec::new(),
        }
    }

    pub fn add(&mut self, body: RigidBody) -> usize {
        self.bodies.push(body);
        self.bodies.len()
    }

    pub fn step(&mut self, dt: f32) {}
}
