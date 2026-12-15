use glam::{DMat3, DQuat, DVec3};

use crate::die::Die;
use crate::shape::{RoundedBox, Support};

/// A rigid body: a shape plus the minimal state needed to place and move it.
/// World-space vertices, inertia and angular velocity are all *derived*, so
/// they can never drift out of sync with the pose.
#[derive(Clone, Debug)]
pub struct RigidBody {
    /// Centre of mass, world space.
    pub position: DVec3,
    pub orientation: DQuat,
    pub linear_velocity: DVec3,
    /// World space. This, not angular velocity, is the state: it is what free
    /// flight conserves.
    pub angular_momentum: DVec3,
    pub mass: f64,
    pub inv_inertia_body: DMat3,
    /// In a body frame centred on the centre of mass.
    pub shape: RoundedBox,
}

impl RigidBody {
    pub fn new(die: &Die) -> Self {
        Self {
            position: DVec3::ZERO,
            orientation: DQuat::IDENTITY,
            linear_velocity: DVec3::ZERO,
            angular_momentum: DVec3::ZERO,
            mass: die.mass,
            inv_inertia_body: die.inertia.inverse(),
            shape: die.shape(),
        }
    }

    pub fn inv_inertia_world(&self) -> DMat3 {
        let r = DMat3::from_quat(self.orientation);
        r * self.inv_inertia_body * r.transpose()
    }

    pub fn angular_velocity(&self) -> DVec3 {
        self.orientation
            * (self.inv_inertia_body * (self.orientation.inverse() * self.angular_momentum))
    }

    pub fn set_angular_velocity(&mut self, w: DVec3) {
        self.angular_momentum = self.inv_inertia_world().inverse() * w;
    }

    pub fn kinetic_energy(&self) -> f64 {
        0.5 * self.mass * self.linear_velocity.length_squared()
            + 0.5 * self.angular_momentum.dot(self.angular_velocity())
    }

    /// Torque-free rotation by `dt` at constant angular momentum.
    ///
    /// Holding L and re-deriving ω as the body turns is what produces the
    /// gyroscopic wobble of a lopsided die; there is no explicit ω×Iω term.
    /// Evaluating ω at the midpoint makes it second order, and the exponential
    /// map keeps the orientation on the unit sphere.
    pub fn rotate(&mut self, dt: f64) {
        let q0 = self.orientation;
        let half = DQuat::from_scaled_axis(self.angular_velocity() * (0.5 * dt));
        self.orientation = half * q0;
        let w = self.angular_velocity();
        self.orientation = (DQuat::from_scaled_axis(w * dt) * q0).normalize();
    }

    /// The sharp core of the shape, posed in the world, ready for GJK.
    pub fn core(&self) -> PosedCore<'_> {
        PosedCore {
            rotation: DMat3::from_quat(self.orientation),
            body: self,
        }
    }
}

pub struct PosedCore<'a> {
    rotation: DMat3,
    body: &'a RigidBody,
}

impl PosedCore<'_> {
    pub fn vertices(&self) -> [DVec3; 8] {
        self.body
            .shape
            .core
            .vertices()
            .map(|v| self.body.position + self.rotation * v)
    }
}

impl Support for PosedCore<'_> {
    fn support(&self, direction: DVec3) -> DVec3 {
        let local = self.rotation.transpose() * direction;
        self.body.position + self.rotation * self.body.shape.core.support(local)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::die::DieSpec;

    #[test]
    fn free_rotation_conserves_energy_and_momentum() {
        // A heavily loaded tensor, so there is real gyroscopic motion.
        let mut body = RigidBody::new(&Die::new(DieSpec::default()));
        body.inv_inertia_body = DMat3::from_diagonal(DVec3::new(1.0, 0.5, 0.25)) * 1e7;
        body.set_angular_velocity(DVec3::new(40.0, 3.0, -25.0));
        let (l0, e0) = (body.angular_momentum, body.kinetic_energy());
        for _ in 0..40_000 {
            body.rotate(1.0 / 4000.0);
        }
        assert_eq!(body.angular_momentum, l0);
        let drift = body.kinetic_energy() / e0 - 1.0;
        assert!(drift.abs() < 1e-4, "{drift}");
    }

    #[test]
    fn free_rotation_is_second_order() {
        let run = |steps: u32| {
            let mut body = RigidBody::new(&Die::new(DieSpec::default()));
            body.inv_inertia_body = DMat3::from_diagonal(DVec3::new(1.0, 0.5, 0.25)) * 1e7;
            body.set_angular_velocity(DVec3::new(20.0, 10.0, -15.0));
            for _ in 0..steps {
                body.rotate(0.2 / steps as f64);
            }
            body.orientation
        };
        let exact = run(1 << 16);
        let error = |steps| run(steps).angle_between(exact);
        let ratio = error(100) / error(200);
        assert!((ratio - 4.0).abs() < 0.3, "{ratio}");
    }
}
