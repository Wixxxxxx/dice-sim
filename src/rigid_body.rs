use glam::{Mat3, Quat, Vec3};

use crate::shape::Cuboid;
use crate::shape::Support;

/// A rigid body: a shape plus the minimal state needed to place and move
/// it. Vertices, faces, and world-space inertia are all *derived* from
/// this state rather than stored, so they can never drift out of sync
/// with position/orientation.
pub struct RigidBody {
    pub position: Vec3,
    pub orientation: Quat,
    pub linear_velocity: Vec3,
    pub inv_mass: f32,
    pub inv_inertia_body: Mat3,
    pub angular_momentum: Vec3,
    force: Vec3,
    torque: Vec3,
    pub shape: Cuboid,
}

impl RigidBody {
    pub fn cube(position: Vec3, orientation: Quat, half_extent: f32, mass: f32) -> Self {
        let shape: Cuboid = Cuboid::cube(half_extent);
        let inv_inertia_body: Mat3 = shape.local_inertia_tensor(mass).inverse();

        Self {
            position,
            orientation,
            linear_velocity: Vec3::ZERO,
            inv_mass: 1.0 / mass,
            inv_inertia_body,
            angular_momentum: Vec3::ZERO,
            shape,
            force: Vec3::ZERO,
            torque: Vec3::ZERO,
        }
    }

    pub fn apply_force(&mut self, force: Vec3) {
        self.force += force;
    }

    pub fn apply_torque(&mut self, torque: Vec3) {
        self.torque += torque;
    }

    pub fn apply_force_at_point(&mut self, force: Vec3, point: Vec3) {
        self.force += force;
        self.torque += (point - self.position).cross(force)
    }

    pub fn integrate(&mut self, gravity: Vec3, dt: f32) {
        if self.inv_mass > 0.0 {
            self.linear_velocity += gravity * dt;
        }
        self.linear_velocity += self.force * self.inv_mass * dt;
        self.position += self.linear_velocity * dt;

        // Rebuilding I_world^-1 from the current orientation each step is
        // what makes free rotation come out right: with L held constant, w
        // changes as the body turns, which *is* the gyroscopic term.
        // Integrating w directly would need an explicit `w x (I w)`.
        self.angular_momentum += self.torque * dt;
        let w: Vec3 = self.angular_velocity();

        // q' = q + (dt/2) w q, with w as a pure quaternion. w is world-space,
        // so it multiplies from the left. The update is a linearization of the
        // true exponential map and leaves the unit sphere, hence the normalize.
        let w_q: Quat = Quat::from_xyzw(w.x, w.y, w.z, 0.0);
        self.orientation = (self.orientation + (w_q * self.orientation) * (0.5 * dt)).normalize();

        // clear force and torque
        self.torque = Vec3::ZERO;
        self.force = Vec3::ZERO;
    }

    /// The 8 corners of the shape in world space.
    pub fn cube_vertices(&self) -> [Vec3; 8] {
        self.shape
            .local_vertices()
            .map(|v: Vec3| self.position + self.orientation * v)
    }

    pub fn inv_inertia_world(&self) -> Mat3 {
        let r: Mat3 = Mat3::from_quat(self.orientation);
        r * self.inv_inertia_body * r.transpose()
    }

    /// Angular velocity, `w = I_world^-1 L`. Derived rather than stored:
    /// angular momentum is the state, and `inv_inertia_world` depends on
    /// the orientation, so a cached copy would go stale on every rotation.
    pub fn angular_velocity(&self) -> Vec3 {
        self.inv_inertia_world() * self.angular_momentum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_world_vertices_are_centered_and_sized_correctly() {
        let body = RigidBody::cube(Vec3::ZERO, Quat::IDENTITY, 1.0, 1.0);
        let verts = body.cube_vertices();

        // centroid of the 8 corners is the body's position
        let centroid = verts.iter().copied().sum::<Vec3>() / 8.0;
        assert!(centroid.abs_diff_eq(Vec3::ZERO, 1e-6));

        // every corner is half_extent away from center on each axis
        for v in verts {
            assert!((v.x.abs() - 1.0).abs() < 1e-6);
            assert!((v.y.abs() - 1.0).abs() < 1e-6);
            assert!((v.z.abs() - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn torque_free_spin_conserves_momentum_and_unit_orientation() {
        let mut body = RigidBody::cube(Vec3::ZERO, Quat::IDENTITY, 1.0, 2.0);
        body.angular_momentum = Vec3::new(0.4, 1.0, -0.3);
        let l0 = body.angular_momentum;

        for _ in 0..10_000 {
            body.integrate(Vec3::ZERO, 1.0 / 240.0);
        }

        // no torque, so L is untouched by the integrator
        assert!(body.angular_momentum.abs_diff_eq(l0, 1e-6));
        // the linearized quaternion update is renormalized every step
        assert!((body.orientation.length() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn spin_about_a_principal_axis_advances_by_omega_dt() {
        // A cube is inertially isotropic, so spinning about any axis is a
        // steady rotation: no gyroscopic wobble to muddy the angle check.
        let mut body = RigidBody::cube(Vec3::ZERO, Quat::IDENTITY, 1.0, 3.0);
        body.angular_momentum = Vec3::Y;
        let w = body.angular_velocity().length();

        let dt = 1.0 / 4096.0;
        let steps = 2048;
        for _ in 0..steps {
            body.integrate(Vec3::ZERO, dt);
        }

        let expected = w * dt * steps as f32;
        let actual = body.orientation.to_scaled_axis().length();
        // first-order integrator, so allow a little drift over the arc
        assert!((actual - expected).abs() < 1e-3, "{actual} vs {expected}");
    }

    #[test]
    fn constant_force_accelerates_along_the_semi_implicit_path() {
        let mut body = RigidBody::cube(Vec3::ZERO, Quat::IDENTITY, 1.0, 2.0);
        let dt = 0.5;
        body.apply_force(Vec3::new(0.0, -4.0, 0.0));
        body.integrate(Vec3::ZERO, dt);

        // v = (f/m) dt = -1, and semi-implicit moves by the *new* v
        assert!(
            body.linear_velocity
                .abs_diff_eq(Vec3::new(0.0, -1.0, 0.0), 1e-6)
        );
        assert!(body.position.abs_diff_eq(Vec3::new(0.0, -0.5, 0.0), 1e-6));
    }

    #[test]
    fn inv_inertia_world_matches_local_at_identity_orientation() {
        let body = RigidBody::cube(Vec3::ZERO, Quat::IDENTITY, 1.0, 2.0);
        assert!(
            body.inv_inertia_world()
                .abs_diff_eq(body.inv_inertia_body, 1e-6)
        );
    }
}
