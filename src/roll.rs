//! Throwing the die and reading the result.

use glam::{DQuat, DVec3};

use crate::die::{Die, nearest_face};
use crate::rng::Rng;
use crate::world::{DT, Material, World, table_top};

/// Initial conditions of a roll.
#[derive(Clone, Copy, Debug)]
pub struct Throw {
    /// Height of the die's lowest point above the table.
    pub clearance: f64,
    pub orientation: DQuat,
    pub velocity: DVec3,
    pub angular_velocity: DVec3,
}

/// Spread of a casual hand throw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrowStyle {
    pub clearance: (f64, f64),
    /// Horizontal, m/s.
    pub speed: (f64, f64),
    /// Vertical, m/s, downwards.
    pub drop_speed: (f64, f64),
    /// rad/s.
    pub spin: (f64, f64),
}

impl Default for ThrowStyle {
    fn default() -> Self {
        Self {
            clearance: (0.08, 0.16),
            speed: (0.4, 0.9),
            drop_speed: (0.0, 0.5),
            spin: (15.0, 60.0),
        }
    }
}

impl ThrowStyle {
    /// Let go of the die at rest, already touching the table, so that it just
    /// tips over. This is the case the quasi-static theory solves exactly.
    pub const GENTLE: Self = Self {
        clearance: (0.0, 0.0),
        speed: (0.0, 0.0),
        drop_speed: (0.0, 0.0),
        spin: (0.0, 0.0),
    };
}

impl Throw {
    /// Release from rest with the body direction `up` pointing at the ceiling.
    ///
    /// On a uniform table nothing depends on the compass heading, so `up` is
    /// the *only* thing that matters about the orientation, and a map over the
    /// sphere of `up` directions covers every possible drop.
    pub fn drop(up: DVec3, clearance: f64) -> Self {
        Self {
            clearance,
            orientation: DQuat::from_rotation_arc(up, DVec3::Z),
            velocity: DVec3::ZERO,
            angular_velocity: DVec3::ZERO,
        }
    }

    /// A throw along +x with a uniformly random orientation and spin axis.
    pub fn random(style: &ThrowStyle, rng: &mut Rng) -> Self {
        let mut within = |(lo, hi)| rng.range(lo, hi);
        let clearance = within(style.clearance);
        let velocity = DVec3::new(within(style.speed), 0.0, -within(style.drop_speed));
        let spin = within(style.spin);
        Self {
            clearance,
            orientation: rng.orientation(),
            velocity,
            angular_velocity: rng.direction() * spin,
        }
    }

    /// Put the world's die at the start of this throw, above `(x, y)`.
    pub fn apply(&self, die: &Die, world: &mut World, x: f64, y: f64) {
        let down = self.orientation.inverse() * DVec3::NEG_Z;
        let body = &mut world.die;
        body.position = DVec3::new(x, y, self.clearance + die.com_height(down));
        body.orientation = self.orientation;
        body.linear_velocity = self.velocity;
        body.set_angular_velocity(self.angular_velocity);
    }
}

/// Index of the face pointing up.
pub fn up_face(orientation: DQuat) -> usize {
    nearest_face(orientation.inverse() * DVec3::Z)
}

/// Roll on an open table and return the index of the face that ends up on top.
///
/// Stops as soon as the result is decided rather than waiting for rest: once
/// the total energy is too low to lift the centre of mass over the lowest
/// edge, the die cannot leave the face it is on, because energy only falls.
pub fn roll(die: &Die, material: Material, throw: &Throw) -> usize {
    let mut world = World::new(die, material, vec![table_top()]);
    throw.apply(die, &mut world, 0.0, 0.0);
    let barrier = die.mass * 9.81 * die.min_saddle_height();
    while world.time < 20.0 {
        for _ in 0..8 {
            world.step(DT);
        }
        if world.energy() < barrier {
            break;
        }
    }
    up_face(world.die.orientation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::die::DieSpec;

    #[test]
    fn early_stopping_agrees_with_waiting_for_rest() {
        let die = Die::new(DieSpec::default());
        let mut rng = Rng::new(5);
        for _ in 0..300 {
            let throw = Throw::random(&ThrowStyle::default(), &mut rng);
            let predicted = roll(&die, Material::default(), &throw);
            let mut world = World::new(&die, Material::default(), vec![table_top()]);
            throw.apply(&die, &mut world, 0.0, 0.0);
            while world.time < 5.0 {
                world.step(DT);
            }
            assert_eq!(up_face(world.die.orientation), predicted);
            let up = world.die.orientation.inverse() * DVec3::Z;
            assert!(up.abs().max_element() > 1.0 - 1e-5, "not flat: {up}");
            assert!(world.die.linear_velocity.length() < 1e-3);
        }
    }

    /// The headline check of simulation against theory. Comparing release by
    /// release, not just totals, takes the sampling noise out of it.
    #[test]
    fn gentle_releases_land_where_the_theory_says() {
        let die = Die::new(DieSpec {
            load: 10.0,
            ..DieSpec::default()
        });
        let mut rng = Rng::new(6);
        let n = 20_000;
        let mut wrong = 0;
        for _ in 0..n {
            let up = rng.direction();
            let simulated = roll(&die, Material::default(), &Throw::drop(up, 0.0));
            wrong += (simulated != crate::theory::quasi_static_face(&die, up)) as u32;
        }
        println!("{wrong} of {n} differ");
        assert!(wrong < n / 500, "{wrong} of {n}");
    }
}
