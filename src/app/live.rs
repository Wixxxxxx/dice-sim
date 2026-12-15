//! The die in the window: one roll at a time, in (scaled) real time.

use dice_sim::lab::Setup;
use dice_sim::rng::Rng;
use dice_sim::roll::{Throw, up_face};
use dice_sim::shape::Cuboid;
use dice_sim::world::DT;
use dice_sim::{Die, World};
use glam::{DQuat, DVec3};

/// Inside dimensions of the table, in metres.
pub const TABLE_HALF_LENGTH: f64 = 1.10;
pub const TABLE_HALF_WIDTH: f64 = 0.45;
pub const RAIL_HEIGHT: f64 = 0.045;
pub const RAIL_WIDTH: f64 = 0.06;

/// Seconds without motion before a roll counts as finished.
const REST_TIME: f64 = 0.15;
/// Never simulate more than this much per frame, so that a stalled window
/// resumes where it left off instead of racing to catch up.
const MAX_FRAME: f64 = 0.05;

pub struct Live {
    pub die: Die,
    pub world: World,
    rng: Rng,
    backlog: f64,
    still_for: f64,
    /// Index of the face that came up, once the die has stopped.
    pub result: Option<usize>,
    /// Pose at the previous frame, for motion blur.
    previous: (DVec3, DQuat),
}

impl Live {
    pub fn new(setup: &Setup, seed: u64) -> Self {
        let die = Die::new(setup.spec);
        let mut live = Self {
            world: World::new(&die, setup.material, casino_table()),
            die,
            rng: Rng::new(seed),
            backlog: 0.0,
            still_for: 0.0,
            result: None,
            previous: (DVec3::ZERO, DQuat::IDENTITY),
        };
        live.throw(setup);
        live
    }

    pub fn throw(&mut self, setup: &Setup) {
        self.die = Die::new(setup.spec);
        self.world = World::new(&self.die, setup.material, casino_table());
        let throw = Throw::random(&setup.style, &mut self.rng);
        // Start up-table by about the distance the throw will carry.
        let x = -0.35 * throw.velocity.x;
        throw.apply(&self.die, &mut self.world, x, 0.0);
        self.backlog = 0.0;
        self.still_for = 0.0;
        self.result = None;
        self.previous = self.pose();
    }

    /// Advance by `seconds` of simulated time.
    pub fn advance(&mut self, seconds: f64) {
        self.previous = self.pose();
        if self.result.is_some() {
            return;
        }
        self.backlog += seconds.min(MAX_FRAME);
        while self.backlog >= DT {
            self.backlog -= DT;
            self.world.step(DT);
            let body = &self.world.die;
            let moving =
                body.linear_velocity.length() > 2e-3 || body.angular_velocity().length() > 0.2;
            self.still_for = if moving { 0.0 } else { self.still_for + DT };
            if self.still_for > REST_TIME {
                self.result = Some(up_face(body.orientation));
                break;
            }
        }
    }

    /// Geometric centre (not the centre of mass) and orientation.
    pub fn pose(&self) -> (DVec3, DQuat) {
        let body = &self.world.die;
        (
            body.position - body.orientation * self.die.com,
            body.orientation,
        )
    }

    pub fn previous_pose(&self) -> (DVec3, DQuat) {
        self.previous
    }
}

fn casino_table() -> Vec<Cuboid> {
    let (l, w) = (TABLE_HALF_LENGTH, TABLE_HALF_WIDTH);
    let mut boxes = vec![Cuboid {
        center: DVec3::new(0.0, 0.0, -0.05),
        half_extents: DVec3::new(l + RAIL_WIDTH, w + RAIL_WIDTH, 0.05),
    }];
    let half = 0.5 * RAIL_WIDTH;
    let up = 0.5 * RAIL_HEIGHT;
    for s in [-1.0, 1.0] {
        boxes.push(Cuboid {
            center: DVec3::new(0.0, s * (w + half), up),
            half_extents: DVec3::new(l + RAIL_WIDTH, half, up),
        });
        boxes.push(Cuboid {
            center: DVec3::new(s * (l + half), 0.0, up),
            half_extents: DVec3::new(half, w + RAIL_WIDTH, up),
        });
    }
    boxes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_throw_stays_on_the_table_and_comes_to_rest() {
        let setup = Setup::default();
        let mut live = Live::new(&setup, 1);
        for _ in 0..200 {
            live.throw(&setup);
            while live.result.is_none() {
                live.advance(1.0 / 60.0);
                assert!(live.world.time < 10.0);
            }
            let p = live.pose().0;
            assert!(p.x.abs() < TABLE_HALF_LENGTH && p.y.abs() < TABLE_HALF_WIDTH);
            assert!((p.z - 8e-3).abs() < 2e-5, "{p}");
        }
    }
}
