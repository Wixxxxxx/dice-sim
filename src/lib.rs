//! Rigid-body simulation of a drilled-pip die, and the theory to check it with.
//!
//! Everything here is `f64`, SI units, z-up, and free of graphics
//! dependencies; the `dice-sim` binary adds the window on top.

pub mod collision;
pub mod die;
pub mod lab;
pub mod projection;
pub mod rigid_body;
pub mod rng;
pub mod roll;
pub mod shape;
pub mod stats;
pub mod theory;
pub mod world;

pub use die::{Die, DieSpec};
pub use rigid_body::RigidBody;
pub use world::{Material, World};
