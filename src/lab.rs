//! Background experiments: the basin map and the running tally of rolls.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock};
use std::thread::JoinHandle;

use crate::die::{Die, DieSpec};
use crate::projection::unproject;
use crate::rng::Rng;
use crate::roll::{Throw, ThrowStyle, roll};
use crate::world::Material;

pub const MAP_WIDTH: usize = 512;
pub const MAP_HEIGHT: usize = 256;

/// The map is filled in on ever finer grids, so it is readable at once.
const COARSEST: usize = 16;
const EMPTY: u8 = u8::MAX;

/// Everything that determines the outcome statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Setup {
    pub spec: DieSpec,
    pub material: Material,
    pub style: ThrowStyle,
    /// Release height for the basin map, in metres.
    pub drop_height: f64,
}

/// Direction shown by a pixel of the basin map; `None` outside the ellipse.
pub fn pixel_direction(x: usize, y: usize) -> Option<glam::DVec3> {
    unproject(
        (2 * x + 1) as f64 / MAP_WIDTH as f64 - 1.0,
        1.0 - (2 * y + 1) as f64 / MAP_HEIGHT as f64,
    )
}

/// A slice of the work, small enough to hand out. It carries everything it
/// needs, so it can be run on another thread or sent to a web worker.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    setup: Setup,
    /// Positions in [`pixel_order`].
    pixels: Range<u64>,
    rolls: Range<u64>,
}

impl Batch {
    /// Faces for all the pixels, then for all the rolls.
    pub fn run(&self) -> Vec<u8> {
        let die = Die::new(self.setup.spec);
        let pixels = pixel_order()[self.pixels.start as usize..self.pixels.end as usize]
            .iter()
            .map(|&cell| {
                let cell = cell as usize;
                let up = pixel_direction(cell % MAP_WIDTH, cell / MAP_WIDTH);
                Throw::drop(up.expect("ordered pixel"), self.setup.drop_height)
            });
        let rolls = self
            .rolls
            .clone()
            .map(|i| Throw::random(&self.setup.style, &mut Rng::new(i)));
        pixels
            .chain(rolls)
            .map(|throw| roll(&die, self.setup.material, &throw) as u8)
            .collect()
    }

    /// As plain numbers, for posting to a web worker.
    pub fn to_numbers(&self) -> Vec<f64> {
        let (d, m, s) = (&self.setup.spec, &self.setup.material, &self.setup.style);
        let mut v = vec![
            d.half_width,
            d.fillet,
            d.pip_radius,
            d.pip_depth,
            d.pip_spacing,
            d.density,
            d.load,
            m.restitution,
            m.restitution_speed,
            m.friction,
            m.patch_radius,
            self.setup.drop_height,
        ];
        for (lo, hi) in [s.clearance, s.speed, s.drop_speed, s.spin] {
            v.extend([lo, hi]);
        }
        for r in [&self.pixels, &self.rolls] {
            v.extend([r.start as f64, r.end as f64]);
        }
        v
    }

    /// Inverse of [`Batch::to_numbers`]; `None` if the length is wrong.
    pub fn from_numbers(v: &[f64]) -> Option<Self> {
        let v: &[f64; 24] = v.try_into().ok()?;
        let pair = |i: usize| (v[i], v[i + 1]);
        let range = |i: usize| v[i] as u64..v[i + 1] as u64;
        Some(Self {
            setup: Setup {
                spec: DieSpec {
                    half_width: v[0],
                    fillet: v[1],
                    pip_radius: v[2],
                    pip_depth: v[3],
                    pip_spacing: v[4],
                    density: v[5],
                    load: v[6],
                },
                material: Material {
                    restitution: v[7],
                    restitution_speed: v[8],
                    friction: v[9],
                    patch_radius: v[10],
                },
                drop_height: v[11],
                style: ThrowStyle {
                    clearance: pair(12),
                    speed: pair(14),
                    drop_speed: pair(16),
                    spin: pair(18),
                },
            },
            pixels: range(20),
            rolls: range(22),
        })
    }
}

/// The state of one experiment: what has been handed out and what came back.
struct Shared {
    setup: Setup,
    die: Die,
    stop: AtomicBool,
    pixels: u64,
    next_pixel: AtomicU64,
    map: Vec<AtomicU8>,
    map_done: AtomicU64,
    rolls: u64,
    next_roll: AtomicU64,
    tally: [AtomicU64; 6],
}

/// An experiment on one [`Setup`]. Dropping it stops its threads.
pub struct Lab {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Lab {
    /// Set up the basin map, if wanted, and `rolls` random throws, leaving it
    /// to the caller to [`claim`](Lab::claim) and run the work.
    pub fn open(setup: Setup, rolls: u64, with_map: bool) -> Self {
        let shared = Arc::new(Shared {
            setup,
            die: Die::new(setup.spec),
            stop: AtomicBool::new(false),
            pixels: if with_map {
                pixel_order().len() as u64
            } else {
                0
            },
            next_pixel: AtomicU64::new(0),
            map: (0..MAP_WIDTH * MAP_HEIGHT)
                .map(|_| AtomicU8::new(EMPTY))
                .collect(),
            map_done: AtomicU64::new(0),
            rolls,
            next_roll: AtomicU64::new(0),
            tally: Default::default(),
        });
        Self {
            shared,
            workers: Vec::new(),
        }
    }

    /// [`open`](Lab::open), with threads to do the work.
    pub fn start(setup: Setup, threads: usize, rolls: u64, with_map: bool) -> Self {
        let mut lab = Self::open(setup, rolls, with_map);
        lab.workers = (0..threads.max(1))
            .map(|_| {
                let shared = lab.shared.clone();
                std::thread::spawn(move || {
                    while !shared.stop.load(Relaxed)
                        && let Some(batch) = shared.claim(4)
                    {
                        shared.record(&batch, &batch.run());
                    }
                })
            })
            .collect();
        lab
    }

    /// Take the next `size` pixels and `size` rolls, or `None` if all the work
    /// has been handed out.
    pub fn claim(&self, size: u64) -> Option<Batch> {
        self.shared.claim(size)
    }

    /// Enter the results of a batch claimed from this lab.
    pub fn record(&self, batch: &Batch, faces: &[u8]) {
        self.shared.record(batch, faces);
    }

    pub fn setup(&self) -> &Setup {
        &self.shared.setup
    }

    pub fn die(&self) -> &Die {
        &self.shared.die
    }

    /// How often each face has come up so far.
    pub fn tally(&self) -> [u64; 6] {
        std::array::from_fn(|i| self.shared.tally[i].load(Relaxed))
    }

    /// Finished fraction of the basin map.
    pub fn map_progress(&self) -> f64 {
        self.shared.map_done.load(Relaxed) as f64 / self.shared.pixels.max(1) as f64
    }

    /// Outcome at a map pixel, from the finest grid that has reached it.
    pub fn map_face(&self, x: usize, y: usize) -> Option<usize> {
        let mut stride = 1;
        while stride <= COARSEST {
            let (cx, cy) = (x - x % stride, y - y % stride);
            let face = self.shared.map[cy * MAP_WIDTH + cx].load(Relaxed);
            if face != EMPTY {
                return Some(face as usize);
            }
            stride *= 2;
        }
        None
    }

    /// Wait for all the threads to finish.
    pub fn join(&mut self) {
        for w in self.workers.drain(..) {
            w.join().expect("worker panicked");
        }
    }
}

impl Drop for Lab {
    fn drop(&mut self) {
        self.shared.stop.store(true, Relaxed);
    }
}

impl Shared {
    fn claim(&self, size: u64) -> Option<Batch> {
        let take = |next: &AtomicU64, limit: u64| {
            let start = next.fetch_add(size, Relaxed).min(limit);
            start..(start + size).min(limit)
        };
        let batch = Batch {
            setup: self.setup,
            pixels: take(&self.next_pixel, self.pixels),
            rolls: take(&self.next_roll, self.rolls),
        };
        (!batch.pixels.is_empty() || !batch.rolls.is_empty()).then_some(batch)
    }

    fn record(&self, batch: &Batch, faces: &[u8]) {
        let n = (batch.pixels.end - batch.pixels.start) as usize;
        let cells = &pixel_order()[batch.pixels.start as usize..batch.pixels.end as usize];
        let (pixels, rolls) = faces.split_at(n);
        for (&cell, &face) in cells.iter().zip(pixels) {
            self.map[cell as usize].store(face, Relaxed);
        }
        self.map_done.fetch_add(n as u64, Relaxed);
        for &face in rolls {
            self.tally[face as usize].fetch_add(1, Relaxed);
        }
    }
}

/// Every pixel inside the map, coarse grids first.
fn pixel_order() -> &'static [u32] {
    static ORDER: LazyLock<Vec<u32>> = LazyLock::new(compute_pixel_order);
    &ORDER
}

fn compute_pixel_order() -> Vec<u32> {
    let mut order = Vec::with_capacity(MAP_WIDTH * MAP_HEIGHT);
    let mut stride = COARSEST;
    while stride > 0 {
        for y in (0..MAP_HEIGHT).step_by(stride) {
            for x in (0..MAP_WIDTH).step_by(stride) {
                let coarser = 2 * stride;
                let done = stride < COARSEST && x % coarser == 0 && y % coarser == 0;
                if !done && pixel_direction(x, y).is_some() {
                    order.push((y * MAP_WIDTH + x) as u32);
                }
            }
        }
        stride /= 2;
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_order_visits_every_pixel_once() {
        let mut order = pixel_order().to_vec();
        let inside = (0..MAP_HEIGHT)
            .flat_map(|y| (0..MAP_WIDTH).map(move |x| (x, y)))
            .filter(|&(x, y)| pixel_direction(x, y).is_some())
            .count();
        assert_eq!(order.len(), inside);
        order.sort();
        order.dedup();
        assert_eq!(order.len(), inside);
    }

    /// Browsers pass batches as messages instead of using threads. Neither
    /// that nor the batch size may change a single result.
    #[test]
    fn batches_by_message_match_threads() {
        let mut setup = Setup::default();
        setup.spec.load = 7.0;
        let mut threaded = Lab::start(setup, 4, 500, false);
        threaded.join();
        let posted = Lab::open(setup, 500, false);
        while let Some(batch) = posted.claim(32) {
            let received = Batch::from_numbers(&batch.to_numbers()).unwrap();
            assert_eq!(received, batch);
            posted.record(&batch, &received.run());
        }
        assert_eq!(posted.tally(), threaded.tally());
        assert_eq!(posted.tally().iter().sum::<u64>(), 500);
    }
}
