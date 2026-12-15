//! Background experiments: the basin map and the running tally of rolls.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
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

struct Shared {
    setup: Setup,
    die: Die,
    stop: AtomicBool,
    /// Pixels in the order they are to be computed.
    order: Vec<u32>,
    next_pixel: AtomicU64,
    map: Vec<AtomicU8>,
    map_done: AtomicU64,
    next_roll: AtomicU64,
    max_rolls: u64,
    tally: [AtomicU64; 6],
}

/// Worker threads running one [`Setup`]. Dropping it stops them.
pub struct Lab {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Lab {
    /// Start computing the basin map and, alongside it, up to `max_rolls`
    /// random throws.
    pub fn start(setup: Setup, threads: usize, max_rolls: u64, with_map: bool) -> Self {
        let shared = Arc::new(Shared {
            setup,
            die: Die::new(setup.spec),
            stop: AtomicBool::new(false),
            order: if with_map { pixel_order() } else { Vec::new() },
            next_pixel: AtomicU64::new(0),
            map: (0..MAP_WIDTH * MAP_HEIGHT)
                .map(|_| AtomicU8::new(EMPTY))
                .collect(),
            map_done: AtomicU64::new(0),
            next_roll: AtomicU64::new(0),
            max_rolls,
            tally: Default::default(),
        });
        let workers = (0..threads.max(1))
            .map(|_| {
                let shared = shared.clone();
                std::thread::spawn(move || shared.work())
            })
            .collect();
        Self { shared, workers }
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
        self.shared.map_done.load(Relaxed) as f64 / self.shared.order.len().max(1) as f64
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

    /// Share of the map's area held by each face.
    pub fn map_tally(&self) -> [u64; 6] {
        let mut counts = [0; 6];
        for cell in &self.shared.map {
            if let Some(c) = counts.get_mut(cell.load(Relaxed) as usize) {
                *c += 1;
            }
        }
        counts
    }

    /// Wait for all the work to finish.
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
    fn work(&self) {
        let mut busy = true;
        while busy && !self.stop.load(Relaxed) {
            // Alternate, so both displays come alive together.
            busy = self.next_pixel() | self.next_roll();
        }
    }

    fn next_pixel(&self) -> bool {
        let i = self.next_pixel.fetch_add(1, Relaxed) as usize;
        let Some(&cell) = self.order.get(i) else {
            return false;
        };
        let cell = cell as usize;
        let up = pixel_direction(cell % MAP_WIDTH, cell / MAP_WIDTH).expect("ordered pixel");
        let throw = Throw::drop(up, self.setup.drop_height);
        let face = roll(&self.die, self.setup.material, &throw);
        self.map[cell].store(face as u8, Relaxed);
        self.map_done.fetch_add(1, Relaxed);
        true
    }

    fn next_roll(&self) -> bool {
        let i = self.next_roll.fetch_add(1, Relaxed);
        if i >= self.max_rolls {
            return false;
        }
        let throw = Throw::random(&self.setup.style, &mut Rng::new(i));
        let face = roll(&self.die, self.setup.material, &throw);
        self.tally[face].fetch_add(1, Relaxed);
        true
    }
}

fn pixel_order() -> Vec<u32> {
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
        let mut order = pixel_order();
        let inside = (0..MAP_HEIGHT)
            .flat_map(|y| (0..MAP_WIDTH).map(move |x| (x, y)))
            .filter(|&(x, y)| pixel_direction(x, y).is_some())
            .count();
        assert_eq!(order.len(), inside);
        order.sort();
        order.dedup();
        assert_eq!(order.len(), inside);
    }
}
