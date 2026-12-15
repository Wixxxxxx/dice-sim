//! Running in a browser.
//!
//! The page and its workers load the same WebAssembly module. In the page
//! `run` opens the sim; in a worker it does nothing, and `run_batch` waits to
//! be called by `web/worker.js`. Workers share no memory, which keeps the site
//! free of special HTTP headers: batches of rolls go out as messages and the
//! faces come back.

use std::cell::RefCell;
use std::sync::Arc;

use dice_sim::lab::{Batch, Lab, Setup};
use wasm_bindgen::prelude::*;
use winit::platform::web::WindowAttributesExtWebSys;
use winit::window::WindowAttributes;

use super::MAX_ROLLS;

/// Pixels and rolls per message: a fraction of a second's work.
const BATCH: u64 = 32;
const MAX_WORKERS: usize = 16;
/// Phones run out of memory, and get hot, long before they run out of cores.
const MAX_WORKERS_PHONE: usize = 2;
const MAX_ROLLS_PHONE: u64 = 2_000_000;

/// Whether the main way to point is a finger.
fn is_phone() -> bool {
    web_sys::window()
        .and_then(|w| w.match_media("(pointer: coarse)").ok().flatten())
        .is_some_and(|m| m.matches())
}

pub fn run() {
    console_error_panic_hook::set_once();
    // Workers have no window.
    if web_sys::window().is_some()
        && let Err(e) = super::run(Setup::default())
    {
        show_error(&e);
    }
}

/// Called in a worker with the numbers of one [`Batch`].
#[wasm_bindgen]
pub fn run_batch(numbers: &[f64]) -> Vec<u8> {
    Batch::from_numbers(numbers)
        .expect("page and worker are the same build")
        .run()
}

/// Draw on the page's canvas.
pub fn in_page(attributes: WindowAttributes) -> WindowAttributes {
    let canvas = element("view").and_then(|e| e.dyn_into().ok());
    attributes.with_canvas(canvas)
}

/// Replace the loading message with what went wrong.
pub fn show_error(error: &anyhow::Error) {
    if let Some(e) = element("message") {
        e.set_text_content(Some(&format!("The sim could not start: {error}")));
        let _ = e.remove_attribute("hidden");
    }
}

fn element(id: &str) -> Option<web_sys::Element> {
    web_sys::window()?.document()?.get_element_by_id(id)
}

struct Member {
    worker: web_sys::Worker,
    /// Set once the worker has loaded.
    ready: bool,
    /// The batch it is working on, and the lab that wants the results.
    task: Option<(Arc<Lab>, Batch)>,
}

#[derive(Default)]
struct Pool {
    members: Vec<Member>,
    lab: Option<Arc<Lab>>,
}

impl Pool {
    /// Give a worker its next batch if it is free.
    fn assign(&mut self, i: usize) {
        let member = &mut self.members[i];
        if !member.ready || member.task.is_some() {
            return;
        }
        let Some(lab) = &self.lab else { return };
        let Some(batch) = lab.claim(BATCH) else {
            return;
        };
        let numbers = js_sys::Float64Array::from(&batch.to_numbers()[..]);
        if member.worker.post_message(&numbers).is_ok() {
            member.task = Some((lab.clone(), batch));
        }
    }
}

thread_local! {
    static POOL: RefCell<Pool> = RefCell::default();
}

/// Start a new experiment on the workers, starting them too the first time.
pub fn start_lab(setup: Setup) -> Arc<Lab> {
    let rolls = if is_phone() {
        MAX_ROLLS_PHONE
    } else {
        MAX_ROLLS
    };
    let lab = Arc::new(Lab::open(setup, rolls, true));
    POOL.with_borrow_mut(|pool| {
        // Batches in flight for the old lab finish and are forgotten with it.
        pool.lab = Some(lab.clone());
        if pool.members.is_empty() {
            hire(pool);
        }
        for i in 0..pool.members.len() {
            pool.assign(i);
        }
    });
    lab
}

fn hire(pool: &mut Pool) {
    let cores = web_sys::window().map_or(4.0, |w| w.navigator().hardware_concurrency());
    let most = if is_phone() {
        MAX_WORKERS_PHONE
    } else {
        MAX_WORKERS
    };
    let count = (cores as usize).saturating_sub(2).clamp(1, most);
    for _ in 0..count {
        let options = web_sys::WorkerOptions::new();
        options.set_type(web_sys::WorkerType::Module);
        let Ok(worker) = web_sys::Worker::new_with_options("worker.js", &options) else {
            web_sys::console::error_1(&"could not start a worker".into());
            continue;
        };
        let index = pool.members.len();
        let on_message = Closure::<dyn FnMut(_)>::new(move |event: web_sys::MessageEvent| {
            POOL.with_borrow_mut(|pool| {
                let member = &mut pool.members[index];
                member.ready = true;
                // The first message has no task: it only says the worker is up.
                if let Some((lab, batch)) = member.task.take() {
                    let faces = js_sys::Uint8Array::new(&event.data()).to_vec();
                    lab.record(&batch, &faces);
                }
                pool.assign(index);
            });
        });
        worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        // The workers live as long as the page.
        on_message.forget();
        pool.members.push(Member {
            worker,
            ready: false,
            task: None,
        });
    }
}
