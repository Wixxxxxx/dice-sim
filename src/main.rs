mod renderer;

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{Quat, Vec3};
use renderer::Renderer;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};
use zilzal::RigidBody;

/// Fixed simulation timestep. The renderer presents on vsync, which may be
/// faster or slower than this, so the two are decoupled by an accumulator.
const DT: f32 = 1.0 / 60.0;
const FRAME: Duration = Duration::from_nanos((DT * 1e9) as u64);

/// If the app is starved (window drag, breakpoint), don't try to replay the
/// whole gap — that would be a burst of steps and a visible jump.
const MAX_STEPS_PER_FRAME: u32 = 5;

/// World-space force and torque applied as an opening burn, then released so
/// the body coasts. A one-step impulse would need implausibly large numbers
/// to produce visible motion at `DT`, so it's spread over `BURN_SECONDS`.
/// Nothing decelerates the body afterwards — no gravity, no contacts — so the
/// force is kept small: it coasts out of frame after roughly half a minute.
const BURN_SECONDS: f32 = 0.5;
const FORCE: Vec3 = Vec3::new(0.08, 0.12, 0.0);
const TORQUE: Vec3 = Vec3::new(1.2, 2.4, 0.6);

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    body: RigidBody,
    /// Simulated time, used only to decide when the burn ends.
    sim_time: f32,
    accumulator: f32,
    last_tick: Instant,
    next_frame: Instant,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            body: RigidBody::cube(Vec3::ZERO, Quat::IDENTITY, 1.0, 1.0),
            sim_time: 0.0,
            accumulator: 0.0,
            last_tick: Instant::now(),
            next_frame: Instant::now(),
        }
    }

    fn advance(&mut self) {
        let now = Instant::now();
        self.accumulator += (now - self.last_tick).as_secs_f32();
        self.last_tick = now;

        let mut steps = 0;
        while self.accumulator >= DT && steps < MAX_STEPS_PER_FRAME {
            if self.sim_time < BURN_SECONDS {
                self.body.apply_force(FORCE);
                self.body.apply_torque(TORQUE);
            }

            // No gravity yet — that's the next piece of work.
            self.body.integrate(Vec3::ZERO, DT);
            self.sim_time += DT;
            self.accumulator -= DT;
            steps += 1;
        }

        // Drop any backlog we refused to simulate, so it can't accumulate.
        if steps == MAX_STEPS_PER_FRAME {
            self.accumulator = 0.0;
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title("zilzal — torque-free cube")
            .with_inner_size(winit::dpi::LogicalSize::new(900, 700));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("failed to create window"),
        );

        let renderer = pollster::block_on(Renderer::new(window.clone(), &self.body.shape))
            .expect("failed to initialise wgpu");

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.last_tick = Instant::now();
        self.next_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),

            WindowEvent::Resized(size) => {
                if let Some(r) = self.renderer.as_mut() {
                    r.resize(size.width, size.height);
                }
            }

            WindowEvent::RedrawRequested => {
                self.advance();

                if let Some(r) = self.renderer.as_mut() {
                    match r.render(&self.body) {
                        Ok(()) => {}
                        // The swapchain went stale (resize, display change):
                        // rebuild it and pick the frame up on the next tick.
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                            r.reconfigure()
                        }
                        Err(wgpu::SurfaceError::OutOfMemory) => event_loop.exit(),
                        Err(e) => eprintln!("surface error: {e}"),
                    }
                }

                self.next_frame = Instant::now() + FRAME;
            }

            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if Instant::now() >= self.next_frame {
            if let Some(w) = self.window.as_ref() {
                w.request_redraw();
            }
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
    }
}

fn main() -> anyhow::Result<()> {
    let event_loop = EventLoop::new()?;
    event_loop.run_app(&mut App::new())?;
    Ok(())
}
