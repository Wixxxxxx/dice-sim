//! The window, and a headless version of it for pictures.

mod live;
mod panel;
mod scene;
#[cfg(not(target_arch = "wasm32"))]
mod snapshot;
#[cfg(target_arch = "wasm32")]
pub mod web;

use std::sync::Arc;

use dice_sim::lab::{Lab, Setup};
use web_time::{Duration, Instant, SystemTime};
use winit::application::ApplicationHandler;
use winit::event::{DeviceId, Touch, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::window::{Window, WindowId};

use live::Live;
use panel::Panel;
use scene::{Camera, Scene};

#[cfg(not(target_arch = "wasm32"))]
pub use panel::thousands;
#[cfg(not(target_arch = "wasm32"))]
pub use snapshot::snapshot;

/// Enough to resolve the bias of a real die; after this the workers stop.
const MAX_ROLLS: u64 = 20_000_000;
/// Pause to admire a result before throwing again.
const REPEAT_AFTER: Duration = Duration::from_millis(1600);

/// Everything on screen, independent of where it is drawn.
struct View {
    egui: egui::Context,
    painter: egui_wgpu::Renderer,
    scene: Scene,
    camera: Camera,
    panel: Panel,
    live: Live,
    lab: Arc<Lab>,
    settled_at: Option<Instant>,
}

impl View {
    fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        setup: Setup,
        lab: Arc<Lab>,
        seed: u64,
    ) -> Self {
        let egui = egui::Context::default();
        Self {
            panel: Panel::new(&egui, setup),
            painter: egui_wgpu::Renderer::new(device, format, Default::default()),
            scene: Scene::new(device, format),
            camera: Camera::default(),
            live: Live::new(&setup, seed),
            egui,
            lab,
            settled_at: None,
        }
    }

    fn throw(&mut self) {
        self.live.throw(&self.panel.setup);
        self.settled_at = None;
    }

    /// Move the visible die on by `dt` seconds of wall-clock time.
    fn advance(&mut self, dt: f64) {
        self.live.advance(dt * self.panel.speed);
        self.camera.follow(self.live.pose().0, dt);
        if self.live.result.is_some() {
            let since = *self.settled_at.get_or_insert_with(Instant::now);
            if self.panel.auto_throw && since.elapsed() > REPEAT_AFTER {
                self.throw();
            }
        }
    }

    /// Lay out and draw one frame on to `target`.
    fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        size: [u32; 2],
        input: egui::RawInput,
    ) -> egui::PlatformOutput {
        let egui = self.egui.clone();
        let mut rect = egui::Rect::NOTHING;
        let mut actions = panel::Actions::default();
        let output = egui.run_ui(input, |ui| {
            let layout = panel::Layout::fit(ui.max_rect().size());
            let side = if layout.below {
                egui::Panel::bottom("analysis below")
            } else {
                egui::Panel::right("analysis")
            };
            side.exact_size(layout.size)
                .resizable(false)
                .show(ui, |ui| {
                    actions = self.panel.show(ui, &self.lab, &self.live, layout.small)
                });
            rect = ui.available_rect_before_wrap();
            let id = ui.scope_id().with("view");
            let view = ui.interact(rect, id, egui::Sense::drag());
            let pinch = ui.input(|i| i.multi_touch());
            if let Some(pinch) = pinch.filter(|p| rect.contains(p.center_pos)) {
                self.camera.magnify(pinch.zoom_delta);
                let drag = pinch.translation_delta;
                self.camera.orbit(drag.x, drag.y);
            } else if view.dragged() && pinch.is_none() {
                let drag = view.drag_delta();
                self.camera.orbit(drag.x, drag.y);
            } else if view.hovered() {
                self.camera.zoom(ui.input(|i| i.smooth_scroll_delta.y));
            }
            actions.throw |= ui.input(|i| i.key_pressed(egui::Key::Space));
        });
        if actions.restart {
            self.lab = start_lab(self.panel.setup);
            self.panel.invalidate();
        }
        if actions.restart || actions.throw {
            self.throw();
        }

        let mut encoder = device.create_command_encoder(&Default::default());
        let ppp = output.pixels_per_point;
        let x = |v: f32| (v * ppp).clamp(0.0, size[0] as f32).round();
        let y = |v: f32| (v * ppp).clamp(0.0, size[1] as f32).round();
        let (left, top) = (x(rect.left()), y(rect.top()));
        let (width, height) = (x(rect.right()) - left, y(rect.bottom()) - top);
        let visible = width >= 1.0 && height >= 1.0;
        if visible {
            let pixels = (width as u32, height as u32);
            self.scene.update(
                device,
                queue,
                &mut encoder,
                pixels,
                &self.camera,
                &self.live,
            );
        }

        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                self.painter.update_texture(device, queue, *id, delta);
            }
        }
        let jobs = egui.tessellate(output.shapes, ppp);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: size,
            pixels_per_point: ppp,
        };
        let mut commands = self
            .painter
            .update_buffers(device, queue, &mut encoder, &jobs, &screen);
        {
            let mut pass = scene::begin(&mut encoder, "window", &[target]).forget_lifetime();
            if visible {
                pass.set_viewport(left, top, width, height, 0.0, 1.0);
                self.scene.present(&mut pass);
                pass.set_viewport(0.0, 0.0, size[0] as f32, size[1] as f32, 0.0, 1.0);
            }
            self.painter.render(&mut pass, &jobs, &screen);
        }
        for id in &output.textures_delta.free {
            self.painter.free_texture(id);
        }
        commands.push(encoder.finish());
        queue.submit(commands);
        output.platform_output
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn start_lab(setup: Setup) -> Arc<Lab> {
    // Leave room for the window and the operating system.
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let threads = cores.saturating_sub(2);
    Arc::new(Lab::start(setup, threads, MAX_ROLLS, true))
}

#[cfg(target_arch = "wasm32")]
use web::start_lab;

struct Gpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    input: egui_winit::State,
    view: View,
    last_frame: Instant,
}

impl Gpu {
    async fn new(window: Arc<Window>, setup: Setup) -> anyhow::Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(window.clone())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await?;
        let (device, queue) = adapter.request_device(&Default::default()).await?;

        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| anyhow::anyhow!("adapter does not support this surface"))?;
        // egui blends in gamma space and wants a plain target.
        config.format = config.format.remove_srgb_suffix();
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&device, &config);

        let seed = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let view = View::new(&device, config.format, setup, start_lab(setup), seed);
        let input = egui_winit::State::new(
            view.egui.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            input,
            view,
            last_frame: Instant::now(),
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            (self.config.width, self.config.height) = (width, height);
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn frame(&mut self) {
        let dt = self.last_frame.elapsed().as_secs_f64();
        self.last_frame = Instant::now();
        if self.view.live.result.is_none() {
            self.view.scene.pace(dt as f32);
        }
        self.view.advance(dt);

        use wgpu::CurrentSurfaceTexture as Surface;
        let frame = match self.surface.get_current_texture() {
            Surface::Success(f) | Surface::Suboptimal(f) => f,
            // The swapchain went stale (resize, display change): rebuild it
            // and pick the picture up on the next frame.
            Surface::Outdated | Surface::Lost => {
                return self.surface.configure(&self.device, &self.config);
            }
            Surface::Timeout | Surface::Occluded | Surface::Validation => return,
        };
        let target = frame.texture.create_view(&Default::default());
        let input = self.input.take_egui_input(&self.window);
        let size = [self.config.width, self.config.height];
        let platform = self
            .view
            .draw(&self.device, &self.queue, &target, size, input);
        self.input.handle_platform_output(&self.window, platform);
        self.queue.present(frame);
    }
}

/// The GPU, once it is ready. Browsers only hand it over asynchronously.
type Ready = anyhow::Result<Gpu>;

struct App {
    setup: Setup,
    ready: EventLoopProxy<Ready>,
    started: bool,
    gpu: Option<Gpu>,
    error: Option<anyhow::Error>,
}

impl ApplicationHandler<Ready> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if std::mem::replace(&mut self.started, true) {
            return;
        }
        let attributes = Window::default_attributes().with_title("Dice Sim");
        #[cfg(not(target_arch = "wasm32"))]
        let attributes = attributes
            .with_inner_size(winit::dpi::LogicalSize::new(1360, 860))
            .with_min_inner_size(winit::dpi::LogicalSize::new(800, 500));
        // On the web the page's style sheet sizes the canvas.
        #[cfg(target_arch = "wasm32")]
        let attributes = web::in_page(attributes);

        let window = event_loop.create_window(attributes);
        let (setup, ready) = (self.setup, self.ready.clone());
        let start = async move {
            let gpu = match window {
                Ok(window) => Gpu::new(Arc::new(window), setup).await,
                Err(e) => Err(e.into()),
            };
            // This fails only if the event loop, and so the app, is gone.
            let _ = ready.send_event(gpu);
        };
        #[cfg(not(target_arch = "wasm32"))]
        pollster::block_on(start);
        #[cfg(target_arch = "wasm32")]
        wasm_bindgen_futures::spawn_local(start);
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, ready: Ready) {
        match ready {
            Ok(mut gpu) => {
                // The window may have been resized while we waited.
                let size = gpu.window.inner_size();
                gpu.resize(size.width, size.height);
                self.gpu = Some(gpu);
            }
            Err(e) => {
                #[cfg(target_arch = "wasm32")]
                web::show_error(&e);
                self.error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(gpu) = self.gpu.as_mut() else { return };
        let event = match event {
            // In browsers every finger comes as its own device, and egui only
            // sees a pinch when both fingers are on the same one.
            WindowEvent::Touch(touch) => WindowEvent::Touch(Touch {
                device_id: DeviceId::dummy(),
                ..touch
            }),
            event => event,
        };
        // Answer input at once, even when redraws have slowed to a trickle.
        if gpu.input.on_window_event(&gpu.window, &event).repaint {
            gpu.window.request_redraw();
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => gpu.resize(size.width, size.height),
            WindowEvent::RedrawRequested => gpu.frame(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        // Vsync paces the redraws. With nothing left to animate or refine,
        // a few frames a second keep the statistics ticking.
        let Some(gpu) = &self.gpu else { return };
        let busy = gpu.view.live.result.is_none()
            || gpu.view.scene.is_refining()
            || gpu.view.egui.has_requested_repaint();
        let next = gpu.last_frame + Duration::from_millis(100);
        if busy || Instant::now() >= next {
            gpu.window.request_redraw();
            event_loop.set_control_flow(ControlFlow::Poll);
        } else {
            event_loop.set_control_flow(ControlFlow::WaitUntil(next));
        }
    }
}

pub fn run(setup: Setup) -> anyhow::Result<()> {
    let event_loop = EventLoop::with_user_event().build()?;
    let app = App {
        setup,
        ready: event_loop.create_proxy(),
        started: false,
        gpu: None,
        error: None,
    };
    #[cfg(target_arch = "wasm32")]
    {
        use winit::platform::web::EventLoopExtWebSys;
        event_loop.spawn_app(app);
        Ok(())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut app = app;
        event_loop.run_app(&mut app)?;
        app.error.map_or(Ok(()), Err)
    }
}
