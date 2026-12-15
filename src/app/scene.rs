//! The 3D view: traces the table into a running average and presents it.

use std::num::NonZeroU32;

use glam::{DQuat, DVec3, Vec3, Vec4};
use wgpu::util::DeviceExt;

use super::live::{Live, RAIL_HEIGHT, RAIL_WIDTH, TABLE_HALF_LENGTH, TABLE_HALF_WIDTH};

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const FOV: f32 = 0.50;
/// Render at most this many pixels and scale up beyond it.
const PIXEL_BUDGET: f32 = 1.8e6;
/// Slow GPUs get fewer pixels, down to this.
const LEAST_PIXELS: f32 = 0.2e6;
/// Seconds per frame that count as slow. Phones saving power draw 30 a second
/// whatever the load, which is fine.
const SLOW_FRAME: f32 = 0.038;
/// Frames to average over before deciding.
const PACE_FRAMES: u32 = 24;
const SAMPLES_MOVING: u32 = 3;
const SAMPLES_STILL: u32 = 2;
/// Frames to keep refining a still image before leaving the GPU alone.
const REFINE_FRAMES: u32 = 256;
/// The shader works in centimetres.
const CM: f64 = 100.0;

/// Orbit camera that follows the die.
#[derive(Clone, Copy, PartialEq)]
pub struct Camera {
    pub target: DVec3,
    pub yaw: f32,
    pub pitch: f32,
    /// Centimetres.
    pub distance: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            target: DVec3::new(0.0, 0.0, 0.015),
            yaw: -1.95,
            pitch: 0.235,
            distance: 15.0,
        }
    }
}

impl Camera {
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch + dy * 0.006).clamp(0.06, 1.5);
    }

    pub fn zoom(&mut self, scroll: f32) {
        self.magnify((scroll * 0.002).exp());
    }

    pub fn magnify(&mut self, factor: f32) {
        self.distance = (self.distance / factor).clamp(5.0, 60.0);
    }

    /// Ease towards the die. Snaps when close, so a still picture is exactly
    /// still and can be refined.
    pub fn follow(&mut self, die: DVec3, dt: f64) {
        let goal = DVec3::new(die.x, die.y, 0.6 * die.z + 0.006);
        self.target = if self.target.distance(goal) < 2e-5 {
            goal
        } else {
            self.target.lerp(goal, 1.0 - (-dt * 7.0).exp())
        };
    }
}

#[repr(C)]
#[derive(Copy, Clone, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraRays {
    eye: Vec4,
    right: Vec4,
    up: Vec4,
    forward: Vec4,
}

#[repr(C)]
#[derive(Copy, Clone, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    camera: CameraRays,
    prev_camera: CameraRays,
    die_pos: Vec4,
    die_rot: Vec4,
    prev_die_pos: Vec4,
    prev_die_rot: Vec4,
    pip: Vec4,
    table: Vec4,
}

fn rays(camera: &Camera, aspect: f32) -> CameraRays {
    let (sy, cy) = camera.yaw.sin_cos();
    let (sp, cp) = camera.pitch.sin_cos();
    let back = Vec3::new(cy * cp, sy * cp, sp);
    let target = (camera.target * CM).as_vec3();
    let right = Vec3::Z.cross(back).normalize();
    let up = back.cross(right);
    let tan = (0.5 * FOV).tan();
    CameraRays {
        eye: (target + back * camera.distance).extend(0.0),
        right: (right * tan * aspect).extend(0.0),
        up: (up * tan).extend(0.0),
        forward: (-back).extend(0.0),
    }
}

fn quat(q: DQuat) -> Vec4 {
    Vec4::from_array(q.as_quat().to_array())
}

/// Size-dependent resources.
struct Targets {
    size: (u32, u32),
    colour: wgpu::TextureView,
    previous: wgpu::TextureView,
    history: [wgpu::TextureView; 2],
    /// `groups[i]` reads `history[i]`.
    groups: [wgpu::BindGroup; 2],
}

pub struct Scene {
    uniforms: wgpu::Buffer,
    uniform_group: wgpu::BindGroup,
    texture_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    trace: wgpu::RenderPipeline,
    resolve: wgpu::RenderPipeline,
    present: wgpu::RenderPipeline,
    targets: Option<Targets>,
    /// Which history texture holds the latest image.
    latest: usize,
    frame: u32,
    still_frames: u32,
    last: Option<Uniforms>,
    pace: Pace,
    /// Pixels in the latest frame.
    traced: f32,
}

/// Finds how many pixels this GPU can trace at a smooth frame rate.
struct Pace {
    budget: f32,
    frames: u32,
    seconds: f32,
    /// Mean frame time at the last cut, or 0 before the first.
    before: f32,
    settled: bool,
}

impl Pace {
    fn new() -> Self {
        Self {
            budget: PIXEL_BUDGET,
            frames: 0,
            seconds: 0.0,
            before: 0.0,
            settled: false,
        }
    }

    /// A frame that traced `pixels` took this long.
    fn report(&mut self, seconds: f32, pixels: f32) {
        // A pause this long is a hidden tab or a stall, not the drawing.
        if self.settled || seconds > 0.4 {
            return;
        }
        self.frames += 1;
        self.seconds += seconds;
        if self.frames < PACE_FRAMES {
            return;
        }
        let mean = self.seconds / self.frames as f32;
        (self.frames, self.seconds) = (0, 0.0);
        if mean < SLOW_FRAME {
            return;
        }
        // If the last cut did not help, something else is slow.
        if self.before > 0.0 && mean > 0.92 * self.before {
            self.settled = true;
            return;
        }
        self.before = mean;
        self.budget = (self.budget.min(pixels) * 0.55).max(LEAST_PIXELS);
    }
}

impl Scene {
    pub fn new(device: &wgpu::Device, output: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("../scene.wgsl"));
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene"),
            contents: &[0; size_of::<Uniforms>()],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let uniform_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene"),
            layout: &uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });

        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("history"),
            entries: &[
                texture(0),
                texture(1),
                texture(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&uniform_layout), Some(&texture_layout)],
            immediate_size: 0,
        });
        let trace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("trace"),
            bind_group_layouts: &[Some(&uniform_layout)],
            immediate_size: 0,
        });

        let pipeline = |entry, layout, formats: &[wgpu::TextureFormat]| {
            let targets: Vec<_> = formats.iter().map(|&f| Some(f.into())).collect();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None::<NonZeroU32>,
                cache: None,
            })
        };
        Self {
            trace: pipeline("trace", &trace_layout, &[HDR, HDR]),
            resolve: pipeline("resolve", &layout, &[HDR]),
            present: pipeline("present", &layout, &[output]),
            uniforms,
            uniform_group,
            texture_layout,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            targets: None,
            latest: 0,
            frame: 0,
            still_frames: 0,
            last: None,
            traced: PIXEL_BUDGET,
            pace: Pace::new(),
        }
    }

    /// Report how long a frame with a moving die took.
    pub fn pace(&mut self, seconds: f32) {
        self.pace.report(seconds, self.traced);
    }

    /// Whether more frames would still improve the picture.
    pub fn is_refining(&self) -> bool {
        self.still_frames < REFINE_FRAMES
    }

    /// Trace one more frame for a view of `width` x `height` physical pixels.
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        (width, height): (u32, u32),
        camera: &Camera,
        live: &Live,
    ) {
        let scale = (self.pace.budget / (width * height) as f32).sqrt().min(1.0);
        let size = (
            ((width as f32 * scale) as u32).max(1),
            ((height as f32 * scale) as u32).max(1),
        );
        self.traced = (size.0 * size.1) as f32;
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            self.targets = Some(self.create_targets(device, size));
            self.last = None;
        }

        let spec = &live.die.spec;
        let cm = |x: f64| (x * CM) as f32;
        let place = |p: DVec3, w: f64| (p * CM).as_vec3().extend(cm(w));
        let (pos, rot) = live.pose();
        let (prev_pos, prev_rot) = live.previous_pose();
        let camera_rays = rays(camera, width as f32 / height as f32);
        let sphere = if spec.pip_depth > 0.0 {
            (spec.pip_radius.powi(2) + spec.pip_depth.powi(2)) / (2.0 * spec.pip_depth)
        } else {
            0.0
        };
        let now = Uniforms {
            camera: camera_rays,
            prev_camera: camera_rays,
            die_pos: place(pos, spec.half_width),
            die_rot: quat(rot),
            prev_die_pos: place(prev_pos, spec.fillet),
            prev_die_rot: quat(prev_rot),
            pip: Vec4::new(
                cm(spec.pip_radius),
                cm(spec.pip_depth),
                cm(spec.pip_spacing),
                cm(sphere),
            ),
            table: Vec4::new(
                cm(TABLE_HALF_LENGTH),
                cm(TABLE_HALF_WIDTH),
                cm(RAIL_HEIGHT),
                cm(RAIL_WIDTH),
            ),
        };
        let still = self.last == Some(now);
        self.still_frames = if still { self.still_frames + 1 } else { 0 };
        if !self.is_refining() {
            return;
        }

        let samples = if still { SAMPLES_STILL } else { SAMPLES_MOVING };
        let mut u = now;
        u.prev_camera = self.last.map_or(camera_rays, |l| l.camera);
        u.camera.eye.w = 0.22; // lens radius
        u.camera.right.w = camera.distance; // focus
        u.camera.up.w = FOV / size.1 as f32;
        u.camera.forward.w = self.frame as f32;
        u.prev_camera.eye.w = samples as f32;
        u.prev_camera.right.w = still as u32 as f32;
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&u));
        self.last = Some(now);
        // Stay well inside f32's exact integers.
        self.frame = (self.frame + 1) % (1 << 16);

        let targets = self.targets.as_ref().expect("created above");
        {
            let mut pass = begin(encoder, "trace", &[&targets.colour, &targets.previous]);
            pass.set_pipeline(&self.trace);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.draw(0..3, 0..1);
        }
        let next = 1 - self.latest;
        {
            let mut pass = begin(encoder, "resolve", &[&targets.history[next]]);
            pass.set_pipeline(&self.resolve);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.set_bind_group(1, &targets.groups[self.latest], &[]);
            pass.draw(0..3, 0..1);
        }
        self.latest = next;
    }

    /// Draw the latest image into the pass's current viewport.
    pub fn present(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(targets) = &self.targets else { return };
        pass.set_pipeline(&self.present);
        pass.set_bind_group(0, &self.uniform_group, &[]);
        pass.set_bind_group(1, &targets.groups[self.latest], &[]);
        pass.draw(0..3, 0..1);
    }

    fn create_targets(&self, device: &wgpu::Device, size: (u32, u32)) -> Targets {
        let texture = |label| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let colour = texture("colour");
        let previous = texture("previous uv");
        let history = [texture("history a"), texture("history b")];
        let groups = [0, 1].map(|i: usize| {
            let view = wgpu::BindingResource::TextureView;
            let entries = [
                view(&colour),
                view(&previous),
                view(&history[i]),
                wgpu::BindingResource::Sampler(&self.sampler),
            ];
            let entries: Vec<_> = (0..)
                .zip(entries)
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("history"),
                layout: &self.texture_layout,
                entries: &entries,
            })
        });
        Targets {
            size,
            colour,
            previous,
            history,
            groups,
        }
    }
}

pub fn begin<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    views: &[&wgpu::TextureView],
) -> wgpu::RenderPass<'e> {
    let attachments: Vec<_> = views
        .iter()
        .map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })
        })
        .collect();
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &attachments,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run 2000 frames on a GPU whose frame time depends on the pixel count.
    fn budget_for(seconds: impl Fn(f32) -> f32) -> f32 {
        let mut pace = Pace::new();
        for _ in 0..2000 {
            pace.report(seconds(pace.budget), pace.budget);
        }
        pace.budget
    }

    #[test]
    fn slow_gpus_trace_fewer_pixels_until_smooth() {
        let seconds = |pixels: f32| (pixels * 6e-8).max(1.0 / 60.0);
        let budget = budget_for(seconds);
        assert!(budget < PIXEL_BUDGET && seconds(budget) < SLOW_FRAME);
    }

    #[test]
    fn sharpness_is_kept_where_cutting_it_is_no_use() {
        assert_eq!(budget_for(|_| 1.0 / 60.0), PIXEL_BUDGET);
        // Phones saving power.
        assert_eq!(budget_for(|_| 1.0 / 30.0), PIXEL_BUDGET);
        // Held up by something other than pixels: one try, then leave it.
        assert!(budget_for(|_| 0.1) >= 0.5 * PIXEL_BUDGET);
    }
}
