//! Draw the window's contents to a PNG, without a window.

use std::path::Path;
use std::sync::Arc;

use dice_sim::lab::{Lab, Setup};

use super::View;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SCALE: f32 = 2.0;
const POINTS: [f32; 2] = [1360.0, 860.0];
const FRAME: f64 = 1.0 / 60.0;

/// Run `rolls` experiments and one visible throw, then save the picture.
///
/// With `at` the throw is caught that many seconds after release, motion blur
/// and all; otherwise it is left to settle and refined to a clean image.
pub fn snapshot(
    setup: Setup,
    rolls: u64,
    at: Option<f64>,
    seed: u64,
    path: &Path,
) -> anyhow::Result<()> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut lab = Lab::start(setup, threads, rolls, true);
    lab.join();

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
    let size = POINTS.map(|v| (v * SCALE) as u32);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("snapshot"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = texture.create_view(&Default::default());

    let mut view = View::new(&device, FORMAT, setup, Arc::new(lab), seed);
    view.panel.auto_throw = false;
    let mut frames = 0;
    loop {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, POINTS.into())),
            ..Default::default()
        };
        if let Some(v) = input.viewports.get_mut(&egui::ViewportId::ROOT) {
            v.native_pixels_per_point = Some(SCALE);
        }
        view.advance(FRAME);
        view.draw(&device, &queue, &target, size, input);
        device.poll(wgpu::PollType::wait_indefinitely())?;
        frames += 1;
        let done = match at {
            Some(t) => frames as f64 * FRAME >= t,
            None => view.live.result.is_some() && !view.scene.is_refining(),
        };
        if done {
            break;
        }
    }

    write_png(&device, &queue, &texture, size, path)
}

fn write_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    size: [u32; 2],
    path: &Path,
) -> anyhow::Result<()> {
    let row = size[0] * 4;
    let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (stride * size[1]) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (send, receive) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = send.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    receive.recv()??;
    let mut pixels = Vec::with_capacity((row * size[1]) as usize);
    for line in slice.get_mapped_range()?.chunks(stride as usize) {
        pixels.extend_from_slice(&line[..row as usize]);
    }

    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut png = png::Encoder::new(file, size[0], size[1]);
    png.set_color(png::ColorType::Rgba);
    png.set_depth(png::BitDepth::Eight);
    png.write_header()?.write_image_data(&pixels)?;
    Ok(())
}
