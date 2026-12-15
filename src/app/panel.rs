//! The analysis panel: basin maps, bias chart and controls.

use std::time::{Duration, Instant};

use dice_sim::die::FACE_NORMALS;
use dice_sim::lab::{Lab, MAP_HEIGHT, MAP_WIDTH, Setup, pixel_direction};
use dice_sim::projection::{project, unproject};
use dice_sim::roll::ThrowStyle;
use dice_sim::stats::{chi_squared, frequencies, p_value, p_value_one_fitted};
use dice_sim::theory::{
    bias_slope, bias_slope_error, quasi_static, quasi_static_face, symmetric_law,
};
use dice_sim::{Die, DieSpec};
use egui::{
    Align2, Button, Color32, ColorImage, FontId, Pos2, Rect, RichText, Sense, Shape, Slider,
    Stroke, TextureHandle, TextureOptions, Ui, Vec2, pos2, vec2,
};

use super::live::Live;

pub const WIDTH: f32 = 430.0;

const SURFACE: Color32 = Color32::from_rgb(0x19, 0x19, 0x19);
const INK: Color32 = Color32::from_rgb(0xef, 0xef, 0xef);
const MUTED: Color32 = Color32::from_rgb(0x9c, 0x9c, 0x9c);
const GRID: Color32 = Color32::from_rgb(0x38, 0x38, 0x38);
const SIMULATED: Color32 = Color32::from_rgb(0x33, 0x8c, 0xed);
const ANALYTIC: Color32 = Color32::from_rgb(0xe7, 0x66, 0x24);

/// Opposite faces never share a border on the map, so each pair shares a hue:
/// dark for the face with fewer pips, light for the one with more.
const FACE_COLOURS: [Color32; 6] = [
    Color32::from_rgb(0x20, 0x64, 0xc6),
    Color32::from_rgb(0xb3, 0x47, 0x0f),
    Color32::from_rgb(0x0b, 0x7d, 0x78),
    Color32::from_rgb(0x4f, 0xe0, 0xc8),
    Color32::from_rgb(0xf3, 0x9a, 0x5f),
    Color32::from_rgb(0x8a, 0xae, 0xff),
];

const MAP_REFRESH: Duration = Duration::from_millis(250);

/// What the user asked for this frame.
#[derive(Default)]
pub struct Actions {
    pub throw: bool,
    /// The setup changed; restart the experiments.
    pub restart: bool,
}

pub struct Panel {
    pub setup: Setup,
    /// Playback rate of the window's die.
    pub speed: f64,
    pub auto_throw: bool,
    simulated: Map,
    analytic: Map,
    refreshed: Option<Instant>,
    /// The finished map needs no more refreshing.
    map_final: bool,
}

/// A face index per pixel, with its texture.
struct Map {
    faces: Vec<Option<u8>>,
    texture: TextureHandle,
}

impl Map {
    fn new(ctx: &egui::Context, name: &str) -> Self {
        let blank = ColorImage::filled([MAP_WIDTH, MAP_HEIGHT], SURFACE);
        Self {
            faces: vec![None; MAP_WIDTH * MAP_HEIGHT],
            texture: ctx.load_texture(name, blank, TextureOptions::LINEAR),
        }
    }

    fn fill(&mut self, face: impl Fn(usize, usize) -> Option<usize>) {
        let mut pixels = Vec::with_capacity(self.faces.len());
        for y in 0..MAP_HEIGHT {
            for x in 0..MAP_WIDTH {
                let f = pixel_direction(x, y).and_then(|_| face(x, y));
                self.faces[y * MAP_WIDTH + x] = f.map(|f| f as u8);
                pixels.push(f.map_or(SURFACE, |f| FACE_COLOURS[f]));
            }
        }
        self.texture.set(
            ColorImage::new([MAP_WIDTH, MAP_HEIGHT], pixels),
            TextureOptions::LINEAR,
        );
    }
}

impl Panel {
    pub fn new(ctx: &egui::Context, setup: Setup) -> Self {
        ctx.set_theme(egui::Theme::Dark);
        ctx.all_styles_mut(|style| {
            style.visuals.panel_fill = SURFACE;
            style.visuals.override_text_color = Some(INK);
            style.spacing.item_spacing = vec2(8.0, 5.0);
            style.spacing.slider_width = 150.0;
        });
        Self {
            setup,
            speed: 0.4,
            auto_throw: true,
            simulated: Map::new(ctx, "simulated"),
            analytic: Map::new(ctx, "analytic"),
            refreshed: None,
            map_final: false,
        }
    }

    /// Forget cached pictures after the experiments restart.
    pub fn invalidate(&mut self) {
        self.refreshed = None;
        self.map_final = false;
    }

    fn refresh_maps(&mut self, lab: &Lab) {
        let die = lab.die();
        if self.refreshed.is_none() {
            self.analytic
                .fill(|x, y| pixel_direction(x, y).map(|up| quasi_static_face(die, up)));
        }
        let due = self.refreshed.is_none_or(|t| t.elapsed() > MAP_REFRESH);
        if due && !self.map_final {
            self.map_final = lab.map_progress() >= 1.0;
            self.simulated.fill(|x, y| lab.map_face(x, y));
            self.refreshed = Some(Instant::now());
        }
    }

    pub fn show(&mut self, ui: &mut Ui, lab: &Lab, live: &Live) -> Actions {
        let mut actions = Actions::default();
        self.refresh_maps(lab);

        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.add_space(8.0);
            self.roll_row(ui, live, &mut actions);
            ui.separator();
            self.maps(ui, lab, &mut actions);
            ui.separator();
            bias(ui, lab);
            ui.separator();
            self.controls(ui, lab.die(), &mut actions);
        });
        actions
    }

    fn roll_row(&mut self, ui: &mut Ui, live: &Live, actions: &mut Actions) {
        ui.horizontal(|ui| {
            let label = match live.result {
                Some(face) => format!("Rolled {}", face + 1),
                None => "Rolling…".into(),
            };
            ui.allocate_ui(vec2(112.0, 28.0), |ui| {
                ui.set_min_width(112.0);
                ui.label(RichText::new(label).size(20.0).strong());
            });
            actions.throw = ui
                .add(Button::new("Throw").min_size(vec2(64.0, 26.0)))
                .on_hover_text("Space")
                .clicked();
            ui.checkbox(&mut self.auto_throw, "Repeat");
            ui.spacing_mut().slider_width = 60.0;
            ui.add(
                Slider::new(&mut self.speed, 0.05..=1.0)
                    .logarithmic(true)
                    .custom_formatter(|v, _| format!("{v:.2}×")),
            )
            .on_hover_text("Playback speed");
        });
    }

    fn maps(&mut self, ui: &mut Ui, lab: &Lab, actions: &mut Actions) {
        heading(ui, "Basin map");
        note(
            ui,
            "Each point is the part of the die facing up when it is dropped from rest; \
             its colour is the face that wins. Equal areas are equal odds.",
        );

        let width = (ui.available_width() - 8.0) / 2.0;
        ui.horizontal(|ui| {
            self.map(ui, &self.analytic, "Analytic, gentle tip-over", width);
            self.map(ui, &self.simulated, "Simulated drop", width);
        });

        let pairs = self.analytic.faces.iter().zip(&self.simulated.faces);
        let (mut same, mut seen) = (0, 0);
        for (a, s) in pairs {
            if s.is_some() {
                seen += 1;
                same += (a == s) as u32;
            }
        }
        let progress = lab.map_progress();
        let status = if progress < 1.0 {
            format!(", {:.0}% computed", 100.0 * progress)
        } else {
            String::new()
        };
        ui.label(format!(
            "The maps agree on {:.1}% of releases{status}",
            100.0 * same as f64 / seen.max(1) as f64
        ));

        ui.horizontal(|ui| {
            let mut mm = self.setup.drop_height * 1e3;
            actions.restart |= knob(ui, &mut mm, 0.0..=100.0, 1.0, " mm", "Drop height", "");
            self.setup.drop_height = mm * 1e-3;
        });
    }

    fn map(&self, ui: &mut Ui, map: &Map, title: &str, width: f32) {
        ui.vertical(|ui| {
            ui.set_width(width);
            ui.label(RichText::new(title).size(12.0).color(MUTED));
            let (rect, response) = ui.allocate_exact_size(vec2(width, width / 2.0), Sense::hover());
            let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            let painter = ui.painter_at(rect);
            painter.image(map.texture.id(), rect, uv, Color32::WHITE);

            let at = |x: f64, y: f64| {
                rect.center() + vec2(x as f32 * rect.width(), -y as f32 * rect.height()) / 2.0
            };
            for (i, &n) in FACE_NORMALS.iter().enumerate() {
                let (x, y) = project(n);
                // Pull the polar labels in off the rim.
                let p = at(x, y * 0.86);
                painter.circle_filled(p, 8.0, Color32::from_black_alpha(170));
                let text = (i + 1).to_string();
                painter.text(
                    p,
                    Align2::CENTER_CENTER,
                    text,
                    FontId::proportional(12.0),
                    INK,
                );
            }

            if let Some(p) = response.hover_pos() {
                let q = (p - rect.center()) * 2.0 / rect.size();
                if unproject(q.x as f64, -q.y as f64).is_some() {
                    let uv = (p - rect.min) / rect.size();
                    let x = ((uv.x * MAP_WIDTH as f32) as usize).min(MAP_WIDTH - 1);
                    let y = ((uv.y * MAP_HEIGHT as f32) as usize).min(MAP_HEIGHT - 1);
                    let name = |m: &Map| match m.faces[y * MAP_WIDTH + x] {
                        Some(f) => (f + 1).to_string(),
                        None => "–".into(),
                    };
                    let (a, s) = (name(&self.analytic), name(&self.simulated));
                    response.on_hover_text(format!("Analytic: {a}\nSimulated: {s}"));
                }
            }
        });
    }

    fn controls(&mut self, ui: &mut Ui, die: &Die, actions: &mut Actions) {
        heading(ui, "Die and table");
        let setup = &mut self.setup;
        let before = setup.style;
        ui.horizontal(|ui| {
            ui.label("Release");
            ui.selectable_value(&mut setup.style, ThrowStyle::default(), "Hand throw");
            ui.selectable_value(&mut setup.style, ThrowStyle::GENTLE, "Gentle tip-over");
        });
        actions.restart |= setup.style != before;

        let mut depth = setup.spec.pip_depth * 1e3;
        let hint = "0 is an undrilled, fair die";
        actions.restart |= knob(ui, &mut depth, 0.0..=1.6, 0.1, " mm", "Pip depth", hint);
        setup.spec.pip_depth = depth * 1e-3;

        let hint = "Multiplies the centre-of-mass offset. 1× is the real die, whose bias \
                    takes about a million rolls to see.";
        let load = &mut setup.spec.load;
        actions.restart |= knob(ui, load, 1.0..=20.0, 1.0, "×", "Exaggerate imbalance", hint);
        let m = &mut setup.material;
        actions.restart |= knob(
            ui,
            &mut m.restitution,
            0.0..=0.8,
            0.05,
            "",
            "Restitution",
            "",
        );
        actions.restart |= knob(ui, &mut m.friction, 0.05..=1.0, 0.05, "", "Friction", "");

        let um = die.com * 1e6;
        note(
            ui,
            &format!(
                "{:.2} g. Centre of mass is off by {:.0}, {:.0} and {:.0} µm towards the 1, 2 and 3.",
                die.mass * 1e3,
                um.x,
                um.y,
                um.z
            ),
        );
        if ui.button("Reset").clicked() {
            *setup = Setup::default();
            actions.restart = true;
        }
    }
}

/// A slider that returns true once it settles on a new value, not on every
/// step of a drag.
fn knob(
    ui: &mut Ui,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    step: f64,
    unit: &str,
    name: &str,
    hint: &str,
) -> bool {
    let mut v = *value;
    let mut response = ui.add(
        Slider::new(&mut v, range)
            .step_by(step)
            .suffix(unit)
            .text(name),
    );
    if !hint.is_empty() {
        response = response.on_hover_text(hint);
    }
    // The slider rounds to its step even when untouched; that is no change.
    let changed = (v - *value).abs() > 1e-6;
    if changed {
        *value = v;
    }
    response.drag_stopped() || (changed && !response.dragged())
}

fn heading(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(15.0).strong());
}

fn note(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(12.0).color(MUTED));
}

/// What a p-value says about a hypothesis, in words and in numbers.
fn verdict(p: f64) -> String {
    let word = if p < 0.01 { "ruled out" } else { "consistent" };
    if p < 0.001 {
        format!("{word} (p < 0.001)")
    } else {
        format!("{word} (p = {p:.3})")
    }
}

/// `1234567` as `1,234,567`.
pub fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn bias(ui: &mut Ui, lab: &Lab) {
    let counts = lab.tally();
    let rolls: u64 = counts.iter().sum();
    let die = lab.die();
    let observed = frequencies(&counts);
    let theory = quasi_static(die);
    let fair = p_value(chi_squared(&counts, &[1.0 / 6.0; 6]));
    let gentle = lab.setup().style == ThrowStyle::GENTLE;

    heading(ui, "Are some faces favoured?");
    let how = if gentle {
        "gentle releases"
    } else {
        "hand throws"
    };
    note(
        ui,
        &format!(
            "Percentage points above or below 1/6, over {} simulated {how}.",
            thousands(rolls)
        ),
    );
    if rolls == 0 {
        return;
    }
    chart(ui, rolls, &counts, &theory);

    if rolls < 1000 {
        return;
    }
    let versus_theory = p_value(chi_squared(&counts, &theory));
    let mut lines = vec![format!("Fair die: {}", verdict(fair))];
    if die.spec
        == (DieSpec {
            pip_depth: 0.0,
            ..die.spec
        })
    {
        lines.push("Undrilled, so theory says exactly 1/6 each.".into());
    } else {
        let slope = bias_slope(die, &observed);
        let error = bias_slope_error(die, rolls);
        let law = p_value_one_fitted(chi_squared(&counts, &symmetric_law(die, slope)));
        lines.push(format!(
            "Gentle tip-over theory: {}",
            verdict(versus_theory)
        ));
        lines.push(format!("5 : 3 : 1 pattern, any strength: {}", verdict(law)));
        let predicted = bias_slope(die, &theory);
        lines.push(format!(
            "Bias per unit offset κ: {slope:.3} ± {error:.3} simulated, {predicted:.3} analytic"
        ));
    }
    for line in lines {
        ui.label(RichText::new(line).size(13.0));
    }
}

/// Deviation from 1/6 per face, in percentage points: simulation with its 95%
/// interval, and the quasi-static prediction.
fn chart(ui: &mut Ui, rolls: u64, counts: &[u64; 6], theory: &[f64; 6]) {
    let points = |p: f64| (100.0 * (p - 1.0 / 6.0)) as f32;
    let observed = frequencies(counts);
    let interval = |p: f64| (196.0 * (p * (1.0 - p) / rolls as f64).sqrt()) as f32;

    ui.horizontal(|ui| {
        legend(ui, "Simulated, 95% interval", |painter, c| {
            painter.vline(c.x, c.y - 6.0..=c.y + 6.0, Stroke::new(2.0, SIMULATED));
            painter.circle_filled(c, 4.0, SIMULATED);
        });
        legend(ui, "Analytic, gentle tip-over", |painter, c| {
            painter.hline(c.x - 8.0..=c.x + 8.0, c.y, Stroke::new(2.0, ANALYTIC));
        });
    });

    let size = vec2(ui.available_width(), 150.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter_at(rect);
    let plot = Rect::from_min_max(rect.min + vec2(46.0, 8.0), rect.max - vec2(4.0, 20.0));

    let largest = (0..6)
        .map(|i| (points(observed[i]).abs() + interval(observed[i])).max(points(theory[i]).abs()))
        .fold(0.0, f32::max);
    let step = nice_step(largest * 1.05 / 2.0);
    let limit = (largest * 1.05 / step).ceil().max(1.0) * step;
    let y = |v: f32| plot.center().y - v / limit * plot.height() / 2.0;
    let x = |i: usize| plot.left() + plot.width() * (i as f32 + 0.5) / 6.0;

    let lines = (limit / step).round() as i32;
    for k in -lines..=lines {
        let v = k as f32 * step;
        let colour = if k == 0 { MUTED } else { GRID };
        painter.hline(plot.x_range(), y(v), Stroke::new(1.0, colour));
        let decimals = if step < 0.1 { 2 } else { 1 };
        let text = if k == 0 {
            "1/6".into()
        } else {
            format!("{v:+.decimals$}")
        };
        let at = pos2(plot.left() - 6.0, y(v));
        painter.text(
            at,
            Align2::RIGHT_CENTER,
            text,
            FontId::proportional(11.0),
            MUTED,
        );
    }
    for i in 0..6 {
        let (cx, v, e) = (x(i), points(observed[i]), interval(observed[i]));
        painter.add(Shape::line_segment(
            [pos2(cx, y(v - e)), pos2(cx, y(v + e))],
            Stroke::new(2.0, SIMULATED),
        ));
        painter.circle(pos2(cx, y(v)), 4.5, SIMULATED, Stroke::new(1.5, SURFACE));
        let t = y(points(theory[i]));
        painter.hline(cx - 16.0..=cx - 6.0, t, Stroke::new(2.0, ANALYTIC));
        painter.hline(cx + 6.0..=cx + 16.0, t, Stroke::new(2.0, ANALYTIC));
        let at = pos2(cx, rect.bottom() - 8.0);
        painter.text(
            at,
            Align2::CENTER_CENTER,
            (i + 1).to_string(),
            FontId::proportional(13.0),
            INK,
        );
    }

    if let Some(p) = response.hover_pos() {
        let i = ((p.x - plot.left()) / plot.width() * 6.0).clamp(0.0, 5.0) as usize;
        response.on_hover_text(format!(
            "Face {}\nSimulated: {:.3}% ± {:.3}\nAnalytic: {:.3}%\n{} rolls",
            i + 1,
            100.0 * observed[i],
            interval(observed[i]),
            100.0 * theory[i],
            thousands(counts[i]),
        ));
    }
}

fn legend(ui: &mut Ui, text: &str, mark: impl Fn(&egui::Painter, Pos2)) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(18.0, 14.0), Sense::hover());
    mark(ui.painter(), rect.center());
    ui.label(RichText::new(text).size(12.0).color(MUTED));
}

/// Round up to 1, 2 or 5 times a power of ten.
fn nice_step(v: f32) -> f32 {
    let base = 10f32.powf(v.max(1e-3).log10().floor());
    let m = v.max(1e-3) / base;
    base * if m <= 1.0 {
        1.0
    } else if m <= 2.0 {
        2.0
    } else if m <= 5.0 {
        5.0
    } else {
        10.0
    }
}
