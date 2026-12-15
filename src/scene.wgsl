// The casino table, ray traced. Lengths are centimetres, z is up.
//
// The die is the same solid the physics rolls: a rounded cube with spherical
// pips cut out of it, as a signed distance field in the frame of its
// geometric centre. Each frame shoots a few rays per pixel with jittered lens,
// shutter and light samples; `resolve` averages them over time.

struct Scene {
    eye: vec4f,          // w: lens radius
    right: vec4f,        // scaled by tan(fov/2) * aspect; w: focus distance
    up: vec4f,           // scaled by tan(fov/2); w: pixel angle
    forward: vec4f,      // w: frame index
    prev_eye: vec4f,     // w: samples per pixel
    prev_right: vec4f,   // w: 1 if nothing moved since the last frame
    prev_up: vec4f,
    prev_forward: vec4f,
    // Geometric centre and orientation, at the end and start of the shutter.
    die_pos: vec4f,      // w: half width
    die_rot: vec4f,
    prev_die_pos: vec4f, // w: fillet radius
    prev_die_rot: vec4f,
    pip: vec4f,          // rim radius, depth, spacing, sphere radius
    table: vec4f,        // half length, half width, rail height, rail width
};

@group(0) @binding(0) var<uniform> S: Scene;

const PI = 3.14159265;
const IOR = 1.49;

struct FullscreenOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn fullscreen(@builtin(vertex_index) i: u32) -> FullscreenOut {
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return FullscreenOut(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
}

// ---- Random numbers --------------------------------------------------------

fn hash3(p: vec3u) -> vec3f {
    var v = p * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> vec3u(16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return vec3f(v & vec3u(0xffffffu)) / 16777216.0;
}

// A low-discrepancy sequence per pixel, randomly offset between pixels.
fn sample2(pixel: vec2u, dimension: u32, index: u32) -> vec2f {
    let offset = hash3(vec3u(pixel, dimension)).xy;
    let i = f32(index % 4096u);
    return fract(offset + i * vec2f(0.7548776662, 0.5698402910));
}

fn hash2(p: vec2f) -> f32 {
    let q = vec2i(floor(p));
    return hash3(vec3u(bitcast<vec2u>(q), 7u)).x;
}

fn value_noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = p - i;
    let w = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2f(1.0, 0.0)), w.x),
               mix(hash2(i + vec2f(0.0, 1.0)), hash2(i + vec2f(1.0, 1.0)), w.x), w.y);
}

// ---- Die -------------------------------------------------------------------

struct Pose { pos: vec3f, rot: vec4f };

fn rotate(q: vec4f, v: vec3f) -> vec3f {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
fn unrotate(q: vec4f, v: vec3f) -> vec3f {
    return rotate(vec4f(-q.xyz, q.w), v);
}

fn pose_at(shutter: f32) -> Pose {
    var q0 = S.prev_die_rot;
    if dot(q0, S.die_rot) < 0.0 { q0 = -q0; }
    return Pose(mix(S.prev_die_pos.xyz, S.die_pos.xyz, shutter),
                normalize(mix(q0, S.die_rot, shutter)));
}

fn rounded_cube(p: vec3f) -> f32 {
    let r = S.prev_die_pos.w;
    let q = abs(p) - (S.die_pos.w - r);
    return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

// Distance to the nearest pip sphere's surface, negative outside the sphere.
// Only the closest face is considered; its layout matches `PIP_LAYOUT`.
fn pip_cut(p: vec3f) -> f32 {
    if S.pip.y <= 0.0 { return -1e3; }
    let a = abs(p);
    var count: u32;
    var h: vec3f; // in-plane coordinates, then height
    if a.x >= a.y && a.x >= a.z {
        count = select(6u, 1u, p.x > 0.0); h = vec3f(p.y, p.z, a.x);
    } else if a.y >= a.z {
        count = select(5u, 2u, p.y > 0.0); h = vec3f(p.z, p.x, a.y);
    } else {
        count = select(4u, 3u, p.z > 0.0); h = vec3f(p.x, p.y, a.z);
    }
    let s = S.pip.z;
    let z = S.die_pos.w + S.pip.w - S.pip.y;
    var d = 1e3;
    if (count & 1u) == 1u { d = length(vec3f(h.xy, h.z - z)); }
    if count >= 4u {
        d = min(d, length(vec3f(abs(h.xy) - s, h.z - z)));
    } else if count >= 2u {
        let m = h.xy * select(-1.0, 1.0, h.x + h.y > 0.0);
        d = min(d, length(vec3f(m - s, h.z - z)));
    }
    if count == 6u { d = min(d, length(vec3f(abs(h.x) - s, h.y, h.z - z))); }
    return S.pip.w - d;
}

fn die_sdf(p: vec3f) -> f32 {
    // A slightly smooth maximum breaks the rim's razor edge.
    let a = rounded_cube(p);
    let b = pip_cut(p);
    let k = 0.006;
    let h = max(k - abs(a - b), 0.0) / k;
    return max(a, b) + h * h * k * 0.25;
}

fn die_normal(p: vec3f) -> vec3f {
    let e = vec2f(1.0, -1.0) * 0.0008;
    return normalize(e.xyy * die_sdf(p + e.xyy) + e.yyx * die_sdf(p + e.yyx)
                   + e.yxy * die_sdf(p + e.yxy) + e.xxx * die_sdf(p + e.xxx));
}

// Nearest hit from outside, in die space, or -1.
fn die_hit(ro: vec3f, rd: vec3f) -> f32 {
    let bound = S.die_pos.w * 1.7321;
    let b = dot(ro, rd);
    let disc = b * b - dot(ro, ro) + bound * bound;
    if disc < 0.0 { return -1.0; }
    let far = -b + sqrt(disc);
    var t = max(-b - sqrt(disc), 0.0);
    for (var i = 0; i < 72 && t < far; i++) {
        let d = die_sdf(ro + rd * t);
        if d < 0.0004 { return t; }
        t += d;
    }
    return -1.0;
}

fn die_exit(ro: vec3f, rd: vec3f) -> f32 {
    var t = 0.004;
    for (var i = 0; i < 48; i++) {
        let d = -die_sdf(ro + rd * t);
        if d < 0.0004 { break; }
        t += d;
    }
    return t;
}

// ---- Light -----------------------------------------------------------------

// A long shaded lamp over the table, as in any card room.
const LAMP_CENTRE = vec3f(8.0, 12.0, 62.0);
const LAMP_HALF = vec2f(17.0, 7.0);
const LAMP_COLOUR = vec3f(1.0, 0.80, 0.56) * 33.0;

fn lamp_seen(ro: vec3f, rd: vec3f) -> vec3f {
    if rd.z <= 1e-4 { return vec3f(0.0); }
    let p = ro + rd * ((LAMP_CENTRE.z - ro.z) / rd.z);
    let q = (abs(p.xy - LAMP_CENTRE.xy) - LAMP_HALF) / vec2f(1.5);
    return LAMP_COLOUR * (1.0 - smoothstep(0.0, 1.0, max(q.x, q.y)));
}

// The room beyond the table: near-dark, with out-of-focus warm lights.
fn room(ro: vec3f, rd: vec3f) -> vec3f {
    let up = rd.z;
    var c = mix(vec3f(0.030, 0.014, 0.010), vec3f(0.010, 0.007, 0.011), smoothstep(-0.1, 0.5, up));
    // A long warm sconce along the far wall, for the polished faces to mirror.
    c += vec3f(1.0, 0.58, 0.28) * 0.75 * smoothstep(0.2, 0.9, rd.y)
       * smoothstep(0.16, 0.30, up) * smoothstep(0.58, 0.40, up);
    let az = atan2(rd.y, rd.x) / PI;
    for (var i = 0u; i < 2u; i++) {
        let grid = vec2f(26.0, 13.0) * (1.0 + 0.6 * f32(i));
        let g = vec2f(az, asin(clamp(up, -1.0, 1.0))) * grid + f32(i) * 3.7;
        let id = floor(g);
        let h = hash3(vec3u(bitcast<vec2u>(vec2i(id)), 31u + i));
        let d = length((fract(g) - 0.3 - 0.4 * h.xy) * vec2f(1.0, 1.0));
        let on = step(0.62, h.z) * smoothstep(0.75, 0.25, up) * smoothstep(-0.05, 0.05, up);
        let disc = smoothstep(0.17, 0.13, d) * (0.7 + 0.3 * smoothstep(0.08, 0.15, d));
        let hue = mix(vec3f(1.0, 0.50, 0.16), vec3f(1.0, 0.22, 0.12), step(0.5, h.x));
        c += hue * on * disc * (0.25 + 0.5 * h.y);
    }
    return c;
}

// Light from a lamp sample reaching `p`, coloured by any die in the way.
fn lamp_light(p: vec3f, n: vec3f, xi: vec2f, pose: Pose, shadowed: bool) -> vec3f {
    let target_point = LAMP_CENTRE + vec3f((2.0 * xi - 1.0) * LAMP_HALF, 0.0);
    let to = target_point - p;
    let d2 = dot(to, to);
    let l = to / sqrt(d2);
    let cosine = max(dot(n, l), 0.0) * max(l.z, 0.0);
    if cosine <= 0.0 { return vec3f(0.0); }
    var e = LAMP_COLOUR * cosine * (4.0 * LAMP_HALF.x * LAMP_HALF.y) / (d2 * PI);
    if shadowed {
        let ro = unrotate(pose.rot, p - pose.pos);
        let rd = unrotate(pose.rot, l);
        let t = die_hit(ro + rd * 0.01, rd);
        if t >= 0.0 {
            // Red acrylic: a little light gets through, less the longer its
            // path, with a soft bright core where the die acts as a lens.
            let q = ro + rd * (t + 0.02);
            let path = die_exit(q, rd);
            e *= exp(-ABSORPTION * path) * 0.30;
        }
    }
    return e;
}

// ---- Surroundings ----------------------------------------------------------

struct Hit { t: f32, n: vec3f, kind: u32 };
const NOTHING = 0u;
const FELT = 1u;
const WALL = 2u;
const WOOD = 3u;

fn box_hit(ro: vec3f, rd: vec3f, lo: vec3f, hi: vec3f, kind: u32, best: Hit) -> Hit {
    let inv = 1.0 / rd;
    let a = (lo - ro) * inv;
    let b = (hi - ro) * inv;
    let near = min(a, b);
    let far = max(a, b);
    let t = max(near.x, max(near.y, near.z));
    if t < 0.001 || t > min(far.x, min(far.y, far.z)) || t >= best.t { return best; }
    let n = -sign(rd) * step(near.yzx, near.xyz) * step(near.zxy, near.xyz);
    return Hit(t, n, kind);
}

fn surroundings(ro: vec3f, rd: vec3f) -> Hit {
    var h = Hit(1e6, vec3f(0.0), NOTHING);
    if rd.z < 0.0 {
        h = Hit(-ro.z / rd.z, vec3f(0.0, 0.0, 1.0), FELT);
    }
    let T = S.table;
    let top = T.z;
    for (var i = 0; i < 4; i++) {
        let s = select(-1.0, 1.0, (i & 1) == 1);
        var lo = vec3f(-T.x - T.w, s * T.y, 0.0);
        var hi = vec3f(T.x + T.w, s * (T.y + T.w), top);
        if i >= 2 {
            lo = vec3f(s * T.x, -T.y - T.w, 0.0);
            hi = vec3f(s * (T.x + T.w), T.y + T.w, top);
        }
        h = box_hit(ro, rd, min(lo, hi), max(lo, hi), WALL, h);
        // A wooden cap overhangs the wall.
        h = box_hit(ro, rd, min(lo, hi) + vec3f(-0.7, -0.7, top), max(lo, hi) + vec3f(0.7, 0.7, 2.2), WOOD, h);
    }
    return h;
}

// Paint of the table layout: coverage, then 1 for gold or 0 for white.
fn table_paint(p: vec2f, footprint: f32) -> vec2f {
    let soft = max(footprint, 0.015);
    // Distance to each stroke, less half its width.
    let rails = min(abs(p.y - 9.0) - 0.22, abs(p.y - 10.0) - 0.07);
    let outer = min(abs(p.y - 27.0) - 0.22, abs(p.y + 15.0) - 0.22);
    let cell = fract(p.x / 24.0 + 0.5) * 24.0 - 12.0;
    let inside = max(10.0 - p.y, p.y - 27.0);
    let bars = max(12.0 - abs(cell) - 0.08, inside);
    let q = abs(vec2f(cell, p.y - 18.5));
    let rhombus = (q.x * 0.6 + q.y) * 0.857 - 4.6;
    let diamond = min(abs(rhombus) - 0.10, rhombus + 2.6);
    let gold = min(outer, min(bars, diamond));
    let d = min(rails, gold);
    let wear = 0.80 + 0.20 * value_noise(p * 9.0);
    return vec2f(smoothstep(soft, -soft, d) * wear, step(gold, rails));
}

struct Surface { albedo: vec3f, n: vec3f };

// Wool cloth: layers of short fibres lying every which way, each layer faded
// out before it gets too fine for the pixels to carry.
fn felt_surface(p: vec2f, footprint: f32, base: vec3f) -> Surface {
    var height = 0.0;
    var slope = vec2f(0.0);
    var scale = 11.0;
    for (var i = 0; i < 6; i++) {
        let fade = saturate(1.3 - footprint * scale * 1.2);
        if fade > 0.0 {
            let a = 0.4 + 2.4 * f32(i);
            let along = vec2f(cos(a), sin(a));
            let across = vec2f(-along.y, along.x);
            let q = vec2f(dot(p, along) * 0.3 + 31.0 * f32(i), dot(p, across)) * scale;
            let n0 = value_noise(q);
            height += (n0 - 0.5) * fade;
            slope += across * (value_noise(q + vec2f(0.0, 0.35)) - n0) * fade;
        }
        scale *= 1.5;
    }
    let mottle = 0.86 + 0.28 * value_noise(p * 0.35) * value_noise(p * 1.3 + 9.0);
    return Surface(base * mottle * (1.0 + 0.42 * height),
                   normalize(vec3f(-slope * 0.55, 1.0)));
}

// How much of the sky the die hides from a point on the table.
fn die_occlusion(p: vec3f, pose: Pose) -> f32 {
    let q = unrotate(pose.rot, p - pose.pos);
    if dot(q, q) > 30.0 { return 1.0; }
    let n = unrotate(pose.rot, vec3f(0.0, 0.0, 1.0));
    var occlusion = 0.0;
    var w = 0.55;
    for (var i = 1; i <= 4; i++) {
        let h = 0.13 * f32(i * i);
        occlusion += w * max(h - rounded_cube(q + n * h), 0.0) / h;
        w *= 0.6;
    }
    return 1.0 - saturate(occlusion) * 0.95;
}

// Radiance of everything that is not the die along a ray. `far` is the
// distance already travelled, which sets how much detail is worth drawing.
fn shade_surroundings(ro: vec3f, rd: vec3f, far: f32, xi: vec2f, pose: Pose) -> vec3f {
    let hit = surroundings(ro, rd);
    if hit.kind == NOTHING { return room(ro, rd) + lamp_seen(ro, rd); }
    let p = ro + rd * hit.t;
    let footprint = (far + hit.t) * S.up.w / max(abs(dot(rd, hit.n)), 0.08);
    let ambient = vec3f(0.12, 0.085, 0.07);
    let facing = saturate(-dot(rd, hit.n));

    if hit.kind == WOOD {
        let along = select(p.xy, p.yx, abs(p.x) > S.table.x - 1.0);
        let grain = value_noise(vec2f(along.x * 0.25, along.y * 7.0 + p.z * 7.0))
                  * value_noise(vec2f(along.x * 0.9 + 40.0, along.y * 23.0 + p.z * 23.0));
        let albedo = mix(vec3f(0.11, 0.030, 0.012), vec3f(0.26, 0.085, 0.030), grain);
        let r = reflect(rd, hit.n);
        let fresnel = 0.04 + 0.96 * pow(1.0 - facing, 5.0);
        return albedo * (lamp_light(p, hit.n, xi, pose, false) + ambient)
             + fresnel * (room(p, r) + lamp_seen(p, r));
    }

    let green = vec3f(0.006, 0.125, 0.048);
    var s: Surface;
    var light: vec3f;
    var sky = ambient;
    if hit.kind == WALL {
        let uv = select(p.xz, p.yz, abs(hit.n.x) > 0.5);
        s = felt_surface(uv, footprint, green * 0.8);
        s.n = hit.n;
        light = lamp_light(p, hit.n, xi, pose, false);
    } else {
        s = felt_surface(p.xy, footprint, green);
        let paint = table_paint(p.xy, footprint);
        let ink = mix(vec3f(0.62, 0.60, 0.52), vec3f(0.62, 0.36, 0.07), paint.y);
        s.albedo = mix(s.albedo, ink * (0.85 + 0.3 * s.n.x), paint.x * 0.88);
        light = lamp_light(p, s.n, xi, pose, true);
        sky *= die_occlusion(p, pose);
        // Corners where the cloth meets the wall.
        let wall = min(S.table.x - abs(p.x), S.table.y - abs(p.y));
        sky *= 0.5 + 0.5 * saturate(wall / 8.0);
        // The shade keeps the lamp's light to the middle of the table.
        let q = length(p.xy / vec2f(70.0, 42.0));
        light *= 1.0 - 0.85 * smoothstep(0.1, 1.0, q);
    }
    // Stray fibres catch light at grazing angles.
    let sheen = vec3f(0.035, 0.075, 0.045) * pow(1.0 - facing, 3.0);
    return (s.albedo + sheen) * (light + sky);
}

// ---- Die shading -----------------------------------------------------------

const ABSORPTION = vec3f(0.22, 3.4, 3.0); // per cm

fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    // eta: index on the incident side over the far side.
    let s2 = eta * eta * (1.0 - cos_i * cos_i);
    if s2 >= 1.0 { return 1.0; }
    let cos_t = sqrt(1.0 - s2);
    let a = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    let b = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    return 0.5 * (a * a + b * b);
}

fn in_pip(p: vec3f) -> bool {
    return S.pip.y > 0.0 && pip_cut(p) > rounded_cube(p) && rounded_cube(p) < -0.004;
}

// White enamel lining the drilled pips.
fn enamel(world: vec3f, n: vec3f, xi: vec2f, pose: Pose) -> vec3f {
    let up = 0.5 + 0.5 * n.z;
    return vec3f(0.82, 0.80, 0.75) * (lamp_light(world + n * 0.01, n, xi, pose, true)
         + mix(vec3f(0.05, 0.08, 0.05), vec3f(0.20, 0.15, 0.13), up));
}

fn shade_die(ro: vec3f, rd: vec3f, t: f32, far: f32, xi: vec2f, pose: Pose) -> vec3f {
    var p = ro + rd * t;
    var n = die_normal(p);
    let to_world = pose.rot;
    let world = pose.pos + rotate(to_world, p);
    if in_pip(p) {
        // Pips are shallow, so a depth term stands in for self-occlusion.
        let depth = saturate(-rounded_cube(p) / max(S.pip.y, 0.01));
        return enamel(world, rotate(to_world, n), xi, pose) * (1.0 - 0.35 * depth);
    }

    let cos_i = saturate(-dot(rd, n));
    let f = fresnel_dielectric(cos_i, 1.0 / IOR);
    let mirror = rotate(to_world, reflect(rd, n));
    var out = f * shade_surroundings(world + rotate(to_world, n) * 0.01, mirror, far + 6.0, xi, pose);

    // Follow the refracted ray through the body, bouncing where it must.
    var d = refract(rd, n, 1.0 / IOR);
    var through = vec3f(1.0 - f);
    for (var bounce = 0; bounce < 4; bounce++) {
        let s = die_exit(p, d);
        p += d * s;
        // The dye scatters a little as well as absorbing, which is what keeps
        // red acrylic red rather than merely dark.
        out += through * vec3f(0.36, 0.006, 0.008) * (1.0 - exp(-0.75 * s));
        through *= exp(-ABSORPTION * s);
        n = die_normal(p);
        let at = pose.pos + rotate(to_world, p);
        if in_pip(p) {
            // The back of an enamelled pip, lit through the red body.
            let lit = 0.25 + 0.75 * saturate(0.5 - 0.5 * rotate(to_world, n).z);
            out += through * vec3f(0.95, 0.55, 0.50) * lit;
            return out;
        }
        let fi = fresnel_dielectric(saturate(dot(d, n)), IOR);
        if fi < 1.0 {
            let leaving = rotate(to_world, refract(d, -n, IOR));
            out += through * (1.0 - fi)
                 * shade_surroundings(at + rotate(to_world, n) * 0.01, leaving, far + 4.0, xi, pose);
        }
        through *= fi;
        if max(through.x, through.y) < 0.02 { break; }
        d = reflect(d, n);
    }
    // Whatever is still bouncing around comes out as a deep red glow.
    return out + through * vec3f(0.30, 0.02, 0.015);
}

// ---- Passes ----------------------------------------------------------------

struct TraceOut {
    @location(0) colour: vec4f,
    /// Where this pixel's surface was in the previous frame, in uv, and
    /// whether it is the die.
    @location(1) previous: vec4f,
};

@fragment
fn trace(in: FullscreenOut) -> TraceOut {
    let pixel = vec2u(in.clip.xy);
    let frame = u32(S.forward.w);
    let size = in.clip.xy / in.uv;

    // The pixel centre, for reprojection.
    let centre = (in.uv * 2.0 - 1.0) * vec2f(1.0, -1.0);
    let cd = normalize(S.forward.xyz + S.right.xyz * centre.x + S.up.xyz * centre.y);

    // A tumbling die needs more samples than the table behind it.
    let to_die = S.die_pos.xyz - S.eye.xyz;
    let miss = length(to_die - cd * dot(to_die, cd));
    let near_die = S.prev_right.w < 0.5 && miss < S.die_pos.w * 2.2;
    let spp = u32(S.prev_eye.w) * select(1u, 4u, near_die);

    var sum = vec3f(0.0);
    for (var s = 0u; s < spp; s++) {
        let index = frame * spp + s;
        let aa = sample2(pixel, 0u, index);
        let lens = sample2(pixel, 1u, index);
        let light = sample2(pixel, 2u, index);
        let shutter = sample2(pixel, 3u, index).x;

        let ndc = ((floor(in.clip.xy) + aa) / size * 2.0 - 1.0) * vec2f(1.0, -1.0);
        let dir = S.forward.xyz + S.right.xyz * ndc.x + S.up.xyz * ndc.y;
        let focus = S.eye.xyz + dir * S.right.w;
        let disc = sqrt(lens.x) * S.eye.w;
        let ro = S.eye.xyz + disc * (normalize(S.right.xyz) * cos(2.0 * PI * lens.y)
                                   + normalize(S.up.xyz) * sin(2.0 * PI * lens.y));
        let rd = normalize(focus - ro);

        // The shutter is open for the last third of the frame.
        let pose = pose_at(1.0 - 0.33 * shutter);
        let lo = unrotate(pose.rot, ro - pose.pos);
        let ld = unrotate(pose.rot, rd);
        let t = die_hit(lo, ld);
        var c: vec3f;
        if t >= 0.0 {
            c = shade_die(lo, ld, t, t, light, pose);
        } else {
            c = shade_surroundings(ro, rd, 0.0, light, pose);
        }
        sum += min(c, vec3f(6.0));
    }

    let pose = pose_at(1.0);
    let lo = unrotate(pose.rot, S.eye.xyz - pose.pos);
    let t = die_hit(lo, unrotate(pose.rot, cd));
    var was: vec3f;
    if t >= 0.0 {
        let then = pose_at(0.0);
        was = then.pos + rotate(then.rot, lo + unrotate(pose.rot, cd) * t);
    } else {
        was = S.eye.xyz + cd * min(surroundings(S.eye.xyz, cd).t, 1e4);
    }
    let v = was - S.prev_eye.xyz;
    let z = dot(v, S.prev_forward.xyz);
    let x = dot(v, S.prev_right.xyz) / dot(S.prev_right.xyz, S.prev_right.xyz) / z;
    let y = dot(v, S.prev_up.xyz) / dot(S.prev_up.xyz, S.prev_up.xyz) / z;
    return TraceOut(vec4f(sum / f32(spp), 1.0), vec4f(vec2f(x, -y) * 0.5 + 0.5, select(0.0, 1.0, t >= 0.0), 0.0));
}

@group(1) @binding(0) var current: texture_2d<f32>;
@group(1) @binding(1) var previous_uv: texture_2d<f32>;
@group(1) @binding(2) var history: texture_2d<f32>;
@group(1) @binding(3) var smooth_sampler: sampler;

// Blend the new samples into the running average, whose weight is kept in
// alpha. While anything moves, history is clamped to the colours around the
// pixel so that it cannot leave ghosts.
@fragment
fn resolve(in: FullscreenOut) -> @location(0) vec4f {
    let at = vec2i(in.clip.xy);
    let now = textureLoad(current, at, 0).rgb;
    if S.prev_right.w > 0.5 {
        let old = textureLoad(history, at, 0);
        let count = min(old.a + 1.0, 512.0);
        return vec4f(mix(old.rgb, now, 1.0 / count), count);
    }
    let motion = textureLoad(previous_uv, at, 0);
    let uv = motion.xy;
    if any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) { return vec4f(now, 1.0); }
    let old = textureSampleLevel(history, smooth_sampler, uv, 0.0);

    let limit = vec2i(textureDimensions(current)) - 1;
    var m1 = vec3f(0.0);
    var m2 = vec3f(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let c = textureLoad(current, clamp(at + vec2i(x, y), vec2i(0), limit), 0).rgb;
            m1 += c;
            m2 += c * c;
        }
    }
    m1 /= 9.0;
    let sigma = sqrt(max(m2 / 9.0 - m1 * m1, vec3f(0.0)));
    let kept = clamp(old.rgb, m1 - 1.25 * sigma, m1 + 1.25 * sigma);
    // Reflections and refractions do not move with the die's surface, so its
    // history goes stale quickly.
    let count = min(old.a + 1.0, select(10.0, 2.5, motion.z > 0.5));
    return vec4f(mix(kept, now, 1.0 / count), count);
}

// Filmic curve (Hable), then sRGB by hand: egui wants a non-sRGB target.
fn film(x: vec3f) -> vec3f {
    return (x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.50) + 0.06) - 0.0667;
}

@fragment
fn present(in: FullscreenOut) -> @location(0) vec4f {
    var c = textureSampleLevel(history, smooth_sampler, in.uv, 0.0).rgb;
    let q = in.uv - 0.5;
    c *= 1.0 - 0.9 * dot(q, q);
    c = saturate(film(c * 3.4) / film(vec3f(9.0)));
    c = select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, 12.92 * c, c < vec3f(0.0031308));
    let grain = hash3(vec3u(vec2u(in.clip.xy), 3u)).x - 0.5;
    return vec4f(c + grain / 255.0, 1.0);
}
