struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) color: vec3<f32>,
};

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
) -> VsOut {
    var out: VsOut;
    out.clip_position = u.view_proj * u.model * vec4<f32>(position, 1.0);
    // `model` is a rigid transform: its upper 3x3 is a pure rotation, so it
    // transforms normals directly — no inverse-transpose needed.
    out.world_normal = (u.model * vec4<f32>(normal, 0.0)).xyz;
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let light_dir = normalize(vec3<f32>(0.35, 0.75, 0.55));
    let diffuse = max(dot(n, light_dir), 0.0);
    // Each face keeps a fixed colour so the tumble is easy to follow; the
    // lighting is fixed in world space so faces brighten as they turn.
    return vec4<f32>(in.color * (0.3 + 0.7 * diffuse), 1.0);
}
