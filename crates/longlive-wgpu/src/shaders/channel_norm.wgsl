// fw_channel_norm: per location of a frame-major `[t, c, hw]` volume, the RMS
// norm over the c channels, `x / sqrt(mean_c x² + eps) · gamma[c]`, then SiLU
// when `silu` (the Wan VAE's WanRMS_norm + activation). One thread per
// location; neighbouring threads read neighbouring locations of each channel.
struct P { t: u32, c: u32, hw: u32, has_gamma: u32, eps: f32, silu: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let id = wg_index(wid, nwg) * 256u + lid.x;
    if (id >= p.t * p.hw) { return; }
    let f = id / p.hw;
    let l = id % p.hw;
    let base = f * p.c * p.hw + l;
    var q = 0.0;
    for (var ci = 0u; ci < p.c; ci = ci + 1u) {
        let v = x[base + ci * p.hw];
        q = q + v * v;
    }
    let inv = 1.0 / sqrt(q / f32(p.c) + p.eps);
    for (var ci = 0u; ci < p.c; ci = ci + 1u) {
        var g = 1.0;
        if (p.has_gamma != 0u) { g = gamma[ci]; }
        var y = x[base + ci * p.hw] * inv * g;
        if (p.silu != 0u) { y = y / (1.0 + exp(-y)); }
        out[base + ci * p.hw] = y;
    }
}
