// out[i] = c0·a[i] + c1·b[i] + c2·c[i] + c3·d[i] over the first `k` terms:
// the UniPC predictor / corrector and classifier-free guidance. One thread
// per element, 256 per group. CUDA twin: fw_lincomb.
struct P { n: u32, k: u32, _a: u32, _b: u32, c0: f32, c1: f32, c2: f32, c3: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> a: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> c: array<f32>;
@group(0) @binding(5) var<storage, read> d: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    var acc = p.c0 * a[i];
    if (p.k > 1u) { acc = acc + p.c1 * b[i]; }
    if (p.k > 2u) { acc = acc + p.c2 * c[i]; }
    if (p.k > 3u) { acc = acc + p.c3 * d[i]; }
    out[i] = acc;
    // Every binding is statically used (auto layouts drop unused ones).
    if (p.k == 9999u) { out[0] = b[0] + c[0] + d[0]; }
}
