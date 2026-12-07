// fw_conv3d: implicit-GEMM 3-D conv over one frame-major volume `[t, cin, h,
// w]` (the Wan VAE encoder): M = ot·oh·ow output voxels, N = cout, K =
// cin·kt·kh·kw in `(ci, dt, dy, dx)` order (the PyTorch weight flattened).
// Zero padding (`pt` / `ph` / `pw` in front, the back implied by the input
// bounds) and strides are taken by address; the im2col is never stored.
// Output `[ot, cout, oh, ow]`; epilogue 0 none, 1 relu, 2 add + relu, 4 add.
struct P { cin: u32, cout: u32, t: u32, h: u32, w: u32, kt: u32, kh: u32, kw: u32,
           st: u32, sh: u32, sw: u32, pt: u32, ph: u32, pw: u32, ot: u32, oh: u32,
           ow: u32, has_bias: u32, ep: u32, _p: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<{W_TYPE}>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> res: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

fn load_w(i: u32) -> f32 { {W_LOAD} }

var<workgroup> xs: array<array<f32, 64>, 16>;
var<workgroup> ws: array<array<f32, 64>, 16>;

fn load_x(m: u32, kidx: u32) -> f32 {
    let plane = p.oh * p.ow;
    let to = m / plane;
    let r = m % plane;
    let oy = r / p.ow;
    let ox = r % p.ow;
    let dx = kidx % p.kw;
    let r1 = kidx / p.kw;
    let dy = r1 % p.kh;
    let r2 = r1 / p.kh;
    let dt = r2 % p.kt;
    let ci = r2 / p.kt;
    let ti = i32(to * p.st + dt) - i32(p.pt);
    let yi = i32(oy * p.sh + dy) - i32(p.ph);
    let xi = i32(ox * p.sw + dx) - i32(p.pw);
    if (ti < 0 || yi < 0 || xi < 0 || ti >= i32(p.t) || yi >= i32(p.h) || xi >= i32(p.w)) {
        return 0.0;
    }
    return x[((u32(ti) * p.cin + ci) * p.h + u32(yi)) * p.w + u32(xi)];
}

fn emit(m: u32, n: u32, acc: f32) {
    let mt = p.ot * p.oh * p.ow;
    if (m >= mt || n >= p.cout) { return; }
    let plane = p.oh * p.ow;
    let o = ((m / plane) * p.cout + n) * plane + m % plane;
    var v = acc;
    if (p.has_bias != 0u) { v = v + bias[n]; }
    if (p.ep == 1u) { v = max(v, 0.0); }
    if (p.ep == 2u) { v = max(v + res[o], 0.0); }
    if (p.ep == 4u) { v = v + res[o]; }
    out[o] = v;
}

fn emit_row(m: u32, n: u32, c: vec4<f32>) {
    emit(m, n, c.x);
    emit(m, n + 16u, c.y);
    emit(m, n + 32u, c.z);
    emit(m, n + 48u, c.w);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let mt = p.ot * p.oh * p.ow;
    let kt = p.cin * p.kt * p.kh * p.kw;
    let m0 = (wid.y + wid.z * nwg.y) * 64u;
    let n0 = wid.x * 64u;
    let tid = lid.y * 16u + lid.x;
    // 4×4 block as named vec4 (rows ty + 16i, cols tx + 16j).
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < kt; k0 = k0 + 16u) {
        for (var i = 0u; i < 4u; i = i + 1u) {
            let e = tid + i * 256u;
            let r = e / 16u;
            let kk = e % 16u;
            let gk = k0 + kk;
            var xv = 0.0;
            if (m0 + r < mt && gk < kt) { xv = load_x(m0 + r, gk); }
            xs[kk][r] = xv;
            var wv = 0.0;
            if (n0 + r < p.cout && gk < kt) { wv = load_w((n0 + r) * kt + gk); }
            ws[kk][r] = wv;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let b = vec4<f32>(ws[kk][lid.x], ws[kk][lid.x + 16u], ws[kk][lid.x + 32u], ws[kk][lid.x + 48u]);
            c0 = fma(vec4<f32>(xs[kk][lid.y]), b, c0);
            c1 = fma(vec4<f32>(xs[kk][lid.y + 16u]), b, c1);
            c2 = fma(vec4<f32>(xs[kk][lid.y + 32u]), b, c2);
            c3 = fma(vec4<f32>(xs[kk][lid.y + 48u]), b, c3);
        }
        workgroupBarrier();
    }
    let n = n0 + lid.x;
    emit_row(m0 + lid.y, n, c0);
    emit_row(m0 + lid.y + 16u, n, c1);
    emit_row(m0 + lid.y + 32u, n, c2);
    emit_row(m0 + lid.y + 48u, n, c3);
    // Keep every binding statically used (auto layouts drop unused ones).
    if (p._p == 7777u) { out[0] = res[0] + bias[0]; }
}
