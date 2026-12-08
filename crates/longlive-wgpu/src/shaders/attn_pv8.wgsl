// fw_attention_pv8: the 8-bit attention oracle
// (longlive_core::attn8::attention_pv8_reference) as a two-pass kernel, one
// workgroup per (query row, head), thread c owning output channel c (d ≤
// 128). q8 / k8 are the INT8-rounded copies (attn_qk8.wgsl modes 1 / 2), v8
// the unitless E4M3 codes of V − mean (modes 3 / 4) with vmean [heads][d] and
// vscale [heads], all packed [heads][rows][d]. Pass 1: the row maximum of the
// scores in log2 units (keys split over the threads), rounded up to an
// integer. Pass 2, 128 keys at a time: thread j scores key j, p = exp2(s −
// ⌈m⌉ + 6) exact into its share of the denominator and rounded to E4M3 into
// shared memory; then thread c sums p₈ · v₈[c] over the chunk in key order
// (the oracle's order). o = Σ p₈ v₈ · vscale / Σ p + mean. An emulation:
// the CUDA kernels run int8 / fp8 tensor cores on the same codes.
struct P { heads: u32, sq: u32, sk: u32, d: u32, sl2: f32, gx: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q8: array<f32>;
@group(0) @binding(2) var<storage, read> k8: array<f32>;
@group(0) @binding(3) var<storage, read> v8: array<f32>;
@group(0) @binding(4) var<storage, read> vmean: array<f32>;
@group(0) @binding(5) var<storage, read> vscale: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

var<workgroup> qs: array<f32, 128>;
var<workgroup> pw: array<f32, 128>;
var<workgroup> red: array<f32, 128>;

fn e4m3_sat(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    let sign = (u >> 24u) & 0x80u;
    let a = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u) { return sign | 0x7Fu; }
    if (a >= 0x43E00000u) { return sign | 0x7Eu; }
    if (a < 0x3C800000u) {
        let m = u32(round(bitcast<f32>(a) * 512.0));
        return sign | m;
    }
    var e = i32(a >> 23u) - 127;
    var m = (a >> 20u) & 7u;
    let rem = a & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u) == 1u)) {
        m = m + 1u;
        if (m == 8u) { m = 0u; e = e + 1; }
    }
    return sign | (u32(e + 7) << 3u) | m;
}

fn e4m3_val(b: u32) -> f32 {
    let e = (b >> 3u) & 15u;
    let m = b & 7u;
    var v = f32(m) * (1.0 / 512.0);
    if (e != 0u) { v = bitcast<f32>(((e + 120u) << 23u) | (m << 20u)); }
    if ((b & 0x80u) != 0u) { v = -v; }
    return v;
}

// Score of key j against the row in qs, in log2 units (sequential dot).
fn score(h: u32, j: u32) -> f32 {
    let kb = (h * p.sk + j) * p.d;
    var s = 0.0;
    for (var c = 0u; c < p.d; c = c + 1u) { s = s + qs[c] * k8[kb + c]; }
    return s * p.sl2;
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let tid = lid.x;
    let i = wid.x + wid.y * p.gx;
    let h = wid.z;
    // Uniform per workgroup: a whole workgroup is in or out.
    if (i >= p.sq) { return; }
    let d = p.d;
    if (tid < d) { qs[tid] = q8[(h * p.sq + i) * d + tid]; }
    workgroupBarrier();
    var m = -1e30;
    for (var j = tid; j < p.sk; j = j + 128u) { m = max(m, score(h, j)); }
    red[tid] = m;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) { red[tid] = max(red[tid], red[tid + s]); }
        workgroupBarrier();
    }
    let mi = ceil(red[0]);
    workgroupBarrier();
    var acc = 0.0;
    var l = 0.0;
    for (var j0 = 0u; j0 < p.sk; j0 = j0 + 128u) {
        let n = min(128u, p.sk - j0);
        if (tid < n) {
            let pr = exp2(score(h, j0 + tid) - mi + 6.0);
            l = l + pr;
            pw[tid] = e4m3_val(e4m3_sat(pr));
        }
        workgroupBarrier();
        if (tid < d) {
            for (var j = 0u; j < n; j = j + 1u) {
                acc = acc + pw[j] * v8[(h * p.sk + j0 + j) * d + tid];
            }
        }
        workgroupBarrier();
    }
    red[tid] = l;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
        workgroupBarrier();
    }
    let lt = red[0];
    var inv = 0.0;
    if (lt > 0.0) { inv = vscale[h] / lt; }
    if (tid < d) { out[(i * p.heads + h) * d + tid] = acc * inv + vmean[h * d + tid]; }
}
