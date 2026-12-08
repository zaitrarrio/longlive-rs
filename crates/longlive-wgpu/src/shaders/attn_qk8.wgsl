// fw_attn_qk8: the 8-bit attention roundings emulated in f32
// (longlive_core::attn8, h3-rs's attn_qk8.wgsl). The source K / V rows are
// read from a cache (`src`, rows of each head `kstride` apart, f32 bits or,
// with `half`, f16 pairs packed in u32) or a packed buffer (kstride = sk);
// every output is packed `[heads][sk][d]` f32.
// mode 0: one workgroup per head, mean[h][c] = mean of src over the sk rows.
// mode 1: one workgroup per (64-row tile, head) of Q: qs = max|q| / 127,
//         q8 = round(q · (1/qs)) · qs, ties to even, clamped to ±127 (the
//         kernels' `v * inv`; the scale and inverse are correctly rounded).
// mode 2: the same per (tile, head) of K − mean into k8 (the mean is not
//         added back: softmax ignores a per-query constant).
// mode 3: with src = V and mean its mean (mode 0 on V): one workgroup per
//         head, vscale[h] = max|v − mean| / 448 into k8[h].
// mode 4: one workgroup per (64-row tile, head): the unitless E4M3 codes of
//         (v − mean) / vscale into q8 (the scale read from k8[h]).
// mode 5: one workgroup per (64-row tile, head): src copied as f32 into q8.
struct P { heads: u32, sq: u32, sk: u32, d: u32, mode: u32, kstride: u32, half: u32, _a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> src: array<u32>;
@group(0) @binding(3) var<storage, read_write> mean: array<f32>;
@group(0) @binding(4) var<storage, read_write> q8: array<f32>;
@group(0) @binding(5) var<storage, read_write> k8: array<f32>;

var<workgroup> red: array<f32, 256>;

// Row r, channel c of head h of the source.
fn ld(h: u32, r: u32, c: u32) -> f32 {
    let e = (h * p.kstride + r) * p.d + c;
    if (p.half != 0u) {
        let w = unpack2x16float(src[e / 2u]);
        return select(w.x, w.y, (e & 1u) != 0u);
    }
    return bitcast<f32>(src[e]);
}

// Correctly rounded a / b for normal operands (nv_act.wgsl's): NVIDIA
// divides through a reciprocal, which the oracle's scales must not see.
fn div_rn(a: f32, b: f32) -> f32 {
    let ua = bitcast<u32>(a);
    let ub = bitcast<u32>(b);
    let ea = i32(ua >> 23u);
    let eb = i32(ub >> 23u);
    if (ea == 0 || eb == 0 || ea >= 255 || eb >= 255) { return a / b; }
    let mb = (ub & 0x7FFFFFu) | 0x800000u;
    var r = (ua & 0x7FFFFFu) | 0x800000u;
    var e = ea - eb + 127;
    if (r < mb) { r = r << 1u; e = e - 1; }
    var qq = 0u;
    for (var i = 0u; i < 25u; i = i + 1u) {
        qq = qq << 1u;
        if (r >= mb) { r = r - mb; qq = qq | 1u; }
        r = r << 1u;
    }
    let guard = qq & 1u;
    qq = qq >> 1u;
    if (guard == 1u && (r != 0u || (qq & 1u) == 1u)) { qq = qq + 1u; }
    if (qq == 0x1000000u) { qq = 0x800000u; e = e + 1; }
    if (e <= 0 || e >= 255) { return a / b; }
    return bitcast<f32>((u32(e) << 23u) | (qq & 0x7FFFFFu));
}

// E4M3 code of v (cvt.rn.satfinite; quant::e4m3_satfinite's twin).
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

// E4M3 code → value, powers of two by bitcast.
fn e4m3_val(b: u32) -> f32 {
    let e = (b >> 3u) & 15u;
    let m = b & 7u;
    var v = f32(m) * (1.0 / 512.0);
    if (e != 0u) { v = bitcast<f32>(((e + 120u) << 23u) | (m << 20u)); }
    if ((b & 0x80u) != 0u) { v = -v; }
    return v;
}

// Workgroup max of every thread's `v` (all 256 threads must call it).
fn wg_max(tid: u32, v: f32) -> f32 {
    red[tid] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { red[tid] = max(red[tid], red[tid + s]); }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();
    return m;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let tid = lid.x;
    let d = p.d;
    if (p.mode == 0u) {
        let h = wid.x;
        if (tid < d) {
            var acc = 0.0;
            for (var r = 0u; r < p.sk; r = r + 1u) {
                acc = acc + ld(h, r, tid);
            }
            mean[h * d + tid] = div_rn(acc, f32(max(p.sk, 1u)));
        }
        return;
    }
    if (p.mode == 3u) {
        let h = wid.x;
        var mx = 0.0;
        for (var i = tid; i < p.sk * d; i = i + 256u) {
            let c = i % d;
            mx = max(mx, abs(ld(h, i / d, c) - mean[h * d + c]));
        }
        let m = wg_max(tid, mx);
        if (tid == 0u) { k8[h] = div_rn(m, 448.0); }
        return;
    }
    let t = wid.x;
    let h = wid.y;
    let rows_total = select(p.sk, p.sq, p.mode == 1u);
    let row0 = t * 64u;
    let rows = min(64u, rows_total - row0);
    let base = (h * rows_total + row0) * d;
    let total = rows * d;
    if (p.mode == 5u) {
        for (var i = tid; i < total; i = i + 256u) {
            q8[base + i] = ld(h, row0 + i / d, i % d);
        }
        return;
    }
    if (p.mode == 4u) {
        let sc = k8[h];
        var inv = 0.0;
        if (sc > 0.0) { inv = div_rn(1.0, sc); }
        for (var i = tid; i < total; i = i + 256u) {
            let c = i % d;
            q8[base + i] = e4m3_val(e4m3_sat((ld(h, row0 + i / d, c) - mean[h * d + c]) * inv));
        }
        return;
    }
    var mx = 0.0;
    for (var i = tid; i < total; i = i + 256u) {
        var v = 0.0;
        if (p.mode == 1u) { v = q[base + i]; } else { v = ld(h, row0 + i / d, i % d) - mean[h * d + i % d]; }
        mx = max(mx, abs(v));
    }
    let sc = div_rn(wg_max(tid, mx), 127.0);
    var inv = 0.0;
    if (sc > 0.0) { inv = div_rn(1.0, sc); }
    for (var i = tid; i < total; i = i + 256u) {
        var v = 0.0;
        if (p.mode == 1u) { v = q[base + i]; } else { v = ld(h, row0 + i / d, i % d) - mean[h * d + i % d]; }
        let r = clamp(round(v * inv), -127.0, 127.0) * sc;
        if (p.mode == 1u) { q8[base + i] = r; } else { k8[base + i] = r; }
    }
}
