// TriAttention KV compression (longlive_core::triattn) on a K/V cache
// `[heads, stride, d]` of f32 bits or, with half, f16 pairs packed in u32.
//   op 0 kv_tri_scores: one thread per (head, scored row): RoPE inverted at
//        the row's tail-anchored position, the phase of q̄ · conj(k) per
//        frequency pair, cos(δ·ω + φ) summed over the temporal pairs for the
//        geometric offsets δ (mean or max over them), plus the (|q| − |q̄|)·|k|
//        term; f32 scores into dst at out_off, [heads, rows]. The offset
//        accumulators are eight named variables (never an array indexed in a
//        loop: the house rule for NVIDIA's compiler).
//   op 1 kv_gather: dst[h, j] = src[h, keep[keep_off + h·n + j]] rows, one
//        thread per word.
struct P {
    op: u32, heads: u32, stride: u32, d: u32,
    half: u32, row0: u32, rows: u32, stats_off: u32,
    out_off: u32, tpf: u32, grid_w: u32, pos0: u32,
    cur_end: u32, offsets: u32, agg_max: u32, tc: u32,
    hc: u32, keep_off: u32, n: u32, _a: u32,
}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> stats: array<f32>;
@group(0) @binding(3) var<storage, read> omega: array<f32>;
@group(0) @binding(4) var<storage, read> keep: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst: array<u32>;

// Channel c of cache row r of head h.
fn ld(h: u32, r: u32, c: u32) -> f32 {
    let e = (h * p.stride + r) * p.d + c;
    if (p.half != 0u) {
        let w = unpack2x16float(src[e / 2u]);
        return select(w.x, w.y, (e & 1u) != 0u);
    }
    return bitcast<f32>(src[e]);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = wg_index(wid, nwg) * 256u + lid.x;
    if (p.op == 1u) {
        let per = select(1u, 2u, p.half != 0u);
        let row_words = p.d / per;
        if (i >= p.heads * p.n * row_words) { return; }
        let c = i % row_words;
        let j = (i / row_words) % p.n;
        let h = i / (row_words * p.n);
        let r = keep[p.keep_off + h * p.n + j];
        dst[(h * p.stride + j) * row_words + c] = src[(h * p.stride + r) * row_words + c];
        return;
    }
    if (i >= p.heads * p.rows) { return; }
    let r = i % p.rows;
    let h = i / p.rows;
    let freq = p.d / 2u;
    let pos = p.pos0 + r;
    let frame = f32(pos / p.tpf);
    let rem = pos % p.tpf;
    let hh = f32(rem / p.grid_w);
    let ww = f32(rem % p.grid_w);
    let delta0 = f32(p.cur_end) - frame;
    let s_re = p.stats_off + h * freq;
    let s_im = p.stats_off + (p.heads + h) * freq;
    let s_abs = p.stats_off + (2u * p.heads + h) * freq;
    var b0 = 0.0; var b1 = 0.0; var b2 = 0.0; var b3 = 0.0;
    var b4 = 0.0; var b5 = 0.0; var b6 = 0.0; var b7 = 0.0;
    var extra = 0.0;
    for (var f = 0u; f < freq; f = f + 1u) {
        var coord = ww;
        if (f < p.tc) { coord = frame; } else if (f < p.tc + p.hc) { coord = hh; }
        let w = omega[f];
        let ang = coord * w;
        let ca = cos(ang);
        let sa = sin(ang);
        let kr = ld(h, p.row0 + r, 2u * f);
        let ki = ld(h, p.row0 + r, 2u * f + 1u);
        let pr = kr * ca + ki * sa;
        let pi = ki * ca - kr * sa;
        let qr = stats[s_re + f];
        let qi = stats[s_im + f];
        let phi = atan2(qi * pr - qr * pi, qr * pr + qi * pi);
        let kabs = sqrt(pr * pr + pi * pi);
        let qm = sqrt(qr * qr + qi * qi);
        let amp = qm * kabs;
        extra = extra + (stats[s_abs + f] - qm) * kabs;
        // Spatial pairs see no offset (Δh = Δw = 0): the same cos(φ) per offset.
        var wt = 0.0;
        if (f < p.tc) { wt = w; }
        b0 = b0 + amp * cos((delta0 + 1.0) * wt + phi);
        if (p.offsets > 1u) { b1 = b1 + amp * cos((delta0 + 2.0) * wt + phi); }
        if (p.offsets > 2u) { b2 = b2 + amp * cos((delta0 + 4.0) * wt + phi); }
        if (p.offsets > 3u) { b3 = b3 + amp * cos((delta0 + 8.0) * wt + phi); }
        if (p.offsets > 4u) { b4 = b4 + amp * cos((delta0 + 16.0) * wt + phi); }
        if (p.offsets > 5u) { b5 = b5 + amp * cos((delta0 + 32.0) * wt + phi); }
        if (p.offsets > 6u) { b6 = b6 + amp * cos((delta0 + 64.0) * wt + phi); }
        if (p.offsets > 7u) { b7 = b7 + amp * cos((delta0 + 128.0) * wt + phi); }
    }
    var acc = b0 + extra;
    if (p.agg_max != 0u) {
        if (p.offsets > 1u) { acc = max(acc, b1 + extra); }
        if (p.offsets > 2u) { acc = max(acc, b2 + extra); }
        if (p.offsets > 3u) { acc = max(acc, b3 + extra); }
        if (p.offsets > 4u) { acc = max(acc, b4 + extra); }
        if (p.offsets > 5u) { acc = max(acc, b5 + extra); }
        if (p.offsets > 6u) { acc = max(acc, b6 + extra); }
        if (p.offsets > 7u) { acc = max(acc, b7 + extra); }
    } else {
        if (p.offsets > 1u) { acc = acc + b1 + extra; }
        if (p.offsets > 2u) { acc = acc + b2 + extra; }
        if (p.offsets > 3u) { acc = acc + b3 + extra; }
        if (p.offsets > 4u) { acc = acc + b4 + extra; }
        if (p.offsets > 5u) { acc = acc + b5 + extra; }
        if (p.offsets > 6u) { acc = acc + b6 + extra; }
        if (p.offsets > 7u) { acc = acc + b7 + extra; }
        acc = acc / f32(p.offsets);
    }
    dst[p.out_off + h * p.rows + r] = bitcast<u32>(acc);
    // Every declared binding must be statically used.
    if (p.op == 9999u) { dst[0] = keep[0] + src[0] + bitcast<u32>(stats[0] + omega[0]); }
}
