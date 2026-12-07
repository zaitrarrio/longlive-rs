// fw_attn_wide: attention for wide heads, 128 < d ≤ 1024, d a multiple of 4
// (the Wan VAE's single-head mid-block attention; ltx-rs's kernel without GQA
// or the causal mask, two accumulators wide). One 128-thread workgroup per
// (query row, head): the scaled query row sits in shared memory, each thread
// scores one key of a 128-key chunk, the chunk's max and sum are reduced in
// shared memory (so m and l are uniform), and thread t accumulates output
// channels 4t..4t+3 and 512+4t..512+4t+3 as two named vec4. Online softmax
// across chunks; output `[sq, heads·d]`.
struct P { heads: u32, sq: u32, sk: u32, d: u32, scale: f32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> qs: array<vec4<f32>, 256>;
var<workgroup> ps: array<f32, 128>;
var<workgroup> red: array<f32, 128>;

fn ld4(b: u32) -> vec4<f32> {
    return vec4<f32>(v[b], v[b + 1u], v[b + 2u], v[b + 3u]);
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = wid.x + wid.z * nwg.x;
    let h = wid.y;
    let t = lid.x;
    let d4 = p.d / 4u;
    let live = i < p.sq;
    let qb = (h * p.sq + i) * p.d;
    let lo = t < d4;
    let hi = t + 128u < d4;
    var q0 = vec4<f32>(0.0);
    var q1 = vec4<f32>(0.0);
    if (live && lo) {
        q0 = vec4<f32>(q[qb + 4u * t], q[qb + 4u * t + 1u], q[qb + 4u * t + 2u], q[qb + 4u * t + 3u]) * p.scale;
    }
    if (live && hi) {
        let c = 4u * (t + 128u);
        q1 = vec4<f32>(q[qb + c], q[qb + c + 1u], q[qb + c + 2u], q[qb + c + 3u]) * p.scale;
    }
    qs[t] = q0;
    qs[t + 128u] = q1;
    var m = -3.0e38;
    var l = 0.0;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    workgroupBarrier();
    for (var j0 = 0u; j0 < p.sk; j0 = j0 + 128u) {
        let j = j0 + t;
        var s = -3.0e38;
        if (j < p.sk) {
            let kb = (h * p.sk + j) * p.d;
            var sc = 0.0;
            for (var c = 0u; c < d4; c = c + 1u) {
                let kv = vec4<f32>(k[kb + 4u * c], k[kb + 4u * c + 1u], k[kb + 4u * c + 2u], k[kb + 4u * c + 3u]);
                sc = sc + dot(qs[c], kv);
            }
            s = sc;
        }
        red[t] = s;
        workgroupBarrier();
        for (var w = 64u; w > 0u; w = w / 2u) {
            if (t < w) { red[t] = max(red[t], red[t + w]); }
            workgroupBarrier();
        }
        let mt = max(m, red[0]);
        workgroupBarrier();
        var pj = 0.0;
        if (j < p.sk) { pj = exp(s - mt); }
        ps[t] = pj;
        red[t] = pj;
        workgroupBarrier();
        for (var w = 64u; w > 0u; w = w / 2u) {
            if (t < w) { red[t] = red[t] + red[t + w]; }
            workgroupBarrier();
        }
        let corr = exp(m - mt);
        l = l * corr + red[0];
        m = mt;
        acc0 = acc0 * corr;
        acc1 = acc1 * corr;
        let nk = min(128u, p.sk - j0);
        for (var jj = 0u; jj < nk; jj = jj + 1u) {
            let vb = (h * p.sk + j0 + jj) * p.d;
            if (lo) { acc0 = acc0 + ps[jj] * ld4(vb + 4u * t); }
            if (hi) { acc1 = acc1 + ps[jj] * ld4(vb + 4u * (t + 128u)); }
        }
        workgroupBarrier();
    }
    if (!live) { return; }
    var inv = 0.0;
    if (l > 0.0) { inv = 1.0 / l; }
    let ob = (i * p.heads + h) * p.d;
    if (lo) {
        let o = ob + 4u * t;
        out[o] = acc0.x * inv;
        out[o + 1u] = acc0.y * inv;
        out[o + 2u] = acc0.z * inv;
        out[o + 3u] = acc0.w * inv;
    }
    if (hi) {
        let o = ob + 4u * (t + 128u);
        out[o] = acc1.x * inv;
        out[o + 1u] = acc1.y * inv;
        out[o + 2u] = acc1.z * inv;
        out[o + 3u] = acc1.w * inv;
    }
}
