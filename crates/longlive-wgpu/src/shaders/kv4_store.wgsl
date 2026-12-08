// fw_kv4_store: rows [from, from + len) of every head of x ([heads, n, d])
// into the 4-bit K/V cache (longlive_core::quant::Kv4Layout) at row dst_row,
// FourOverSix with the block maximum in amax[0] (kv4_amax + nv_amax):
// quant::kv4_quantize bit for bit. One thread per 64 channels of a row: four
// 16-value blocks, eight code words and one scale word; the row's maximum
// slot from the thread of head 0, channels 0..63.
struct P { n: u32, row0: u32, len: u32, heads: u32, d: u32, dst_row: u32, stride: u32, s_off: u32, a_off: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> amax: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = wg_index(wid, nwg) * 256u + lid.x;
    let per_row = p.d / 64u;
    if (t >= p.heads * p.len * per_row) { return; }
    let q = t % per_row;
    let hr = t / per_row;
    let i = hr % p.len;
    let h = hr / p.len;
    let src = (h * p.n + p.row0 + i) * p.d + q * 64u;
    let ri = h * p.stride + p.dst_row + i;
    let t_max = amax[0];
    let g = fp4_global(2u, t_max);
    let enc = g.x;
    let dec = g.y;
    var scales = 0u;
    for (var b = 0u; b < 4u; b = b + 1u) {
        let base = src + b * 16u;
        var sb = 0u;
        var w0 = 0u;
        var w1 = 0u;
        if (t_max > 0.0) {
            var bmax = 0.0;
            for (var j = 0u; j < 16u; j = j + 1u) {
                let v = abs(bf16_round(x[base + j]));
                if (v > bmax || v != v) { bmax = v; }
            }
            let high = div_rn(bmax, 6.0) * enc;
            let s4 = e4m3_sat(high * 1.5);
            let s6 = e4m3_sat(high);
            let sf4 = e4m3_val(s4);
            let sf6 = e4m3_val(s6);
            let inv4 = fp4_inv(sf4, dec);
            let inv6 = fp4_inv(sf6, dec);
            var e4 = 0.0;
            var e6 = 0.0;
            for (var j = 0u; j < 16u; j = j + 1u) {
                let v = bf16_round(x[base + j]);
                e4 = fos_err(v, sf4, inv4, t_max, e4);
                e6 = fos_err(v, sf6, inv6, t_max, e6);
            }
            let four = e4 < e6;
            sb = select(s6, s4, four);
            let inv = select(inv6, inv4, four);
            for (var j = 0u; j < 8u; j = j + 1u) {
                w0 = w0 | (e2m1_code(bf16_round(x[base + j]) * inv) << (4u * j));
                w1 = w1 | (e2m1_code(bf16_round(x[base + 8u + j]) * inv) << (4u * j));
            }
        }
        scales = scales | (sb << (8u * b));
        let cw = ri * (p.d / 8u) + q * 8u + b * 2u;
        dst[cw] = w0;
        dst[cw + 1u] = w1;
    }
    dst[p.s_off + ri * per_row + q] = scales;
    if (h == 0u && q == 0u) { dst[p.a_off + p.dst_row + i] = bitcast<u32>(t_max); }
}
