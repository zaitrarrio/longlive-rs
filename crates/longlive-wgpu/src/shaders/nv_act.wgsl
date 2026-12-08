// fw_nv_act: the activation side of NVFP4 W4A4 (longlive_core::quant::
// Nvfp4::round_rows; h3-rs's kernel). One thread per 16-column block: round
// to bf16, take the block maximum, its E4M3 scale `e4m3(amax_b / 6 · encode)`
// with encode = 2688 / amax (the call's maximum in amax[0], from
// nv_amax.wgsl), each value's E2M1 code `e2m1(v · (encode / scale))`, and
// write the decoded value `e2m1 · scale · decode`. The f32 operations and
// their order are `quant::nvfp4_block`'s; CUDA's twin is `fw_nv_quant`.
// `recipe` 1 / 2: the LongLive 2.0 NVFP4 release's TransformerEngine /
// FourOverSix rounding (`quant::fp4_block`). Helpers: fp4.wgsl.
struct P { blocks: u32, x_off: u32, recipe: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> amax: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let blk = wg_index(wid, nwg) * 256u + lid.x;
    if (blk >= p.blocks) { return; }
    let base = p.x_off + blk * 16u;
    let t_max = amax[0];
    let g = fp4_global(p.recipe, t_max);
    let enc = g.x;
    let dec = g.y;
    var bmax = 0.0;
    for (var j = 0u; j < 16u; j = j + 1u) {
        let v = abs(bf16_round(x[base + j]));
        if (v > bmax || v != v) { bmax = v; }
    }
    if (p.recipe == 0u) {
        let sf = e4m3_val(e4m3_sat(div_rn(bmax, 6.0) * enc));
        var t = 0.0;
        if (sf > 0.0) { t = div_rn(enc, sf); }
        for (var j = 0u; j < 16u; j = j + 1u) {
            let v = bf16_round(x[base + j]);
            var q = 0.0;
            if (sf > 0.0) { q = e2m1_value(v * t); }
            out[blk * 16u + j] = q * sf * dec;
        }
        return;
    }
    var sf = 0.0;
    if (p.recipe == 1u) {
        sf = e4m3_val(e4m3_sat(bmax * (enc * bitcast<f32>(0x3E2AAAABu))));
    } else if (t_max > 0.0) {
        // FourOverSix: the x1.5 scale wins on a strictly smaller error.
        let high = div_rn(bmax, 6.0) * enc;
        let sf4 = e4m3_val(e4m3_sat(high * 1.5));
        let sf6 = e4m3_val(e4m3_sat(high));
        let inv4 = fp4_inv(sf4, dec);
        let inv6 = fp4_inv(sf6, dec);
        var e4 = 0.0;
        var e6 = 0.0;
        for (var j = 0u; j < 16u; j = j + 1u) {
            let v = bf16_round(x[base + j]);
            e4 = fos_err(v, sf4, inv4, t_max, e4);
            e6 = fos_err(v, sf6, inv6, t_max, e6);
        }
        sf = select(sf6, sf4, e4 < e6);
    }
    let inv = fp4_inv(sf, dec);
    for (var j = 0u; j < 16u; j = j + 1u) {
        let v = bf16_round(x[base + j]);
        out[blk * 16u + j] = e2m1_value(v * inv) * sf * dec;
    }
}
