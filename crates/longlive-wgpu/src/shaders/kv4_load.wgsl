// fw_kv4_load: rows [row, row + len) of every head of the 4-bit K/V cache
// (longlive_core::quant::Kv4Layout) decoded into dst ([heads, dst_stride,
// d]) at dst_row: quant::kv4_value, `(e2m1 · scale) · (amax · f32(1/1536))`
// rounded to bf16 (the release's kv_dequant_cuda.cu). One thread per code
// word (8 channels).
struct P { heads: u32, d: u32, stride: u32, row: u32, len: u32, dst_row: u32, dst_stride: u32, s_off: u32, a_off: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = wg_index(wid, nwg) * 256u + lid.x;
    let words = p.d / 8u;
    if (t >= p.heads * p.len * words) { return; }
    let c8 = t % words;
    let hr = t / words;
    let i = hr % p.len;
    let h = hr / p.len;
    let ri = h * p.stride + p.row + i;
    let codes = src[ri * words + c8];
    let g = c8 / 2u;
    let sb = (src[p.s_off + ri * (p.d / 64u) + g / 4u] >> (8u * (g % 4u))) & 255u;
    let sf = e4m3_val(sb);
    let gs = bitcast<f32>(src[p.a_off + p.row + i]) * bitcast<f32>(0x3A2AAAABu);
    let o = (h * p.dst_stride + p.dst_row + i) * p.d + c8 * 8u;
    for (var j = 0u; j < 8u; j = j + 1u) {
        dst[o + j] = bf16_round(e2m1_dec((codes >> (4u * j)) & 15u) * sf * gs);
    }
}
