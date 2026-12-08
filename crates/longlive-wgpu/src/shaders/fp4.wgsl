// Shared by the NVFP4 kernels (nv_act.wgsl, kv4_*.wgsl), prepended to each:
// the scalar conversions and the release recipes' f32 steps
// (longlive_core::quant::{fp4_global, fp4_block}), every division correctly
// rounded (`div_rn`), powers of two by bitcast.
const FLT_MAX: f32 = 3.40282347e38;

fn bf16_round(v: f32) -> f32 {
    var u = bitcast<u32>(v);
    let lsb = (u >> 16u) & 1u;
    u = u + 0x7FFFu + lsb;
    return bitcast<f32>(u & 0xFFFF0000u);
}

// a / b correctly rounded (round to nearest even), like Rust's `/` and CUDA's
// __fdiv_rn. WGSL's `/` may be off by 2.5 ulp (NVIDIA's Vulkan driver divides
// through a reciprocal), and one ulp flips an E2M1 code at a rounding
// boundary: h3-rs's W4A4 checks failed at 1.2–3.2e-2 on an RTX PRO 6000 with
// `/`. Long division of the 24-bit significands for positive normal operands
// with a normal quotient; anything else (zero, subnormal, inf, NaN) falls
// back to `/`.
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
    // 25 quotient bits (24 + a guard bit), the remainder as the sticky bit.
    var q = 0u;
    for (var i = 0u; i < 25u; i = i + 1u) {
        q = q << 1u;
        if (r >= mb) { r = r - mb; q = q | 1u; }
        r = r << 1u;
    }
    let guard = q & 1u;
    q = q >> 1u;
    if (guard == 1u && (r != 0u || (q & 1u) == 1u)) { q = q + 1u; }
    if (q == 0x1000000u) { q = 0x800000u; e = e + 1; }
    if (e <= 0 || e >= 255) { return a / b; }
    return bitcast<f32>((u32(e) << 23u) | (q & 0x7FFFFFu));
}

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

// E4M3 byte → f32 (finite codes), the power of two by bitcast.
fn e4m3_val(b: u32) -> f32 {
    let e = (b >> 3u) & 15u;
    let m = b & 7u;
    var v = f32(m) * (1.0 / 512.0);
    if (e != 0u) { v = bitcast<f32>(((e + 120u) << 23u) | (m << 20u)); }
    if ((b & 0x80u) != 0u) { v = -v; }
    return v;
}

// E2M1 value of v: round to nearest even, saturate at ±6 (cvt.rn.satfinite.e2m1x2).
fn e2m1_value(v: f32) -> f32 {
    let a = abs(v);
    var q = 6.0;
    if (a != a || a <= 0.25) { q = 0.0; }
    else if (a < 0.75) { q = 0.5; }
    else if (a <= 1.25) { q = 1.0; }
    else if (a < 1.75) { q = 1.5; }
    else if (a <= 2.5) { q = 2.0; }
    else if (a < 3.5) { q = 3.0; }
    else if (a <= 5.0) { q = 4.0; }
    if (v < 0.0) { q = -q; }
    return q;
}

// E2M1 code (sign in bit 3, a zero code unsigned) of v, rounded as e2m1_value.
fn e2m1_code(v: f32) -> u32 {
    let a = abs(v);
    var m = 7u;
    if (a != a || a <= 0.25) { m = 0u; }
    else if (a < 0.75) { m = 1u; }
    else if (a <= 1.25) { m = 2u; }
    else if (a < 1.75) { m = 3u; }
    else if (a <= 2.5) { m = 4u; }
    else if (a < 3.5) { m = 5u; }
    else if (a <= 5.0) { m = 6u; }
    if (m != 0u && v < 0.0) { m = m | 8u; }
    return m;
}

// E2M1 code -> f32.
fn e2m1_dec(c: u32) -> f32 {
    let m = c & 7u;
    var v = 0.5 * f32(m);
    if (m >= 2u) { v = bitcast<f32>((((m >> 1u) + 126u) << 23u) | ((m & 1u) << 22u)); }
    if ((c & 8u) != 0u) { v = -v; }
    return v;
}

// a / b correctly rounded for any sign of a (b > 0 normal).
fn div_rn_s(a: f32, b: f32) -> f32 {
    let r = div_rn(abs(a), b);
    return select(r, -r, a < 0.0);
}

// (encode, decode) of a tensor maximum under recipe 0 (h3), 1 (TE), 2 (4o6).
fn fp4_global(recipe: u32, t_max: f32) -> vec2<f32> {
    if (recipe == 1u) {
        if (t_max == 0.0 || t_max > FLT_MAX) { return vec2<f32>(1.0, 1.0); }
        let e = min(div_rn(2688.0, t_max), FLT_MAX);
        return vec2<f32>(e, div_rn(1.0, e));
    }
    if (!(t_max > 0.0 && t_max <= FLT_MAX)) { return vec2<f32>(0.0, 0.0); }
    if (recipe == 2u) {
        let e = div_rn(1536.0, t_max);
        return vec2<f32>(e, div_rn(1.0, e));
    }
    return vec2<f32>(div_rn(2688.0, t_max), div_rn(t_max, 2688.0));
}

// min(1 / (scale · decode), FLT_MAX): what the release recipes multiply by.
fn fp4_inv(sf: f32, dec: f32) -> f32 {
    let d = sf * dec;
    if (d == 0.0) { return FLT_MAX; }
    return min(div_rn(1.0, d), FLT_MAX);
}

// FourOverSix's running squared error: one value's `((e2m1 · scale) · amax)
// / 1536 − x` squared into e with one rounding.
fn fos_err(x: f32, sf: f32, inv: f32, t_max: f32, e: f32) -> f32 {
    let d = div_rn_s(e2m1_value(x * inv) * sf * t_max, 1536.0) - x;
    return fma(d, d, e);
}
