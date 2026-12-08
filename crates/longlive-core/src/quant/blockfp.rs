//! The block-scaled floating-point formats: MXFP8 ([`Mxfp8`], W8A8) and
//! NVFP4 ([`Nvfp4`], W4A4 / W4A16), ported bit for bit from h3-rs's
//! `h3_core::quant` (an op fix found here belongs there too).
//!
//! Each format has a host oracle the kernels are held to: the weight's
//! [`Mxfp8::dequantize`] / [`Nvfp4::dequantize`], and the activation side
//! of a GEMM call, [`Mxfp8::round_rows`] / [`Nvfp4::round_rows`] (bf16 first,
//! as the CUDA device stores it, then the format's rounding and decode). The
//! CPU backend runs exactly those before its f32 GEMM; CUDA runs the FP8 /
//! FP4 tensor cores on sm_100+ and the same rounding in bf16 elsewhere;
//! WebGPU emulates.

// ------------------------------------------------------------------ helpers

/// Worker threads for the load-time quantizers (1 on wasm, which has none).
fn threads() -> usize {
    if cfg!(target_arch = "wasm32") {
        1
    } else {
        std::thread::available_parallelism().map_or(1, |t| t.get())
    }
}

/// `f(i, a_i, b_i)` over the zipped chunks `a.chunks_mut(ac)` /
/// `b.chunks_mut(bc)` (the same count), contiguous runs of chunks per thread.
fn par_chunks2<A: Send, B: Send>(
    a: &mut [A],
    ac: usize,
    b: &mut [B],
    bc: usize,
    f: impl Fn(usize, &mut [A], &mut [B]) + Sync,
) {
    let n = a.len().div_ceil(ac.max(1));
    let per = n.div_ceil(threads()).max(1);
    if per >= n {
        for (i, (x, y)) in a.chunks_mut(ac).zip(b.chunks_mut(bc)).enumerate() {
            f(i, x, y);
        }
        return;
    }
    let f = &f;
    std::thread::scope(|sc| {
        for (t, (ga, gb)) in a
            .chunks_mut(per * ac)
            .zip(b.chunks_mut(per * bc))
            .enumerate()
        {
            sc.spawn(move || {
                for (j, (x, y)) in ga.chunks_mut(ac).zip(gb.chunks_mut(bc)).enumerate() {
                    f(t * per + j, x, y);
                }
            });
        }
    });
}

/// max |x|; a NaN wins (the kernels propagate it too).
fn amax_abs(x: &[f32]) -> f32 {
    x.iter().fold(0.0f32, |a, &v| {
        let v = v.abs();
        if v > a || v.is_nan() { v } else { a }
    })
}

/// f32 → bf16 → f32, round to nearest even (what the CUDA device stores).
pub fn bf16_round(v: f32) -> f32 {
    half::bf16::from_f32(v).to_f32()
}

// ------------------------------------------------------------------ FP8 / FP4 scalars

/// Largest finite E4M3 value.
pub const E4M3_MAX: f32 = 448.0;

/// f32 → E4M3 as `cvt.rn.satfinite.e4m3x2.f32`: round to nearest even,
/// finite values past 448 saturate to ±448, NaN → 0x7F. Twin of the CUDA
/// `mx_e4m3` and the WGSL `e4m3_sat`.
pub fn e4m3_satfinite(x: f32) -> u8 {
    let u = x.to_bits();
    let sign = ((u >> 24) & 0x80) as u8;
    let a = u & 0x7FFF_FFFF;
    if a > 0x7F80_0000 {
        return sign | 0x7F;
    }
    if a >= 0x43E0_0000 {
        return sign | 0x7E;
    }
    if a < 0x3C80_0000 {
        // Below 2^-6: subnormal codes with quantum 2^-9; the product is exact.
        let m = (f32::from_bits(a) * 512.0).round_ties_even() as u32;
        return sign | m as u8;
    }
    let mut e = (a >> 23) as i32 - 127;
    let mut m = (a >> 20) & 7;
    let rem = a & 0xF_FFFF;
    if rem > 0x8_0000 || (rem == 0x8_0000 && (m & 1) == 1) {
        m += 1;
        if m == 8 {
            m = 0;
            e += 1;
        }
    }
    sign | (((e + 7) as u32) << 3) as u8 | m as u8
}

/// E4M3 (fn variant: no infinities, 0x7F / 0xFF are NaN) → f32.
pub fn e4m3_decode(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((b >> 3) & 0xF);
    let m = f32::from(b & 7);
    if e == 15 && (b & 7) == 7 {
        return f32::NAN;
    }
    if e == 0 {
        return sign * m / 512.0;
    }
    sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
}

/// FP4 E2M1 values by code (sign bit 3).
pub const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Largest finite E2M1 value.
pub const E2M1_MAX: f32 = 6.0;

/// f32 → E2M1 code (sign in bit 3), round to nearest even, saturating at
/// ±6, as `cvt.rn.satfinite.e2m1x2.f32`; NaN → 0. Twin of the CUDA
/// `nv_e2m1` and the WGSL `e2m1_value`.
pub fn e2m1_code(v: f32) -> u8 {
    let a = v.abs();
    let m = if a.is_nan() || a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    if m != 0 && v.is_sign_negative() {
        m | 8
    } else {
        m
    }
}

// ------------------------------------------------------------------ MXFP8

/// Values per MX scale (OCP microscaling block).
pub const MX_BLOCK: usize = 32;

/// The E8M0 block exponent for a 32-value block with maximum magnitude
/// `amax`: the smallest power of two that keeps `amax` within 448 after
/// scaling. Returns the biased byte and `2^-exponent`.
pub fn mx_e8m0(amax: f32) -> (u8, f32) {
    let bits = amax.to_bits() as i32;
    let e0 = ((bits >> 23) & 0xFF) - 135;
    let threshold = f32::from_bits((((e0 + 135) << 23) | 0x60_0000) as u32);
    let mut e = e0 + i32::from(amax > threshold);
    e = e.max(-127);
    let inv = f32::from_bits(((127 - e) << 23) as u32);
    ((e + 127) as u8, inv)
}

/// Position of the scale of `(row, group)` in cuBLASLt's `VEC32_UE8M0`
/// layout (torch `SWIZZLE_32_4_4`; NVFP4's `VEC16_UE4M3` is the same over
/// 16-column groups): tiles of 128 rows × 4 groups, each 512 bytes, 32 × 4 ×
/// 4 inside.
pub fn mx_scale_offset(row: usize, group: usize, column_blocks: usize) -> usize {
    let tile = (row / 128) * column_blocks + group / 4;
    tile * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + group % 4
}

/// Scale bytes of a `[rows, k]` operand: rows padded to 128, groups to 4.
pub fn mx_scale_len(rows: usize, k: usize) -> usize {
    rows.div_ceil(128) * 128 * (k / MX_BLOCK).div_ceil(4) * 4
}

/// A `[rows, cols]` matrix as E4M3 codes with one E8M0 scale per 32 columns,
/// the scales in the `VEC32_UE8M0` swizzle so cuBLASLt uses them as they
/// are. Activations get the same treatment per GEMM ([`Mxfp8::round_rows`]
/// is the host form of that step).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mxfp8 {
    /// `[rows, cols]` E4M3 bytes.
    pub codes: Vec<u8>,
    /// [`mx_scale_len`] swizzled E8M0 bytes.
    pub scales: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
}

impl Mxfp8 {
    /// Quantize `data` (`cols % 32 == 0`); one task per 128-row scale tile.
    pub fn quantize(data: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols);
        assert!(
            cols.is_multiple_of(MX_BLOCK),
            "MXFP8 needs cols % 32 == 0, got {cols}"
        );
        let cb = (cols / MX_BLOCK).div_ceil(4);
        let mut codes = vec![0u8; rows * cols];
        let mut scales = vec![0u8; mx_scale_len(rows, cols)];
        if rows > 0 {
            par_chunks2(
                &mut codes,
                128 * cols,
                &mut scales,
                cb * 512,
                |t, cq, sq| {
                    for r in 0..cq.len() / cols {
                        let row = t * 128 + r;
                        for g in 0..cols / MX_BLOCK {
                            let blk = &data[row * cols + g * MX_BLOCK..][..MX_BLOCK];
                            let (byte, inv) = mx_e8m0(amax_abs(blk));
                            sq[mx_scale_offset(r, g, cb)] = byte;
                            for (j, &v) in blk.iter().enumerate() {
                                cq[r * cols + g * MX_BLOCK + j] = e4m3_satfinite(v * inv);
                            }
                        }
                    }
                },
            );
        }
        Self {
            codes,
            scales,
            rows,
            cols,
        }
    }

    /// From stored codes `[rows, cols]` and swizzled scales ([`mx_scale_len`] bytes).
    pub fn from_stored(codes: Vec<u8>, scales: Vec<u8>, rows: usize, cols: usize) -> Self {
        assert_eq!(codes.len(), rows * cols);
        assert_eq!(scales.len(), mx_scale_len(rows, cols));
        Self {
            codes,
            scales,
            rows,
            cols,
        }
    }

    /// Stack matrices with the same columns by rows (fused QKV): the scale
    /// tiles are re-laid for the combined row count.
    pub fn concat(parts: Vec<Mxfp8>) -> Self {
        let cols = parts[0].cols;
        let rows: usize = parts.iter().map(|p| p.rows).sum();
        let cb = (cols / MX_BLOCK).div_ceil(4);
        let mut codes = Vec::with_capacity(rows * cols);
        let mut scales = vec![0u8; mx_scale_len(rows, cols)];
        let mut r0 = 0;
        for p in &parts {
            assert_eq!(p.cols, cols);
            codes.extend_from_slice(&p.codes);
            for r in 0..p.rows {
                for g in 0..cols / MX_BLOCK {
                    scales[mx_scale_offset(r0 + r, g, cb)] = p.scales[mx_scale_offset(r, g, cb)];
                }
            }
            r0 += p.rows;
        }
        Self {
            codes,
            scales,
            rows,
            cols,
        }
    }

    /// The E8M0 byte of `(row, group)`.
    pub fn scale_byte(&self, row: usize, group: usize) -> u8 {
        let cb = (self.cols / MX_BLOCK).div_ceil(4);
        self.scales[mx_scale_offset(row, group, cb)]
    }

    pub fn scale_of(&self, row: usize, group: usize) -> f32 {
        2f32.powi(i32::from(self.scale_byte(row, group)) - 127)
    }

    /// The scales row-major, `[rows, cols / 32]`: what the WebGPU backend
    /// uploads (its GEMM indexes them by `element / 32`).
    pub fn scales_row_major(&self) -> Vec<u8> {
        let groups = self.cols / MX_BLOCK;
        let mut out = Vec::with_capacity(self.rows * groups);
        for r in 0..self.rows {
            for g in 0..groups {
                out.push(self.scale_byte(r, g));
            }
        }
        out
    }

    pub fn dequantize(&self) -> Vec<f32> {
        (0..self.rows * self.cols)
            .map(|i| {
                let (r, c) = (i / self.cols, i % self.cols);
                e4m3_decode(self.codes[i]) * self.scale_of(r, c / MX_BLOCK)
            })
            .collect()
    }

    /// Device bytes (codes + scales).
    pub fn bytes(&self) -> usize {
        self.codes.len() + self.scales.len()
    }

    /// The activation side of W8A8: every 32-column block of every row of `x`
    /// (`[rows, k]`, `k % 32 == 0`) rounded to bf16 (the device's storage),
    /// quantized to E4M3 with its E8M0 block scale and decoded again. The CPU
    /// reference feeds this to the f32 GEMM; the GPU paths produce the same
    /// codes and scales for the FP8 tensor cores (or the same decoded values).
    pub fn round_rows(x: &[f32], k: usize) -> Vec<f32> {
        assert!(k.is_multiple_of(MX_BLOCK) && x.len().is_multiple_of(k));
        let mut out = Vec::with_capacity(x.len());
        for blk in x.chunks_exact(MX_BLOCK) {
            let b: Vec<f32> = blk.iter().map(|&v| bf16_round(v)).collect();
            let (byte, inv) = mx_e8m0(amax_abs(&b));
            let s = 2f32.powi(i32::from(byte) - 127);
            out.extend(b.iter().map(|&v| e4m3_decode(e4m3_satfinite(v * inv)) * s));
        }
        out
    }
}

// ------------------------------------------------------------------ NVFP4

/// NVFP4 block scaling: 16 columns share one E4M3 scale.
pub const NVFP4_GROUP: usize = 16;

/// The NVFP4 recipe's per-tensor scales from the tensor maximum:
/// `(encode, decode)` = `(2688 / amax, amax / 2688)` (2688 = 6 · 448), both
/// 0 for an all-zero tensor.
pub fn nvfp4_global(amax: f32) -> (f32, f32) {
    if amax > 0.0 && amax.is_finite() {
        (2688.0 / amax, amax / 2688.0)
    } else {
        (0.0, 0.0)
    }
}

/// One 16-value block under the NVFP4 recipe: its E4M3 scale byte
/// (`e4m3(amax_b / 6 · encode)`) and codes (`e2m1(x · (encode / scale))`).
/// Every kernel computes these with the same f32 operations in this order
/// (correctly rounded divisions: `__fdiv_rn` on CUDA, `div_rn` in WGSL).
pub fn nvfp4_block(b: &[f32], encode: f32) -> (u8, [u8; NVFP4_GROUP]) {
    let mut codes = [0u8; NVFP4_GROUP];
    let amax = amax_abs(b);
    let s = e4m3_satfinite(amax / 6.0 * encode);
    let sf = e4m3_decode(s);
    if sf > 0.0 {
        let t = encode / sf;
        for (c, &v) in codes.iter_mut().zip(b) {
            *c = e2m1_code(v * t);
        }
    }
    (s, codes)
}

/// Scale bytes of a `[rows, k]` NVFP4 operand in cuBLASLt's `VEC16_UE4M3`
/// layout: rows padded to 128, 16-column groups to 4.
pub fn nvfp4_scale_len(rows: usize, k: usize) -> usize {
    rows.div_ceil(128) * 128 * (k / NVFP4_GROUP).div_ceil(4) * 4
}

/// A `[rows, cols]` matrix as NVFP4: one E2M1 code per weight, an E4M3 scale
/// per 16 columns, one f32 `alpha` per tensor: `w = code · e4m3(scale) ·
/// alpha`. Made here by [`Nvfp4::quantize`]; the stored forms NVIDIA's tools
/// write (ModelOpt's row-major scales, the 128×4 swizzle) load through
/// [`Nvfp4::from_unswizzled`] / [`Nvfp4::from_stored`].
#[derive(Debug, Clone)]
pub struct Nvfp4 {
    /// Two codes per byte, `[rows, cols / 2]`: column `2i` in the low nibble
    /// (FlashInfer / ModelOpt / torchao, `first_high == false`) or in the
    /// high nibble (ComfyUI, `first_high == true`).
    pub packed: Vec<u8>,
    /// Row-major `[rows, cols / 16]` E4M3 bytes (unswizzled).
    pub scales: Vec<u8>,
    pub alpha: f32,
    pub rows: usize,
    pub cols: usize,
    pub first_high: bool,
    /// W4A4: the activations go through NVFP4 too ([`Nvfp4::round_rows`]),
    /// FP4 tensor cores on sm_100+; false keeps them in the backend's
    /// precision (W4A16, the weights expanded per GEMM).
    pub act4: bool,
    /// How the activations are rounded under W4A4 ([`Nvfp4::round_rows_with`]).
    pub recipe: Fp4Recipe,
    /// Per-part tensor scales of a stacked matrix (a fused q / k / v whose
    /// parts were quantized each with its own maximum, as the LongLive 2.0
    /// NVFP4 release does): `(first row, alpha)` in row order, the first at
    /// row 0. Empty: `alpha` for every row.
    pub row_alpha: Vec<(usize, f32)>,
}

impl Nvfp4 {
    /// Quantize an f32 `[rows, cols]` weight (`cols % 16 == 0`): one tensor
    /// scale from its maximum ([`nvfp4_global`]), an E4M3 scale and E2M1
    /// codes per 16 columns ([`nvfp4_block`]), the recipe the activation
    /// side uses ([`Nvfp4::round_rows`]). Even column in the low nibble.
    pub fn quantize(w: &[f32], rows: usize, cols: usize, act4: bool) -> Self {
        assert!(
            cols.is_multiple_of(NVFP4_GROUP) && w.len() == rows * cols,
            "NVFP4 needs cols % 16 == 0, got {cols}"
        );
        let (enc, dec) = nvfp4_global(amax_abs(w));
        let groups = cols / NVFP4_GROUP;
        let mut packed = vec![0u8; rows * cols / 2];
        let mut scales = vec![0u8; rows * groups];
        if rows > 0 {
            par_chunks2(&mut packed, cols / 2, &mut scales, groups, |r, pr, sr| {
                let row = &w[r * cols..(r + 1) * cols];
                for (g, blk) in row.chunks_exact(NVFP4_GROUP).enumerate() {
                    let (s, codes) = nvfp4_block(blk, enc);
                    sr[g] = s;
                    for i in 0..NVFP4_GROUP / 2 {
                        pr[g * NVFP4_GROUP / 2 + i] = codes[2 * i] | (codes[2 * i + 1] << 4);
                    }
                }
            });
        }
        Self {
            packed,
            scales,
            alpha: dec,
            rows,
            cols,
            first_high: false,
            act4,
            recipe: Fp4Recipe::H3,
            row_alpha: Vec::new(),
        }
    }

    /// Undo NVIDIA's 128×4 block-scale swizzle (torchao `to_blocked`,
    /// FlashInfer, ComfyUI's `TensorCoreNVFP4Layout`): the stored tensor is
    /// `[rows padded to 128, groups padded to 4]` viewed as `(rows/128, 4, 32,
    /// groups/4, 4)` and permuted to `(0, 3, 2, 1, 4)`. Returns the row-major
    /// scales.
    pub fn unswizzle_scales(swizzled: &[u8], rows: usize, groups: usize) -> Vec<u8> {
        let rp = rows.div_ceil(128) * 128;
        let gp = groups.div_ceil(4) * 4;
        assert_eq!(
            swizzled.len(),
            rp * gp,
            "swizzled scale tensor is {} bytes, expected {}",
            swizzled.len(),
            rp * gp
        );
        let nc = gp / 4;
        let mut out = vec![0u8; rows * groups];
        for r in 0..rows {
            let (i0, rem) = (r / 128, r % 128);
            let (i3, i2) = (rem / 32, rem % 32);
            for g in 0..groups {
                let (i1, i4) = (g / 4, g % 4);
                out[r * groups + g] = swizzled[Self::swizzled_index(i0, i1, i2, i3, i4, nc)];
            }
        }
        out
    }

    /// Where the scale of logical row `i0·128 + i3·32 + i2`, group `i1·4 + i4`
    /// sits in the blocked tensor (`nc` = padded groups / 4).
    pub fn swizzled_index(
        i0: usize,
        i1: usize,
        i2: usize,
        i3: usize,
        i4: usize,
        nc: usize,
    ) -> usize {
        (((i0 * nc + i1) * 32 + i2) * 4 + i3) * 4 + i4
    }

    /// From swizzled scales ([`Nvfp4::unswizzle_scales`]).
    pub fn from_stored(
        packed: &[u8],
        swizzled_scales: &[u8],
        alpha: f32,
        rows: usize,
        cols: usize,
        first_high: bool,
    ) -> Self {
        let scales = Self::unswizzle_scales(swizzled_scales, rows, cols / NVFP4_GROUP);
        Self::from_unswizzled(packed, &scales, alpha, rows, cols, first_high)
    }

    /// From row-major (unswizzled) E4M3 scales `[rows, cols / 16]`: the
    /// Diffusers / NVIDIA ModelOpt NVFP4 layout (`{key}.weight` U8 codes +
    /// `{key}.weight_scale` F8_E4M3 + `{key}.weight_scale_2` F32 alpha).
    pub fn from_unswizzled(
        packed: &[u8],
        scales: &[u8],
        alpha: f32,
        rows: usize,
        cols: usize,
        first_high: bool,
    ) -> Self {
        assert_eq!(packed.len(), rows * cols / 2);
        assert_eq!(cols % NVFP4_GROUP, 0);
        assert_eq!(scales.len(), rows * (cols / NVFP4_GROUP));
        Self {
            packed: packed.to_vec(),
            scales: scales.to_vec(),
            alpha,
            rows,
            cols,
            first_high,
            act4: false,
            recipe: Fp4Recipe::H3,
            row_alpha: Vec::new(),
        }
    }

    pub fn code(&self, r: usize, c: usize) -> u8 {
        let b = self.packed[(r * self.cols + c) / 2];
        if c.is_multiple_of(2) != self.first_high {
            b & 15
        } else {
            b >> 4
        }
    }

    /// Rows `[start, end)` as their own matrix (a part of a fused QKV).
    pub fn rows(&self, start: usize, end: usize) -> Self {
        let groups = self.cols / NVFP4_GROUP;
        let parts: Vec<(usize, f32)> = self
            .alpha_parts()
            .into_iter()
            .filter(|&(s, e, _)| s < end && e > start)
            .map(|(s, _, a)| (s.max(start) - start, a))
            .collect();
        let alpha = parts.first().map_or(self.alpha, |p| p.1);
        Self {
            packed: self.packed[start * self.cols / 2..end * self.cols / 2].to_vec(),
            scales: self.scales[start * groups..end * groups].to_vec(),
            alpha,
            rows: end - start,
            cols: self.cols,
            first_high: self.first_high,
            act4: self.act4,
            recipe: self.recipe,
            row_alpha: if parts.len() > 1 { parts } else { Vec::new() },
        }
    }

    /// `(start, end, alpha)` row ranges covering every row, one per part
    /// (one range when the matrix has a single tensor scale).
    pub fn alpha_parts(&self) -> Vec<(usize, usize, f32)> {
        if self.row_alpha.is_empty() {
            return vec![(0, self.rows, self.alpha)];
        }
        let mut out = Vec::with_capacity(self.row_alpha.len());
        for (i, &(s, a)) in self.row_alpha.iter().enumerate() {
            let e = self.row_alpha.get(i + 1).map_or(self.rows, |p| p.0);
            out.push((s, e, a));
        }
        out
    }

    /// The tensor scale of row `r`.
    pub fn alpha_of(&self, r: usize) -> f32 {
        self.row_alpha
            .iter()
            .rev()
            .find(|p| p.0 <= r)
            .map_or(self.alpha, |p| p.1)
    }

    pub fn dequantize(&self) -> Vec<f32> {
        let groups = self.cols / NVFP4_GROUP;
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            let alpha = self.alpha_of(r);
            for c in 0..self.cols {
                let s = e4m3_decode(self.scales[r * groups + c / NVFP4_GROUP]);
                out.push(E2M1[self.code(r, c) as usize] * s * alpha);
            }
        }
        out
    }

    /// Stack by rows (fused QKV / KV). Parts with different tensor scales
    /// keep each its own ([`Nvfp4::row_alpha`]). `None` when the column
    /// counts, nibble orders or activation recipes differ.
    pub fn concat(parts: Vec<Nvfp4>) -> Option<Self> {
        let mut it = parts.into_iter();
        let mut a = it.next()?;
        let mut segs: Vec<(usize, f32)> = a.alpha_parts().iter().map(|p| (p.0, p.2)).collect();
        for b in it {
            if a.cols != b.cols
                || a.first_high != b.first_high
                || a.act4 != b.act4
                || a.recipe != b.recipe
            {
                return None;
            }
            segs.extend(b.alpha_parts().iter().map(|p| (a.rows + p.0, p.2)));
            a.packed.extend(b.packed);
            a.scales.extend(b.scales);
            a.rows += b.rows;
        }
        segs.dedup_by(|b, a| a.1 == b.1);
        a.alpha = segs[0].1;
        a.row_alpha = if segs.len() > 1 { segs } else { Vec::new() };
        Some(a)
    }

    /// Device bytes (codes + scales).
    pub fn bytes(&self) -> usize {
        self.packed.len() + self.scales.len()
    }

    /// The activation side of W4A4: `x` (`[rows, k]`, `k % 16 == 0`, the
    /// whole GEMM call) rounded to bf16, then to NVFP4 with one tensor scale
    /// from its maximum ([`nvfp4_global`]) and one E4M3 scale per 16 values
    /// ([`nvfp4_block`]), and decoded again: `e2m1 · e4m3 · decode`. The CPU
    /// reference feeds this to the f32 GEMM; CUDA feeds the codes to the FP4
    /// tensor cores with `decode · alpha` as the GEMM's alpha.
    pub fn round_rows(x: &[f32], k: usize) -> Vec<f32> {
        assert!(k.is_multiple_of(NVFP4_GROUP) && x.len().is_multiple_of(k));
        let b: Vec<f32> = x.iter().map(|&v| bf16_round(v)).collect();
        let (enc, dec) = nvfp4_global(amax_abs(&b));
        let mut out = Vec::with_capacity(b.len());
        for blk in b.chunks_exact(NVFP4_GROUP) {
            let (s, codes) = nvfp4_block(blk, enc);
            let sf = e4m3_decode(s);
            out.extend(codes.iter().map(|&c| E2M1[c as usize] * sf * dec));
        }
        out
    }

    /// The weight for cuBLASLt's FP4 GEMM: codes two per byte with the even
    /// column in the low nibble, and the E4M3 scales in the `VEC16_UE4M3`
    /// tile layout ([`mx_scale_offset`] over 16-column groups, rows padded to
    /// 128, groups to 4).
    pub fn cublas_layout(&self) -> (Vec<u8>, Vec<u8>) {
        let packed: Vec<u8> = if self.first_high {
            // Each byte holds the pair with the even column high: swap nibbles.
            self.packed.iter().map(|b| b.rotate_left(4)).collect()
        } else {
            self.packed.clone()
        };
        let groups = self.cols / NVFP4_GROUP;
        let cb = groups.div_ceil(4);
        let mut scales = vec![0u8; nvfp4_scale_len(self.rows, self.cols)];
        for r in 0..self.rows {
            for g in 0..groups {
                scales[mx_scale_offset(r, g, cb)] = self.scales[r * groups + g];
            }
        }
        (packed, scales)
    }
}

// ------------------------------------------------------------------ NVFP4 release recipes

/// How a tensor becomes NVFP4: its tensor scale from the maximum and each
/// 16-value block's E4M3 scale and E2M1 codes. Every recipe stores the same
/// format (E2M1 codes, E4M3 scales per 16, an f32 tensor scale) and feeds
/// cuBLASLt's block-scaled FP4 GEMM unchanged; they differ in the rounding.
/// `docs/design.md` "LongLive 2.0 NVFP4" has the sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fp4Recipe {
    /// h3-rs's: encode `2688 / amax`, scale `e4m3(amax_b / 6 · encode)`,
    /// codes `e2m1(x · (encode / scale))` ([`nvfp4_block`]).
    #[default]
    H3,
    /// TransformerEngine's `NVFP4BlockScaling` as the LongLive 2.0 NVFP4
    /// release runs it (1×16 weight blocks, no Hadamard transform, round to
    /// nearest, the static-6 rule): `S_enc = min(2688 / amax, FLT_MAX)` (1
    /// for a zero maximum), `S_dec = f32(1 / f64(S_enc))`, scale
    /// `e4m3(amax_b · (S_enc · f32(1/6)))`, codes `e2m1(x · min(1 / (scale ·
    /// S_dec), FLT_MAX))` (TE 61ba2b3 `core_nvfp4.cuh`).
    Te,
    /// FourOverSix's 4/6 rule with the MSE criterion (fouroversix's CUDA
    /// `Fp4ArrayQuant`, the release's `model_4o6.pt` and its K/V cache):
    /// encode `1536 / amax` (E4M3 headroom 256), two candidate scales per
    /// block, `e4m3(s)` and `e4m3(1.5 · s)` with `s = amax_b / 6 · encode`,
    /// each with codes `e2m1(x · min(1 / (decode · scale), FLT_MAX))`; the
    /// ×1.5 one wins when its squared error (`((e2m1 · scale) · amax) /
    /// 1536` against x, an FMA per value in order) is strictly smaller.
    FourOverSix,
}

impl Fp4Recipe {
    /// The kernels' recipe argument.
    pub fn id(self) -> u32 {
        match self {
            Self::H3 => 0,
            Self::Te => 1,
            Self::FourOverSix => 2,
        }
    }
}

/// `(encode, decode)` of a tensor with maximum `amax` under `recipe`. The
/// decode is the tensor scale a weight stores (`alpha`) and the factor an
/// activation's decoded values carry.
pub fn fp4_global(recipe: Fp4Recipe, amax: f32) -> (f32, f32) {
    match recipe {
        Fp4Recipe::H3 => nvfp4_global(amax),
        Fp4Recipe::Te => {
            let enc = (2688.0f32 / amax).min(f32::MAX);
            if amax == 0.0 || enc == 0.0 || enc.is_nan() {
                (1.0, 1.0)
            } else {
                // `1.0 / S_enc` in double, then f32: equal to the correctly
                // rounded f32 reciprocal (53 ≥ 2·24 + 2), which the kernels
                // compute (`__fdiv_rn`, `div_rn`).
                (enc, (1.0f64 / f64::from(enc)) as f32)
            }
        }
        Fp4Recipe::FourOverSix => {
            if amax > 0.0 && amax.is_finite() {
                let enc = 1536.0f32 / amax;
                (enc, (1.0f64 / f64::from(enc)) as f32)
            } else {
                (0.0, 0.0)
            }
        }
    }
}

/// One 16-value block of `b` (bf16 values) under `recipe`, given the
/// tensor's maximum and [`fp4_global`]: its E4M3 scale byte and codes.
pub fn fp4_block(
    recipe: Fp4Recipe,
    b: &[f32],
    amax: f32,
    enc: f32,
    dec: f32,
) -> (u8, [u8; NVFP4_GROUP]) {
    let bmax = amax_abs(b);
    let mut codes = [0u8; NVFP4_GROUP];
    // `min(1 / (scale · decode), FLT_MAX)`: a zero scale gives FLT_MAX.
    let quant = |sf: f32, codes: &mut [u8; NVFP4_GROUP]| {
        let inv = (1.0f32 / (sf * dec)).min(f32::MAX);
        for (c, &v) in codes.iter_mut().zip(b) {
            *c = e2m1_code(v * inv);
        }
    };
    match recipe {
        Fp4Recipe::H3 => nvfp4_block(b, enc),
        Fp4Recipe::Te => {
            const RCP6: f32 = 1.0 / 6.0;
            let s = e4m3_satfinite(bmax * (enc * RCP6));
            quant(e4m3_decode(s), &mut codes);
            (s, codes)
        }
        Fp4Recipe::FourOverSix => {
            if amax.is_nan() || amax <= 0.0 {
                // The kernel returns before writing: zero codes and scales.
                return (0, codes);
            }
            let high = bmax / 6.0 * enc;
            // `high * 1.5` in double is exact; its f32 is the f32 product.
            let s4 = e4m3_satfinite((f64::from(high) * 1.5) as f32);
            let s6 = e4m3_satfinite(high);
            let err = |s: u8, codes: &mut [u8; NVFP4_GROUP]| {
                let sf = e4m3_decode(s);
                quant(sf, codes);
                let mut e = 0.0f32;
                for (&c, &x) in codes.iter().zip(b) {
                    let d = E2M1[c as usize] * sf * amax / 1536.0 - x;
                    e = d.mul_add(d, e);
                }
                e
            };
            let mut c6 = [0u8; NVFP4_GROUP];
            let (e4, e6) = (err(s4, &mut codes), err(s6, &mut c6));
            if e4 < e6 { (s4, codes) } else { (s6, c6) }
        }
    }
}

/// `e2m1 · scale · decode` for a decoded value (the activation side's
/// output and [`Nvfp4::dequantize`]'s order).
fn fp4_value(code: u8, sf: f32, dec: f32) -> f32 {
    E2M1[code as usize] * sf * dec
}

impl Nvfp4 {
    /// Quantize an f32 `[rows, cols]` weight under `recipe`. The release
    /// recipes ([`Fp4Recipe::Te`], [`Fp4Recipe::FourOverSix`]) round the
    /// weight to bf16 first, as the released parameters are; the tensor
    /// scale is the matrix's own (quantize a fused matrix part by part and
    /// [`Nvfp4::concat`] the parts to keep one per `nn.Linear`).
    pub fn quantize_with(
        w: &[f32],
        rows: usize,
        cols: usize,
        act4: bool,
        recipe: Fp4Recipe,
    ) -> Self {
        if recipe == Fp4Recipe::H3 {
            return Self::quantize(w, rows, cols, act4);
        }
        assert!(
            cols.is_multiple_of(NVFP4_GROUP) && w.len() == rows * cols,
            "NVFP4 needs cols % 16 == 0, got {cols}"
        );
        let wb: Vec<f32> = w.iter().map(|&v| bf16_round(v)).collect();
        let amax = amax_abs(&wb);
        let (enc, dec) = fp4_global(recipe, amax);
        let groups = cols / NVFP4_GROUP;
        let mut packed = vec![0u8; rows * cols / 2];
        let mut scales = vec![0u8; rows * groups];
        if rows > 0 {
            par_chunks2(&mut packed, cols / 2, &mut scales, groups, |r, pr, sr| {
                let row = &wb[r * cols..(r + 1) * cols];
                for (g, blk) in row.chunks_exact(NVFP4_GROUP).enumerate() {
                    let (s, codes) = fp4_block(recipe, blk, amax, enc, dec);
                    sr[g] = s;
                    for i in 0..NVFP4_GROUP / 2 {
                        pr[g * NVFP4_GROUP / 2 + i] = codes[2 * i] | (codes[2 * i + 1] << 4);
                    }
                }
            });
        }
        Self {
            packed,
            scales,
            alpha: dec,
            rows,
            cols,
            first_high: false,
            act4,
            recipe,
            row_alpha: Vec::new(),
        }
    }

    /// A FourOverSix `QuantizedTensor` as `save_merged_nvfp4_generator.py`
    /// writes it (`quantized_weight_values` U8 `[rows_p, cols_p / 2]`, even
    /// column low; `quantized_weight_scale_factors` E4M3 in torchao's
    /// `to_blocked` order over the padded matrix; `quantized_weight_amax`;
    /// `quantized_weight_metadata` = original then padded shape), cropped
    /// to the original shape. The tensor scale is [`fp4_global`]'s decode
    /// of the stored maximum; the activations use `recipe` under W4A4.
    pub fn from_fouroversix(
        packed: &[u8],
        blocked_scales: &[u8],
        amax: f32,
        (rows, cols): (usize, usize),
        (rows_p, cols_p): (usize, usize),
        recipe: Fp4Recipe,
    ) -> Self {
        assert!(rows <= rows_p && cols <= cols_p && cols.is_multiple_of(NVFP4_GROUP));
        assert_eq!(packed.len(), rows_p * cols_p / 2, "4o6 values bytes");
        let scales_p = Self::unswizzle_scales(blocked_scales, rows_p, cols_p / NVFP4_GROUP);
        let (gp, g) = (cols_p / NVFP4_GROUP, cols / NVFP4_GROUP);
        let mut codes = Vec::with_capacity(rows * cols / 2);
        let mut scales = Vec::with_capacity(rows * g);
        for r in 0..rows {
            codes.extend_from_slice(&packed[r * cols_p / 2..][..cols / 2]);
            scales.extend_from_slice(&scales_p[r * gp..][..g]);
        }
        let (_, dec) = fp4_global(Fp4Recipe::FourOverSix, amax);
        Self {
            recipe,
            act4: true,
            ..Self::from_unswizzled(&codes, &scales, dec, rows, cols, false)
        }
    }

    /// The activation side of W4A4 under `recipe` ([`Nvfp4::round_rows`]
    /// for [`Fp4Recipe::H3`]): bf16 first, one tensor maximum over the whole
    /// call, then [`fp4_block`] per 16 values, decoded as `e2m1 · scale ·
    /// decode`.
    pub fn round_rows_with(x: &[f32], k: usize, recipe: Fp4Recipe) -> Vec<f32> {
        if recipe == Fp4Recipe::H3 {
            return Self::round_rows(x, k);
        }
        assert!(k.is_multiple_of(NVFP4_GROUP) && x.len().is_multiple_of(k));
        let b: Vec<f32> = x.iter().map(|&v| bf16_round(v)).collect();
        let amax = amax_abs(&b);
        let (enc, dec) = fp4_global(recipe, amax);
        let mut out = Vec::with_capacity(b.len());
        for blk in b.chunks_exact(NVFP4_GROUP) {
            let (s, codes) = fp4_block(recipe, blk, amax, enc, dec);
            let sf = e4m3_decode(s);
            out.extend(codes.iter().map(|&c| fp4_value(c, sf, dec)));
        }
        out
    }
}

// ------------------------------------------------------------------ 4-bit K/V cache

/// `f32(1 / 1536)`: the release's K/V dequant multiplies the stored maximum
/// by it (`kv_dequant_cuda.cu`'s `inv_global_scale_denom`).
pub const KV4_INV_DENOM: f32 = (1.0f64 / 1536.0) as f32;

/// 32-bit words of one 4-bit K/V cache buffer of `heads × stride` rows of
/// `d` channels ([`Kv4Layout`]).
pub fn kv4_words(heads: usize, stride: usize, d: usize) -> usize {
    Kv4Layout { heads, stride, d }.words()
}

/// Where a 4-bit K/V cache keeps its codes, scales and maxima in one buffer
/// of 32-bit words (the backends' `kv4_store` / `kv4_load`): per row (head
/// `h`, cache row `r`, `i = h · stride + r`) `d / 8` words of E2M1 codes
/// (column `c` at bits `4 · (c % 8)` of word `c / 8`), then all rows' E4M3
/// scales `d / 64` words each (group `g` at byte `g % 4` of word `g / 4`),
/// then one f32 maximum per cache row (shared by every head). `d % 64 == 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kv4Layout {
    pub heads: usize,
    pub stride: usize,
    pub d: usize,
}

impl Kv4Layout {
    pub fn codes(&self) -> usize {
        self.heads * self.stride * self.d / 8
    }
    pub fn scales(&self) -> usize {
        self.heads * self.stride * self.d / 64
    }
    pub fn words(&self) -> usize {
        self.codes() + self.scales() + self.stride
    }
}

/// The release's K/V cache block quantizer on the host: `x` (`[rows, d]`,
/// any row order, already bf16 values) through [`Fp4Recipe::FourOverSix`]
/// with one maximum over the whole block. Returns `(codes, scales, amax)`:
/// one code per value (row-major), one scale byte per 16 values.
pub fn kv4_quantize(x: &[f32], d: usize) -> (Vec<u8>, Vec<u8>, f32) {
    assert!(d.is_multiple_of(NVFP4_GROUP) && x.len().is_multiple_of(d));
    let amax = amax_abs(x);
    let (enc, dec) = fp4_global(Fp4Recipe::FourOverSix, amax);
    let mut codes = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len() / NVFP4_GROUP);
    for blk in x.chunks_exact(NVFP4_GROUP) {
        let (s, c) = fp4_block(Fp4Recipe::FourOverSix, blk, amax, enc, dec);
        scales.push(s);
        codes.extend_from_slice(&c);
    }
    (codes, scales, amax)
}

/// The release's K/V dequant of one value (`kv_dequant_cuda.cu`): `(e2m1 ·
/// scale) · (amax · f32(1/1536))`, rounded to bf16.
pub fn kv4_value(code: u8, scale: u8, amax: f32) -> f32 {
    bf16_round(E2M1[code as usize] * e4m3_decode(scale) * (amax * KV4_INV_DENOM))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::WeightQuant;

    #[test]
    fn e2m1_rounds_to_nearest_even_and_saturates() {
        let cases = [
            (0.0, 0.0),
            (0.25, 0.0),
            (0.26, 0.5),
            (0.75, 1.0),
            (1.25, 1.0),
            (1.3, 1.5),
            (1.75, 2.0),
            (2.5, 2.0),
            (2.6, 3.0),
            (3.5, 4.0),
            (5.0, 4.0),
            (5.1, 6.0),
            (100.0, 6.0),
            (-0.75, -1.0),
            (-5.1, -6.0),
            (-0.1, 0.0),
        ];
        for (v, want) in cases {
            assert_eq!(E2M1[e2m1_code(v) as usize], want, "{v}");
        }
        assert_eq!(e2m1_code(-0.1), 0, "a zero code carries no sign");
        assert_eq!(e2m1_code(f32::NAN), 0);
    }

    #[test]
    fn e4m3_and_e2m1_decode() {
        assert_eq!(e4m3_decode(0x38), 1.0);
        assert_eq!(e4m3_decode(0x40), 2.0);
        assert_eq!(e4m3_decode(0xC0), -2.0);
        assert_eq!(e4m3_decode(0x7E), 448.0);
        assert_eq!(e4m3_decode(0x01), 2f32.powi(-9));
        assert!(e4m3_decode(0x7F).is_nan());
        assert_eq!(E2M1[7], 6.0);
        assert_eq!(E2M1[9], -0.5);
    }

    #[test]
    fn nvfp4_round_rows_is_within_a_block_step_and_exact_on_the_grid() {
        let k = 64;
        let x: Vec<f32> = (0..4 * k)
            .map(|i| ((i * 7919 % 1000) as f32 / 250.0 - 2.0) * (1 + i / k) as f32)
            .collect();
        let r = Nvfp4::round_rows(&x, k);
        let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
        for (blk, rb) in x.chunks(16).zip(r.chunks(16)) {
            let bmax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
            for (a, b) in blk.iter().zip(rb) {
                // half an E2M1 step at the top of the range (1 of 6), plus the
                // E4M3 scale's rounding
                assert!(
                    (a - b).abs() <= bmax / 6.0 * 1.1 + amax * 1e-6,
                    "{a} vs {b}"
                );
            }
        }
        // A block already on the grid keeps its codes (the values come back
        // through `decode = amax / 2688`, so to f32 rounding only).
        let grid: Vec<f32> = E2M1.iter().map(|v| v * 0.5).collect();
        for (a, b) in Nvfp4::round_rows(&grid, 16).iter().zip(&grid) {
            assert!((a - b).abs() <= b.abs() * 1e-6, "{a} vs {b}");
        }
        assert!(Nvfp4::round_rows(&[0.0; 32], 16).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn nvfp4_weight_quantize_round_trips_like_the_activation_recipe() {
        let mut rng = crate::rng::Rng::new(5);
        for (rows, cols) in [(7, 64), (300, 48)] {
            // bf16-representable, as the oracle rounds to bf16 first (an f32
            // value a hair across an E2M1 boundary would flip a code).
            let w: Vec<f32> = rng
                .normal(rows * cols)
                .iter()
                .map(|&v| bf16_round(v))
                .collect();
            let q = Nvfp4::quantize(&w, rows, cols, true);
            assert!(!q.first_high && q.act4);
            // Dequantising equals the activation oracle on the same values
            // (same tensor scale, same per-16 blocks), up to the order of the
            // two final products.
            let d = q.dequantize();
            let want = Nvfp4::round_rows(&w, cols);
            let err = d
                .iter()
                .zip(&want)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(err < 1e-6, "{err}");
            let rel = d
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt()
                / w.iter().map(|b| b * b).sum::<f32>().sqrt();
            assert!(rel < 0.15, "{rel}");
            // Row slices and fused stacks keep every row's bytes together.
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let part = q.rows(2, 5);
            assert_eq!(bits(&part.dequantize()), bits(&d[2 * cols..5 * cols]));
            let back = Nvfp4::concat(vec![q.rows(0, 2), part, q.rows(5, rows)]).unwrap();
            assert_eq!(bits(&back.dequantize()), bits(&d));
        }
    }

    #[test]
    fn nvfp4_cublas_layout_puts_codes_low_first_and_scales_in_tiles() {
        let (rows, cols) = (130, 64);
        let groups = cols / NVFP4_GROUP;
        let packed: Vec<u8> = (0..rows * cols / 2).map(|i| (i * 37 % 251) as u8).collect();
        let scales: Vec<u8> = (0..rows * groups).map(|i| (i % 120) as u8).collect();
        for first_high in [false, true] {
            let q = Nvfp4 {
                packed: packed.clone(),
                scales: scales.clone(),
                alpha: 0.5,
                rows,
                cols,
                first_high,
                act4: true,
                recipe: Fp4Recipe::H3,
                row_alpha: Vec::new(),
            };
            let (p, s) = q.cublas_layout();
            assert_eq!(s.len(), nvfp4_scale_len(rows, cols));
            for r in [0, 1, 31, 32, 127, 128, 129] {
                for c in [0, 1, 15, 16, 63] {
                    let b = p[(r * cols + c) / 2];
                    let code = if c % 2 == 0 { b & 15 } else { b >> 4 };
                    assert_eq!(code, q.code(r, c));
                }
                for g in 0..groups {
                    assert_eq!(
                        s[mx_scale_offset(r, g, groups.div_ceil(4))],
                        scales[r * groups + g]
                    );
                }
            }
        }
    }

    #[test]
    fn modelopt_nvfp4_dequantizes_unswizzled_and_swizzled() {
        // 2 rows x 32 cols, row-major E4M3 scales [2, 2], alpha 0.25.
        let (rows, cols) = (2usize, 32usize);
        let mut packed = vec![0u8; rows * cols / 2];
        // Row 0: col 0 = code 2 (1.0), col 1 = code 3 (1.5); col 16 = code 7 (6.0).
        packed[0] = 0x32;
        packed[8] = 0x07;
        // Row 1, col 0 = code 9 (-0.5).
        packed[16] = 0x09;
        let scales = vec![0x38u8, 0x40, 0x30, 0x30];
        let q = Nvfp4::from_unswizzled(&packed, &scales, 0.25, rows, cols, false);
        let d = q.dequantize();
        assert_eq!(d[0], 0.25);
        assert_eq!(d[1], 1.5 * 0.25);
        assert_eq!(d[16], 6.0 * 2.0 * 0.25);
        assert_eq!(d[32], -0.5 * 0.5 * 0.25);
        assert_eq!(d[2], 0.0);
        // The same scales through the 128×4 swizzle.
        let mut sw = vec![0u8; 128 * 4];
        for (r, g, v) in [
            (0usize, 0usize, 0x38u8),
            (0, 1, 0x40),
            (1, 0, 0x30),
            (1, 1, 0x30),
        ] {
            let (i0, rem) = (r / 128, r % 128);
            let (i3, i2) = (rem / 32, rem % 32);
            let (i1, i4) = (g / 4, g % 4);
            sw[Nvfp4::swizzled_index(i0, i1, i2, i3, i4, 1)] = v;
        }
        // Not the identity: row 32's scales sit after the first 32 rows' first group block.
        assert_ne!(Nvfp4::swizzled_index(0, 0, 0, 1, 0, 1), 32 * 4);
        let mut packed128 = vec![0u8; 128 * cols / 2];
        packed128[..packed.len()].copy_from_slice(&packed);
        let qt = Nvfp4::from_stored(&packed128, &sw, 0.25, 128, cols, false);
        assert_eq!(qt.dequantize()[..rows * cols], d[..]);
        // ComfyUI's nibble order: the same bytes read first-high swap each pair.
        let qh = Nvfp4::from_unswizzled(&packed, &scales, 0.25, rows, cols, true);
        assert_eq!(qh.dequantize()[0], 1.5 * 0.25);
        assert_eq!(qh.dequantize()[1], 0.25);
    }

    #[test]
    fn mxfp8_codes_round_trip_and_swizzle_is_a_bijection() {
        // Every E4M3 code decodes and re-encodes to itself (NaN codes aside).
        for b in 0..=255u8 {
            if (b & 0x7F) == 0x7F {
                continue;
            }
            assert_eq!(e4m3_satfinite(e4m3_decode(b)), b, "code {b:#x}");
        }
        // Saturation and rounding: 448 is the max, 2^-9 the smallest subnormal.
        assert_eq!(e4m3_decode(e4m3_satfinite(1000.0)), E4M3_MAX);
        assert_eq!(e4m3_decode(e4m3_satfinite(-1000.0)), -E4M3_MAX);
        assert_eq!(e4m3_satfinite(1.0 / 512.0), 1);
        assert_eq!(e4m3_satfinite(1.0 / 1024.0), 0, "ties to even");
        assert_eq!(e4m3_satfinite(3.0 / 1024.0), 2);
        assert_eq!(e4m3_satfinite(f32::NAN), 0x7F);
        // E8M0: a block max of 448 scales by 1, of 449 by 1/2.
        assert_eq!(mx_e8m0(448.0), (127, 1.0));
        assert_eq!(mx_e8m0(449.0), (128, 0.5));
        for amax in [1e-30f32, 0.003, 0.9, 1.0, 7.5, 300.0, 448.0, 1e4, 3e38] {
            let (byte, inv) = mx_e8m0(amax);
            assert!(amax * inv <= 448.0, "{amax}");
            assert_eq!(inv, 2f32.powi(127 - i32::from(byte)));
        }
        // The swizzle covers every byte of a padded [rows, k] scale tensor exactly once.
        let (rows, k) = (300usize, 7usize * 32);
        let cb = (k / 32).div_ceil(4);
        let mut seen = vec![false; mx_scale_len(rows.div_ceil(128) * 128, k)];
        for r in 0..rows.div_ceil(128) * 128 {
            for g in 0..cb * 4 {
                let o = mx_scale_offset(r, g, cb);
                assert!(!seen[o], "({r}, {g}) collides");
                seen[o] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
        // Quantize → dequantize is within half an E4M3 ulp (1/16 relative, or
        // half a subnormal quantum of the block scale).
        let mut rng = crate::rng::Rng::new(3);
        let (rows, cols) = (37, 96);
        let w: Vec<f32> = rng.normal(rows * cols).iter().map(|v| v * 0.3).collect();
        let q = Mxfp8::quantize(&w, rows, cols);
        assert_eq!(q.scales.len(), 128 * 4);
        let d = q.dequantize();
        let rm = q.scales_row_major();
        for r in 0..rows {
            for c in 0..cols {
                let s = q.scale_of(r, c / 32);
                assert_eq!(rm[r * 3 + c / 32], q.scale_byte(r, c / 32));
                let v = w[r * cols + c];
                assert!(
                    (d[r * cols + c] - v).abs() <= v.abs() / 16.0 + s / 1024.0 + 1e-7,
                    "({r}, {c})"
                );
            }
        }
        // concat re-lays the scale tiles: equal to quantizing the stacked
        // matrix (and the threaded quantizer to itself over many tiles).
        let (a, b) = (rng.normal(37 * 96), rng.normal(300 * 96));
        let stacked: Vec<f32> = a.iter().chain(&b).copied().collect();
        assert_eq!(
            Mxfp8::concat(vec![
                Mxfp8::quantize(&a, 37, 96),
                Mxfp8::quantize(&b, 300, 96)
            ]),
            Mxfp8::quantize(&stacked, 337, 96)
        );
        // round_rows is quantize ∘ dequantize of the bf16-rounded rows.
        let x: Vec<f32> = rng.normal(5 * 64);
        let rr = Mxfp8::round_rows(&x, 64);
        let xb: Vec<f32> = x.iter().map(|&v| bf16_round(v)).collect();
        assert_eq!(rr, Mxfp8::quantize(&xb, 5, 64).dequantize());
    }

    #[test]
    fn formats_parse_print_and_route_every_block_linear() {
        for (s, q) in [
            ("mxfp8", WeightQuant::Mxfp8),
            ("nvfp4", WeightQuant::nvfp4(true, Fp4Recipe::H3)),
            ("nvfp4-a16", WeightQuant::nvfp4(false, Fp4Recipe::H3)),
            ("nvfp4-te", WeightQuant::nvfp4(true, Fp4Recipe::Te)),
            (
                "nvfp4-4o6",
                WeightQuant::nvfp4(true, Fp4Recipe::FourOverSix),
            ),
            (
                "nvfp4-4o6-a16",
                WeightQuant::nvfp4(false, Fp4Recipe::FourOverSix),
            ),
        ] {
            assert_eq!(s.parse::<WeightQuant>(), Ok(q));
            assert_eq!(q.to_string(), s);
        }
        assert_eq!("fp8".parse(), Ok(WeightQuant::Mxfp8));
        // Every block linear of every block (no bf16 edge blocks), nothing else.
        for q in [WeightQuant::Mxfp8, WeightQuant::nvfp4(true, Fp4Recipe::H3)] {
            for l in [0, 1, 29] {
                for role in [
                    "attn1.to_q",
                    "attn1.to_k",
                    "attn1.to_v",
                    "attn1.to_out.0",
                    "attn2.to_q",
                    "attn2.to_k",
                    "attn2.to_v",
                    "attn2.to_out.0",
                    "ffn.net.0.proj",
                    "ffn.net.2",
                ] {
                    assert_eq!(q.for_key(&format!("blocks.{l}.{role}")), q);
                }
                assert_eq!(q.for_key(&format!("blocks.{l}.norm2")), WeightQuant::Native);
            }
            for key in [
                "patch_embedding",
                "proj_out",
                "condition_embedder.text_embedder.linear_1",
                "condition_embedder.text_embedder.linear_2",
                "condition_embedder.time_embedder.linear_1",
                "condition_embedder.time_proj",
            ] {
                assert_eq!(q.for_key(key), WeightQuant::Native, "{key}");
            }
        }
        // Rows the scale blocks do not tile stay native (the tiny graphs).
        assert_eq!(WeightQuant::Mxfp8.for_cols(1536), WeightQuant::Mxfp8);
        assert_eq!(WeightQuant::Mxfp8.for_cols(40), WeightQuant::Native);
        assert_eq!(
            WeightQuant::nvfp4(true, Fp4Recipe::H3).for_cols(48),
            WeightQuant::nvfp4(true, Fp4Recipe::H3)
        );
        assert_eq!(
            WeightQuant::nvfp4(true, Fp4Recipe::H3).for_cols(40),
            WeightQuant::Native
        );
        assert_eq!(WeightQuant::Int8.for_cols(40), WeightQuant::Int8);
        assert!(WeightQuant::Mxfp8.quantizes_activations());
        assert!(!WeightQuant::nvfp4(false, Fp4Recipe::H3).quantizes_activations());
    }
}
