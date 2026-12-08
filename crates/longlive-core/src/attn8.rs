//! 8-bit self-attention (h3-rs's `--qk8` / `--pv8`, SageAttention's and
//! SageAttention2's recipes), the host oracles every backend is held to.
//!
//! * **INT8 Q·Kᵀ** ([`attn_qk8_round`]): per head, Q rows in tiles of
//!   [`QK8_TILE`] share one scale `max|q| / 127`; K is shifted by its mean
//!   over the keys attended (a per-query constant that softmax ignores) and
//!   rounded per 64-row tile with `max|k − mean| / 127`. Codes round to
//!   nearest even, clamped to ±127, as `x · (1 / scale)` (the kernels' form).
//! * **FP8 P·V** ([`attn_v8_round`], [`attention_pv8_reference`]): V minus
//!   its per-head mean as E4M3 codes with one scale `max|v − mean| / 448` per
//!   head; scores in log2 units, the row maximum rounded **up to an integer**
//!   so a kernel's running rescales are exact powers of two and round P as
//!   the final maximum does; `p = exp2(s − ⌈m⌉ + PV8_SHIFT)` rounded to E4M3
//!   for the product and exact for the denominator; `o = Σ p₈ v₈ · scale /
//!   Σ p + mean`.
//!
//! Layouts as [`crate::Backend::attention`]: `q` `[heads, sq, d]`, `k` / `v`
//! `[heads, sk, d]`, outputs `[sq, heads, d]`. No mask, no GQA (Wan has
//! neither). Over a K/V cache the keys are the cache's valid rows plus the
//! block's own (whatever [`crate::Backend::attention_kv_qk8`] is given), so
//! the means and scales follow the cache as it fills and rolls.

use crate::quant::{e4m3_decode, e4m3_satfinite};

/// The 8-bit self-attention recipe (`--attn8`). `Pv8` implies INT8 Q·Kᵀ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Attn8 {
    /// bf16 / f32 attention.
    #[default]
    Off,
    /// INT8 Q·Kᵀ, P·V in the backend's precision.
    Qk8,
    /// INT8 Q·Kᵀ and FP8 (E4M3) P·V.
    Pv8,
}

impl Attn8 {
    /// `None` for off, else whether P·V is FP8.
    pub fn pv8(self) -> Option<bool> {
        match self {
            Attn8::Off => None,
            Attn8::Qk8 => Some(false),
            Attn8::Pv8 => Some(true),
        }
    }

    /// `--attn8` values: `qk8`, `pv8` (and `off` / `none`).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "off" | "none" => Some(Attn8::Off),
            "qk8" => Some(Attn8::Qk8),
            "pv8" => Some(Attn8::Pv8),
            _ => None,
        }
    }
}

impl std::str::FromStr for Attn8 {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::parse(s).ok_or_else(|| format!("unknown --attn8 {s:?} (qk8 | pv8 | off)"))
    }
}

impl std::fmt::Display for Attn8 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Attn8::Off => "off",
            Attn8::Qk8 => "qk8",
            Attn8::Pv8 => "pv8",
        })
    }
}

/// Rows per INT8 scale tile of Q and of K.
pub const QK8_TILE: usize = 64;

/// The INT8 Q·Kᵀ rounding: Q `[heads, sq, d]` and K `[heads, sk, d]` come
/// back as f32 copies of `code · scale` (K without its mean), so that
/// `attention(q', k', v)` is the oracle of the INT8 kernels.
pub fn attn_qk8_round(
    q: &[f32],
    k: &[f32],
    heads: usize,
    sq: usize,
    sk: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let round = |x: &[f32], out: &mut [f32], rows: usize, mean: Option<&[f32]>| {
        for t0 in (0..rows).step_by(QK8_TILE) {
            let t1 = (t0 + QK8_TILE).min(rows);
            let mut mx = 0f32;
            for r in t0..t1 {
                for c in 0..d {
                    mx = mx.max((x[r * d + c] - mean.map_or(0.0, |m| m[c])).abs());
                }
            }
            let sc = mx / 127.0;
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 }; // the kernels' `v * inv`
            for r in t0..t1 {
                for c in 0..d {
                    let v = x[r * d + c] - mean.map_or(0.0, |m| m[c]);
                    out[r * d + c] = (v * inv).round_ties_even().clamp(-127.0, 127.0) * sc;
                }
            }
        }
    };
    let mut qo = vec![0f32; heads * sq * d];
    for h in 0..heads {
        round(
            &q[h * sq * d..][..sq * d],
            &mut qo[h * sq * d..][..sq * d],
            sq,
            None,
        );
    }
    let mut ko = vec![0f32; heads * sk * d];
    for h in 0..heads {
        let kh = &k[h * sk * d..][..sk * d];
        let mean = channel_mean(kh, sk, d);
        round(kh, &mut ko[h * sk * d..][..sk * d], sk, Some(&mean));
    }
    (qo, ko)
}

/// Per-channel mean of `rows` rows of width `d` (summed in f64).
fn channel_mean(x: &[f32], rows: usize, d: usize) -> Vec<f32> {
    let mut acc = vec![0f64; d];
    for r in 0..rows {
        for c in 0..d {
            acc[c] += x[r * d + c] as f64;
        }
    }
    acc.iter()
        .map(|m| (m / rows.max(1) as f64) as f32)
        .collect()
}

/// FP8 V: per head, V shifted by its per-channel mean over the keys and
/// rounded to E4M3 with one scale `max|v − mean| / 448`, stored as unitless
/// codes. Returns `(codes as f32 [heads, sk, d], mean [heads, d], scale
/// [heads])`.
pub fn attn_v8_round(
    v: &[f32],
    heads: usize,
    sk: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut codes = vec![0f32; heads * sk * d];
    let mut mean = vec![0f32; heads * d];
    let mut scale = vec![0f32; heads];
    for h in 0..heads {
        let vh = &v[h * sk * d..][..sk * d];
        mean[h * d..][..d].copy_from_slice(&channel_mean(vh, sk, d));
        let mut mx = 0f32;
        for r in 0..sk {
            for c in 0..d {
                mx = mx.max((vh[r * d + c] - mean[h * d + c]).abs());
            }
        }
        let sc = mx / 448.0;
        scale[h] = sc;
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        for r in 0..sk {
            for c in 0..d {
                let x = (vh[r * d + c] - mean[h * d + c]) * inv;
                codes[(h * sk + r) * d + c] = e4m3_decode(e4m3_satfinite(x));
            }
        }
    }
    (codes, mean, scale)
}

/// P is rounded to E4M3 as `exp2(s − ⌈m⌉ + 6)`: every weight down to 2⁻¹²
/// of the row's largest sits in E4M3's normal range.
pub const PV8_SHIFT: f32 = 6.0;

/// Relative distance within which the checker treats a P value as sitting
/// on an E4M3 rounding boundary (2⁻¹⁴): a kernel's scores and `exp2`
/// differ from the oracle's f32 arithmetic by a few ulps, and a flip of the
/// largest P of a row is 1/16 of that row.
pub const PV8_FLIP_EPS: f32 = 6.103_515_6e-5;

/// The width of the E4M3 rounding step at `x` when `x` lies within `eps`
/// (relative) of a boundary between two codes, else 0.
pub fn e4m3_flip_slack(x: f32, eps: f32) -> f32 {
    let lo = e4m3_decode(e4m3_satfinite(x * (1.0 - eps)));
    let hi = e4m3_decode(e4m3_satfinite(x * (1.0 + eps)));
    (hi - lo).abs()
}

/// The 8-bit attention oracle: INT8 Q·Kᵀ ([`attn_qk8_round`]) and FP8 P·V
/// ([`attn_v8_round`]). Output `[sq, heads, d]`.
pub fn attention_pv8_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    sq: usize,
    sk: usize,
    d: usize,
) -> Vec<f32> {
    pv8_reference(q, k, v, heads, sq, sk, d, None)
}

/// [`attention_pv8_reference`] plus, per output element, the slack of the
/// P roundings that sit within [`PV8_FLIP_EPS`] of an E4M3 boundary
/// (`Σ step(p_j)·|v₈ⱼ| · scale / Σ p`): what a kernel whose scores differ
/// from this f32 arithmetic in the last bits may legitimately differ by.
pub fn attention_pv8_reference_slack(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    sq: usize,
    sk: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut slack = vec![0f32; sq * heads * d];
    let out = pv8_reference(q, k, v, heads, sq, sk, d, Some(&mut slack));
    (out, slack)
}

#[allow(clippy::too_many_arguments)]
fn pv8_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    sq: usize,
    sk: usize,
    d: usize,
    mut slack: Option<&mut [f32]>,
) -> Vec<f32> {
    let (q8, k8) = attn_qk8_round(q, k, heads, sq, sk, d);
    let (v8, mean, vs) = attn_v8_round(v, heads, sk, d);
    let sl2 = std::f32::consts::LOG2_E / (d as f32).sqrt();
    let mut out = vec![0f32; sq * heads * d];
    let mut s2 = vec![0f32; sk];
    for i in 0..sq {
        for h in 0..heads {
            let qi = &q8[(h * sq + i) * d..][..d];
            let mut m = f32::NEG_INFINITY;
            for (j, sj) in s2.iter_mut().enumerate() {
                let kj = &k8[(h * sk + j) * d..][..d];
                *sj = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * sl2;
                m = m.max(*sj);
            }
            let mi = m.ceil();
            let mut l = 0f32;
            let mut acc = vec![0f32; d];
            let mut sl = slack.as_ref().map(|_| vec![0f32; d]);
            for (j, &sj) in s2.iter().enumerate() {
                let p = (sj - mi + PV8_SHIFT).exp2();
                l += p;
                let p8 = e4m3_decode(e4m3_satfinite(p));
                let vj = &v8[(h * sk + j) * d..][..d];
                for c in 0..d {
                    acc[c] += p8 * vj[c];
                }
                if let Some(sl) = sl.as_mut() {
                    let w = e4m3_flip_slack(p, PV8_FLIP_EPS);
                    if w > 0.0 {
                        for c in 0..d {
                            sl[c] += w * vj[c].abs();
                        }
                    }
                }
            }
            let inv = if l > 0.0 { vs[h] / l } else { 0.0 };
            let o = &mut out[(i * heads + h) * d..][..d];
            for c in 0..d {
                o[c] = acc[c] * inv + mean[h * d + c];
            }
            if let (Some(sl), Some(slack)) = (sl, slack.as_deref_mut()) {
                let so = &mut slack[(i * heads + h) * d..][..d];
                for c in 0..d {
                    so[c] = sl[c] * inv;
                }
            }
        }
    }
    out
}

/// The valid rows of a strided K/V cache (`[heads, stride, d]`, the first
/// `sk` rows of each head valid) packed to `[heads, sk, d]`.
pub fn pack_rows(x: &[f32], heads: usize, sk: usize, stride: usize, d: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(heads * sk * d);
    for h in 0..heads {
        out.extend_from_slice(&x[h * stride * d..][..sk * d]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Plain softmax attention, `[sq, heads, d]` out.
    fn attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
    ) -> Vec<f32> {
        let sc = 1.0 / (d as f32).sqrt();
        let mut out = vec![0f32; sq * heads * d];
        for i in 0..sq {
            for h in 0..heads {
                let qi = &q[(h * sq + i) * d..][..d];
                let s: Vec<f32> = (0..sk)
                    .map(|j| {
                        qi.iter()
                            .zip(&k[(h * sk + j) * d..][..d])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * sc
                    })
                    .collect();
                let m = s.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let p: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
                let l: f32 = p.iter().sum();
                for c in 0..d {
                    out[(i * heads + h) * d + c] =
                        (0..sk).map(|j| p[j] * v[(h * sk + j) * d + c]).sum::<f32>() / l;
                }
            }
        }
        out
    }

    fn rel(a: &[f32], b: &[f32]) -> f32 {
        let s = b.iter().fold(0f32, |m, x| m.max(x.abs()));
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / s
    }

    #[test]
    fn eight_bit_attention_stays_near_exact_attention() {
        let (heads, sq, sk, d) = (2, 70, 130, 64);
        let mut rng = Rng::new(9);
        let q = rng.normal(heads * sq * d);
        // A channel offset in K and V: the means must take it out.
        let k: Vec<f32> = rng
            .normal(heads * sk * d)
            .iter()
            .enumerate()
            .map(|(i, x)| if i % d == 1 { x + 3.0 } else { *x })
            .collect();
        let v: Vec<f32> = rng
            .normal(heads * sk * d)
            .iter()
            .enumerate()
            .map(|(i, x)| if i % d == 2 { x + 2.0 } else { *x })
            .collect();
        let exact = attention(&q, &k, &v, heads, sq, sk, d);
        let (q8, k8) = attn_qk8_round(&q, &k, heads, sq, sk, d);
        let qk8 = attention(&q8, &k8, &v, heads, sq, sk, d);
        let pv8 = attention_pv8_reference(&q, &k, &v, heads, sq, sk, d);
        let (e1, e2) = (rel(&qk8, &exact), rel(&pv8, &exact));
        assert!(e1 < 2e-2, "qk8 {e1}");
        assert!(e2 < 5e-2, "pv8 {e2}");
        assert!(e1 > 0.0 && e2 > e1 * 0.5);
    }

    #[test]
    fn slack_marks_only_boundary_roundings() {
        assert_eq!(e4m3_flip_slack(1.0625, PV8_FLIP_EPS), 0.125);
        assert_eq!(e4m3_flip_slack(1.05, PV8_FLIP_EPS), 0.0);
        assert_eq!(e4m3_flip_slack(34.0, PV8_FLIP_EPS), 4.0);
        assert_eq!(e4m3_flip_slack(0.0, PV8_FLIP_EPS), 0.0);
    }

    #[test]
    fn packed_cache_rows() {
        let x: Vec<f32> = (0..2 * 5 * 3).map(|i| i as f32).collect();
        let p = pack_rows(&x, 2, 2, 5, 3);
        assert_eq!(
            p,
            vec![0., 1., 2., 3., 4., 5., 15., 16., 17., 18., 19., 20.]
        );
    }
}
