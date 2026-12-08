//! Quantization of the DiT block linears: weight-only int8 ([`Q8`]) and
//! 4-bit ([`Q4`]), MXFP8 W8A8 ([`Mxfp8`]) and NVFP4 W4A4 / W4A16
//! ([`Nvfp4`]), and which linears get which ([`WeightQuant::for_key`]).
//! The two block-scaled formats are h3-rs's (`h3_core::quant`), bit for bit.
//!
//! Int8: symmetric round-to-nearest, one f32 scale per group of [`Q8_GROUP`]
//! consecutive input columns of a row (per row when the row length is not a
//! multiple of it): `w ≈ q · s`, `q ∈ [-127, 127]`, `s = max|w| / 127`.
//! Activations stay in the backend's precision; every backend computes
//! `Σ x · (q · s)` with `q · s` formed in f32, so [`Q8::dequantize`] is the
//! exact reference the GPU kernels are checked against. The block-scaled
//! formats ([`blockfp`]) also round the activations per GEMM call, and their
//! `round_rows` oracles are the reference for that half.

mod blockfp;
pub use blockfp::*;

/// Columns sharing one scale.
pub const Q8_GROUP: usize = 128;

/// How the DiT's transformer-block weights are stored on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightQuant {
    /// The backend's own precision (bf16 on CUDA, f16 pairs on WebGPU).
    #[default]
    Native,
    /// [`Q8`]: half the bytes of bf16 / f16.
    Int8,
    /// 4-bit [`Q4`] with `group` columns per scale/zero, rounded to nearest
    /// or HQQ-refined. With `ffn_only`, the attention and gate linears use
    /// [`Q8`] and only the FFN (≈59% of the block weights) is 4-bit.
    Int4 {
        group: usize,
        hqq: bool,
        ffn_only: bool,
    },
    /// MXFP8 W8A8 ([`Mxfp8`]): E4M3 weights *and* activations with one E8M0
    /// scale per 32 input columns; the GEMMs on FP8 tensor cores (cuBLASLt
    /// `VEC32_UE8M0`, sm_100+), emulated exactly elsewhere. Made at load from
    /// the bf16 checkpoint (after any LoRA merge).
    Mxfp8,
    /// NVFP4 ([`Nvfp4`]): E2M1 weights with one E4M3 scale per 16 input
    /// columns and an f32 tensor scale, made at load ([`Nvfp4::quantize`]).
    /// `act4`: W4A4, the activations rounded the same way per GEMM call
    /// ([`Nvfp4::round_rows`]; FP4 tensor cores on sm_100+); false keeps
    /// them in the backend's precision (W4A16). `recipe`: how weights and
    /// activations are rounded ([`Fp4Recipe`]); the release recipes give
    /// each `nn.Linear` of a fused q / k / v its own tensor scale, as the
    /// LongLive 2.0 NVFP4 checkpoints do.
    Nvfp4 { act4: bool, recipe: Fp4Recipe },
}

impl WeightQuant {
    /// [`WeightQuant::Nvfp4`].
    pub fn nvfp4(act4: bool, recipe: Fp4Recipe) -> Self {
        Self::Nvfp4 { act4, recipe }
    }

    /// The format of the non-FFN block linears.
    pub fn attn(self) -> Self {
        match self {
            Self::Int4 { ffn_only: true, .. } => Self::Int8,
            q => q,
        }
    }

    /// The format of the block linear `key` (`blocks.N.<role>`, no
    /// `.weight`): the FFN gets `self`, attention and gate get [`Self::attn`],
    /// and everything outside the blocks is `Native`. The exporter and the
    /// loader both decide with this, so a stored file loads as it was made.
    pub fn for_key(self, key: &str) -> Self {
        let Some(role) = key
            .strip_prefix("blocks.")
            .and_then(|r| r.split_once('.'))
            .map(|(_, r)| r)
        else {
            return Self::Native;
        };
        match role {
            "ffn.net.0.proj" | "ffn.net.2" => self,
            "attn1.to_q" | "attn1.to_k" | "attn1.to_v" | "attn1.to_out.0" | "attn2.to_q"
            | "attn2.to_k" | "attn2.to_v" | "attn2.to_out.0" | "to_gate_compress" => self.attn(),
            _ => Self::Native,
        }
    }

    /// `self` for a linear with `cols` input columns, or `Native` when the
    /// format's scale blocks do not tile the row (MXFP8: 32 columns, NVFP4:
    /// 16). Every block linear of the real Wan DiTs tiles (1536 / 3072 /
    /// 5120 wide, FFN 8960 / 14336 / 13824); only the tiny test graphs fall
    /// back.
    pub fn for_cols(self, cols: usize) -> Self {
        match self {
            Self::Mxfp8 if !cols.is_multiple_of(MX_BLOCK) => Self::Native,
            Self::Nvfp4 { .. } if !cols.is_multiple_of(NVFP4_GROUP) => Self::Native,
            q => q,
        }
    }

    /// W8A8 / W4A4: the activations are quantized per GEMM call too, so a
    /// call's output depends on which rows it is given (NVFP4's tensor scale
    /// is the call's maximum).
    pub fn quantizes_activations(self) -> bool {
        matches!(self, Self::Mxfp8 | Self::Nvfp4 { act4: true, .. })
    }
}

impl std::fmt::Display for WeightQuant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Native => f.write_str("native"),
            Self::Int8 => f.write_str("int8"),
            Self::Mxfp8 => f.write_str("mxfp8"),
            Self::Nvfp4 { act4, recipe } => write!(
                f,
                "nvfp4{}{}",
                match recipe {
                    Fp4Recipe::H3 => "",
                    Fp4Recipe::Te => "-te",
                    Fp4Recipe::FourOverSix => "-4o6",
                },
                if *act4 { "" } else { "-a16" }
            ),
            Self::Int4 {
                group,
                hqq,
                ffn_only,
            } => write!(
                f,
                "int4{}-g{group}{}",
                if *hqq { "-hqq" } else { "" },
                if *ffn_only { "-ffn" } else { "" }
            ),
        }
    }
}

impl std::str::FromStr for WeightQuant {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "native" | "bf16" | "f16" => Ok(Self::Native),
            "int8" | "q8" => Ok(Self::Int8),
            "mxfp8" | "fp8" => Ok(Self::Mxfp8),
            "nvfp4" | "fp4" => Ok(Self::nvfp4(true, Fp4Recipe::H3)),
            "nvfp4-a16" | "fp4-a16" => Ok(Self::nvfp4(false, Fp4Recipe::H3)),
            "nvfp4-te" => Ok(Self::nvfp4(true, Fp4Recipe::Te)),
            "nvfp4-te-a16" => Ok(Self::nvfp4(false, Fp4Recipe::Te)),
            "nvfp4-4o6" => Ok(Self::nvfp4(true, Fp4Recipe::FourOverSix)),
            "nvfp4-4o6-a16" => Ok(Self::nvfp4(false, Fp4Recipe::FourOverSix)),
            _ => {
                // int4[-hqq][-g<N>][-ffn]
                let (s, ffn_only) = match s.strip_suffix("-ffn") {
                    Some(r) => (r, true),
                    None => (s, false),
                };
                let rest = s.strip_prefix("int4").ok_or_else(|| {
                    format!(
                        "unknown weight format `{s}` \
                         (native | int8 | int4[-hqq][-gN][-ffn] | mxfp8 | nvfp4[-te | -4o6][-a16])"
                    )
                })?;
                let (hqq, rest) = match rest.strip_prefix("-hqq") {
                    Some(r) => (true, r),
                    None => (false, rest),
                };
                let group = match rest.strip_prefix("-g") {
                    Some(g) => g.parse().map_err(|_| format!("bad group in `{s}`"))?,
                    None if rest.is_empty() => 64,
                    None => return Err(format!("bad weight format `{s}`")),
                };
                if group == 0 || group % 8 != 0 {
                    return Err(format!("int4 group must be a multiple of 8, got {group}"));
                }
                Ok(Self::Int4 {
                    group,
                    hqq,
                    ffn_only,
                })
            }
        }
    }
}

/// A block linear as stored in a quantized checkpoint
/// ([`crate::weights::WeightSource::stored`]).
#[derive(Debug, Clone)]
pub enum Stored {
    Q8(Q8),
    Q4(Q4),
    /// NVFP4 as the LongLive 2.0 NVFP4 release stores it (`model_4o6.pt`,
    /// FourOverSix; [`Nvfp4::from_fouroversix`]).
    Nvfp4(Nvfp4),
}

impl Stored {
    /// The f32 matrix the stored codes stand for.
    pub fn dequantize(&self) -> Vec<f32> {
        match self {
            Stored::Q8(q) => q.dequantize(),
            Stored::Q4(q) => q.dequantize(),
            Stored::Nvfp4(q) => q.dequantize(),
        }
    }
}

/// A `[rows, cols]` matrix as int8 codes and per-group scales.
#[derive(Debug, Clone)]
pub struct Q8 {
    pub q: Vec<i8>,
    /// `[rows, cols / group]`.
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub group: usize,
}

impl Q8 {
    pub fn quantize(data: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols);
        let group = if cols.is_multiple_of(Q8_GROUP) {
            Q8_GROUP
        } else {
            cols
        };
        let mut q = vec![0i8; data.len()];
        let mut scales = Vec::with_capacity(data.len() / group);
        for (src, dst) in data.chunks(group).zip(q.chunks_mut(group)) {
            let amax = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            for (d, v) in dst.iter_mut().zip(src) {
                *d = (v / s).round().clamp(-127.0, 127.0) as i8;
            }
            scales.push(s);
        }
        Self {
            q,
            scales,
            rows,
            cols,
            group,
        }
    }

    pub fn dequantize(&self) -> Vec<f32> {
        self.q
            .iter()
            .enumerate()
            .map(|(i, &q)| q as f32 * self.scales[i / self.group])
            .collect()
    }

    /// Stack matrices with the same columns and group by rows (fused QKV).
    pub fn concat(parts: Vec<Q8>) -> Self {
        let mut it = parts.into_iter();
        let mut a = it.next().expect("at least one matrix");
        for b in it {
            assert_eq!((a.cols, a.group), (b.cols, b.group));
            a.q.extend(b.q);
            a.scales.extend(b.scales);
            a.rows += b.rows;
        }
        a
    }

    /// Device bytes (codes + scales).
    pub fn bytes(&self) -> usize {
        self.q.len() + 4 * self.scales.len()
    }
}

/// A `[rows, cols]` matrix as unsigned 4-bit codes with an affine
/// scale / zero per group of columns: `w ≈ (q − z) · s`, `q ∈ [0, 15]`.
/// Scales and zeros are rounded to f16 when made, which is how they are
/// stored, so a quantized file and an in-memory quantization are identical.
#[derive(Debug, Clone)]
pub struct Q4 {
    /// One code per byte (packing is a storage concern; see [`Q4::bytes`]).
    pub q: Vec<u8>,
    pub scales: Vec<f32>,
    pub zeros: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub group: usize,
}

impl Q4 {
    /// Min/max round-to-nearest; with `hqq`, then refine each group's zero
    /// point with HQQ's half-quadratic proximal solver (Badri & Shaji 2023,
    /// `optimize_weights_proximal`: lp-norm 0.7, β 10, κ 1.01, ≤ 20 iters),
    /// which fits the zero to a sparse-error model instead of the extremes.
    pub fn quantize(data: &[f32], rows: usize, cols: usize, group: usize, hqq: bool) -> Self {
        assert_eq!(data.len(), rows * cols);
        let group = if cols.is_multiple_of(group) {
            group
        } else {
            cols
        };
        let n = data.len() / group;
        let mut q = vec![0u8; data.len()];
        let mut sz = vec![(0.0f32, 0.0f32); n];
        // Groups are independent: split them across threads (HQQ is ~50 flops
        // per weight per iteration; single-threaded it adds minutes to a load).
        // wasm has no threads: `available_parallelism` errs there and a
        // spawn panics, so one chunk runs inline.
        let threads = if cfg!(target_arch = "wasm32") {
            1
        } else {
            std::thread::available_parallelism().map_or(1, |t| t.get())
        };
        let per = n.div_ceil(threads).max(1);
        let work = |w: &[f32], qc: &mut [u8], szc: &mut [(f32, f32)]| {
            for ((w, qg), sz) in w.chunks(group).zip(qc.chunks_mut(group)).zip(szc) {
                let (lo, hi) = w
                    .iter()
                    .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
                // HQQ's convention: inverse scale `is`, codes = round(w·is + z).
                let is = if hi > lo { 15.0 / (hi - lo) } else { 1.0 };
                let mut z = -lo * is;
                let code = |v: f32, z: f32| (v * is + z).round().clamp(0.0, 15.0);
                if hqq {
                    let (p, mut beta, kappa) = (0.7f32, 10.0f32, 1.01f32);
                    let (mut best, mut best_z) = (f32::MAX, z);
                    for _ in 0..20 {
                        let mut err = 0.0;
                        let mut zsum = 0.0;
                        for &v in w {
                            let c = code(v, z);
                            let r = (c - z) / is;
                            let e = v - r;
                            err += e.abs();
                            // shrink: sign(e)·relu(|e| − |e|^(p−1) / β)
                            let a = e.abs();
                            let sh = if a > 0.0 {
                                e.signum() * (a - a.powf(p - 1.0) / beta).max(0.0)
                            } else {
                                0.0
                            };
                            zsum += c - (v - sh) * is;
                        }
                        let err = err / w.len() as f32;
                        if err >= best {
                            break;
                        }
                        (best, best_z) = (err, z);
                        z = zsum / w.len() as f32;
                        beta *= kappa;
                    }
                    z = best_z;
                }
                for (d, &v) in qg.iter_mut().zip(w) {
                    *d = code(v, z) as u8;
                }
                let f = |v: f32| half::f16::from_f32(v).to_f32();
                *sz = (f(1.0 / is), f(z));
            }
        };
        if threads <= 1 {
            work(data, &mut q, &mut sz);
        } else {
            let work = &work;
            std::thread::scope(|sc| {
                for ((w, qc), szc) in data
                    .chunks(per * group)
                    .zip(q.chunks_mut(per * group))
                    .zip(sz.chunks_mut(per))
                {
                    sc.spawn(move || work(w, qc, szc));
                }
            });
        }
        let (scales, zeros) = sz.into_iter().unzip();
        Self {
            q,
            scales,
            zeros,
            rows,
            cols,
            group,
        }
    }

    pub fn dequantize(&self) -> Vec<f32> {
        self.q
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let g = i / self.group;
                (c as f32 - self.zeros[g]) * self.scales[g]
            })
            .collect()
    }

    /// Two codes per byte, element `2i` in the low nibble (the stored layout;
    /// read as little-endian u32 words, code `j` of a word is bits `4j..4j+4`).
    pub fn packed(&self) -> Vec<u8> {
        self.q
            .chunks(2)
            .map(|c| c[0] | (c.get(1).copied().unwrap_or(0) << 4))
            .collect()
    }

    pub fn from_packed(
        packed: &[u8],
        scales: Vec<f32>,
        zeros: Vec<f32>,
        rows: usize,
        cols: usize,
    ) -> Self {
        let n = rows * cols;
        assert_eq!(packed.len(), n.div_ceil(2));
        assert!(!scales.is_empty() && scales.len() == zeros.len());
        assert_eq!(n % scales.len(), 0);
        let q = (0..n)
            .map(|i| (packed[i / 2] >> (4 * (i % 2))) & 15)
            .collect();
        let group = n / scales.len();
        Self {
            q,
            scales,
            zeros,
            rows,
            cols,
            group,
        }
    }

    /// Stack matrices with the same columns and group by rows (fused QKV).
    pub fn concat(parts: Vec<Q4>) -> Self {
        let mut it = parts.into_iter();
        let mut a = it.next().expect("at least one matrix");
        for b in it {
            assert_eq!((a.cols, a.group), (b.cols, b.group));
            a.q.extend(b.q);
            a.scales.extend(b.scales);
            a.zeros.extend(b.zeros);
            a.rows += b.rows;
        }
        a
    }

    /// Bytes once packed: two codes per byte, f16 scale and zero per group.
    pub fn bytes(&self) -> usize {
        self.q.len().div_ceil(2) + 4 * self.scales.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_error_is_half_a_step() {
        let (rows, cols) = (8, 256);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * (1 + i / cols) as f32)
            .collect();
        let q = Q8::quantize(&w, rows, cols);
        assert_eq!(q.group, 128);
        assert_eq!(q.scales.len(), rows * 2);
        let d = q.dequantize();
        for (i, (a, b)) in w.iter().zip(&d).enumerate() {
            assert!((a - b).abs() <= q.scales[i / 128] * 0.5 + 1e-6);
        }
    }

    #[test]
    fn int4_round_trip_and_hqq_does_not_hurt() {
        let (rows, cols) = (16, 256);
        // Heavy-tailed rows: mostly small values, a few outliers.
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let u = (i * 7919 % 1009) as f32 / 1009.0 - 0.5;
                if i % 97 == 0 { u * 8.0 } else { u * 0.3 }
            })
            .collect();
        let err = |q: &Q4| -> f32 {
            w.iter()
                .zip(q.dequantize())
                .map(|(a, b)| (a - b).powi(2))
                .sum()
        };
        let rtn = Q4::quantize(&w, rows, cols, 64, false);
        assert!(rtn.q.iter().all(|&c| c <= 15));
        // half a step, plus the f16 rounding of scale and zero (≤ 0.015 step)
        for (i, (a, b)) in w.iter().zip(rtn.dequantize()).enumerate() {
            assert!((a - b).abs() <= rtn.scales[i / 64] * 0.52 + 1e-5);
        }
        let hqq = Q4::quantize(&w, rows, cols, 64, true);
        assert!(hqq.q.iter().all(|&c| c <= 15));
        assert!(
            err(&hqq) <= err(&rtn) * 1.05,
            "{} vs {}",
            err(&hqq),
            err(&rtn)
        );
        assert_eq!(
            "int4-hqq-g32".parse(),
            Ok(WeightQuant::Int4 {
                group: 32,
                hqq: true,
                ffn_only: false
            })
        );
        assert_eq!(
            "int4".parse(),
            Ok(WeightQuant::Int4 {
                group: 64,
                hqq: false,
                ffn_only: false
            })
        );
        assert_eq!(
            "int4-hqq-g64-ffn".parse::<WeightQuant>().map(|q| q.attn()),
            Ok(WeightQuant::Int8)
        );
    }

    #[test]
    fn odd_rows_use_one_scale_per_row() {
        let q = Q8::quantize(&[0.0; 3 * 100], 3, 100);
        assert_eq!((q.group, q.scales.len()), (100, 3));
        assert!(q.dequantize().iter().all(|&v| v == 0.0));
    }
}
