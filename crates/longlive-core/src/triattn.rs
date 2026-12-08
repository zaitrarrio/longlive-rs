//! TriAttention's KV compression of LongLive 1.0's window (Mao et al.,
//! "TriAttention: Efficient Long Reasoning with Trigonometric KV
//! Compression", arXiv 2604.04921; `longlive/kv_compression.py` of
//! github.com/WeianMao/triattention, Apache-2.0): the host side of the
//! port, and the oracle of the two device ops that do the work.
//!
//! The compressor runs after a block's clean rewrite, on top of the
//! local-attention window: while the cache holds more than `budget_tokens`
//! valid rows it keeps the sink, the last `keep_last_frames` frames and, of
//! the *dynamic* region between them, the `budget − sink − last` rows with
//! the highest score, per (layer, head) or per head. Every head keeps the
//! same number of rows, so the cache stays `[heads, rows, head_dim]` with
//! one valid length; which rows a head holds differs.
//!
//! **The score** ([`scores_reference`], [`crate::Backend::kv_tri_scores`]):
//! a cached key is stored with RoPE; the compressor inverts the rotation
//! analytically at the key's position (frame, h, w: Wan's three axes with
//! their own `1/θ^(j/count)` frequencies), takes the phase `φ` of
//! `q̄ · conj(k)` against the calibrated mean query `q̄` of that layer and
//! head and the amplitude `|q̄|·|k|` per frequency, and predicts the dot
//! product with a query `δ` frames ahead as `Σ_f |q̄_f||k_f| cos(δ·ω_f + φ_f)`
//! over the temporal frequencies only (Δh = Δw = 0), plus the
//! position-free term `Σ_f (|q|_f − |q̄_f|)·|k_f|` from the mean query
//! magnitude. `δ` runs over the geometric offsets 1, 2, 4, … ≤
//! `offset_max_frames` past the current end frame, and the mean (or max)
//! over them is the token's score.
//!
//! **Positions** are the reference's tail-anchored reconstruction
//! (`_sync_position_state`): sink slots are positions `0..sink`, every
//! later valid slot `i` is `global_end − (valid − sink) + (i − sink)`, as
//! if the dynamic region were contiguous, whatever an earlier compression
//! kept. The port reproduces that, not the rows' true positions.
//!
//! **Selection** ([`plan_keep`]): scores are normalised per (layer, head)
//! row to zero mean and unit (population) variance; `PerHead` then averages
//! (or maxes) them over the layers; top-k per row, the kept slot indices
//! sorted. The reference adds uniform noise of 1e-6 from a seeded torch CPU
//! generator before the top-k to break ties; the port breaks ties to the
//! lower index instead (the fixture is made with `tie_break_noise` off).
//!
//! Held to the released class on a tiny cache in
//! `crates/longlive-model/tests/triattention.rs`
//! (`scripts/reference/make_triattention_fixture.py`).

use crate::{Error, Result, weights::SafetensorsDir};
use std::path::Path;

/// Which rows choose their survivors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pruning {
    /// Every (layer, head) keeps its own rows (`layer_perhead`, the released
    /// configs).
    LayerPerHead,
    /// One choice per head, shared by every layer (`perhead`): the
    /// normalised scores averaged over the layers (`mean_of_layer_max`), or
    /// their maximum (`layer_max: true`).
    PerHead { layer_max: bool },
}

/// How the offset scores combine (`kv_score_aggregation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffsetAgg {
    Mean,
    Max,
}

/// `model_kwargs.kv_*` of a TriAttention config.
#[derive(Debug, Clone, PartialEq)]
pub struct TriConfig {
    /// Rows kept after a compression (`kv_budget_tokens`); must be below the
    /// window's capacity in tokens or nothing is ever compressed.
    pub budget_tokens: usize,
    /// Compress when this many frames were generated since the last one
    /// (`kv_compress_every_n_frames`).
    pub every_frames: usize,
    /// Most recent frames never evicted (`kv_keep_last_frames`).
    pub keep_last_frames: usize,
    pub pruning: Pruning,
    pub offsets: OffsetAgg,
    /// Largest geometric frame offset probed (`kv_offset_max_frames`).
    pub offset_max_frames: usize,
    /// Zero-mean, unit-variance scores per row before ranking
    /// (`kv_normalize_scores`).
    pub normalize: bool,
}

impl TriConfig {
    /// The released `triattention_*.yaml`: half of a 12-frame window at
    /// 832×480 (1560 tokens a frame), every 3 frames, the last 3 frames kept,
    /// per (layer, head), mean over offsets up to 128 frames.
    pub fn released(budget_tokens: usize, block_frames: usize) -> Self {
        Self {
            budget_tokens,
            every_frames: block_frames,
            keep_last_frames: block_frames,
            pruning: Pruning::LayerPerHead,
            offsets: OffsetAgg::Mean,
            offset_max_frames: 128,
            normalize: true,
        }
    }

    /// The offsets probed: 1, 2, 4, … ≤ `offset_max_frames` (at least one).
    pub fn offset_count(&self) -> usize {
        let mut n = 0;
        let mut v = 1usize;
        while v <= self.offset_max_frames {
            n += 1;
            v *= 2;
        }
        n.max(1)
    }
}

/// The calibrated mean query per layer, head and frequency pair
/// (`calibration_stats_*.pt`: `q_mean_real`, `q_mean_imag`, `q_abs_mean`,
/// each `[layers, heads, head_dim / 2]`), collected pre-RoPE from the
/// model's queries. Domain-agnostic: one file per model.
#[derive(Debug, Clone, PartialEq)]
pub struct TriStats {
    pub layers: usize,
    pub heads: usize,
    /// `head_dim / 2`.
    pub freq: usize,
    pub q_re: Vec<f32>,
    pub q_im: Vec<f32>,
    pub q_abs: Vec<f32>,
}

impl TriStats {
    /// A converted stats file (`scripts/convert_triattention_stats.py`).
    pub fn load(path: &Path) -> Result<Self> {
        Self::from_source(SafetensorsDir::open(path)?, &path.display().to_string())
    }

    /// The released calibration of LongLive 1.0's generator
    /// (Wan2.1-T2V-1.3B; `assets/triattention/`, 277 KB, compiled in), so
    /// `--variant longlive-tri` needs no file beside the weights.
    pub fn longlive_1_3b() -> Result<Self> {
        const BYTES: &[u8] = include_bytes!(
            "../../../assets/triattention/longlive-1.3b-calibration-81f.safetensors"
        );
        Self::from_source(
            SafetensorsDir::from_bytes(BYTES.to_vec())?,
            "the built-in LongLive-1.3B calibration",
        )
    }

    fn from_source(f: SafetensorsDir, what: &str) -> Result<Self> {
        let (_, shape, _) = f.raw("q_mean_real")?;
        if shape.len() != 3 {
            return Err(Error::Weights(format!(
                "{what}: q_mean_real is {shape:?}, expected [layers, heads, freq]"
            )));
        }
        let (layers, heads, freq) = (shape[0], shape[1], shape[2]);
        use crate::weights::WeightSource;
        Ok(Self {
            layers,
            heads,
            freq,
            q_re: f.get("q_mean_real", &shape)?,
            q_im: f.get("q_mean_imag", &shape)?,
            q_abs: f.get("q_abs_mean", &shape)?,
        })
    }

    /// Stats of the given shape from a seed (the tiny models, `--synthetic`).
    pub fn synthetic(layers: usize, heads: usize, freq: usize, seed: u64) -> Self {
        let mut rng = crate::rng::Rng::new(seed);
        let n = layers * heads * freq;
        let q_re = rng.normal(n);
        let q_im = rng.normal(n);
        let extra = rng.uniform(n, 0.5);
        let q_abs = q_re
            .iter()
            .zip(&q_im)
            .zip(&extra)
            .map(|((r, i), e)| r.hypot(*i) + e.abs())
            .collect();
        Self {
            layers,
            heads,
            freq,
            q_re,
            q_im,
            q_abs,
        }
    }

    /// The stats must be the model's.
    pub fn check(&self, layers: usize, heads: usize, head_dim: usize) -> Result<()> {
        if (self.layers, self.heads, self.freq) != (layers, heads, head_dim / 2) {
            return Err(Error::Weights(format!(
                "TriAttention stats are for {} layers × {} heads × {} frequencies, the model has {layers} × {heads} × {}",
                self.layers,
                self.heads,
                self.freq,
                head_dim / 2
            )));
        }
        Ok(())
    }

    /// The device table, `[layers, 3, heads, freq]`: re, im, |q| rows per
    /// layer ([`layer_table_len`] values each).
    pub fn table(&self) -> Vec<f32> {
        let per = self.heads * self.freq;
        let mut t = Vec::with_capacity(3 * self.layers * per);
        for l in 0..self.layers {
            t.extend_from_slice(&self.q_re[l * per..][..per]);
            t.extend_from_slice(&self.q_im[l * per..][..per]);
            t.extend_from_slice(&self.q_abs[l * per..][..per]);
        }
        t
    }

    /// Values per layer in [`TriStats::table`].
    pub fn layer_table_len(&self) -> usize {
        3 * self.heads * self.freq
    }
}

/// Wan's per-axis RoPE frequencies as the kernels read them, `[head_dim /
/// 2]`: `1/θ^(j/count)` for the temporal pairs, then the height and width
/// pairs ([`crate::rope`]'s split, `(d − 4·(d/6)) / 2` temporal pairs).
pub fn omega(head_dim: usize, theta: f64) -> Vec<f32> {
    let (tc, hc, wc) = freq_split(head_dim);
    let axis =
        |count: usize| (0..count).map(move |j| (1.0 / theta.powf(j as f64 / count as f64)) as f32);
    axis(tc).chain(axis(hc)).chain(axis(wc)).collect()
}

/// Frequency pairs per axis `(t, h, w)` of a head.
pub fn freq_split(head_dim: usize) -> (usize, usize, usize) {
    let hw = 2 * (head_dim / 6);
    ((head_dim - 2 * hw) / 2, hw / 2, hw / 2)
}

/// One scoring call's geometry ([`crate::Backend::kv_tri_scores`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TriScore {
    /// Tokens per latent frame and the grid's width (a position is
    /// `frame · tpf + h · grid_w + w`).
    pub tpf: usize,
    pub grid_w: usize,
    /// Absolute position of the first scored row; row `r` is `pos0 + r`.
    pub pos0: usize,
    /// The frame after the last generated one.
    pub current_end_frame: usize,
    /// Offsets probed: `1, 2, …, 2^(offsets − 1)`.
    pub offsets: usize,
    /// Max over offsets instead of the mean.
    pub agg_max: bool,
}

/// The oracle of [`crate::Backend::kv_tri_scores`] for one layer: `k(h, r,
/// c)` reads channel `c` of scored row `r` of head `h`; `stats` is the
/// layer's `[3, heads, freq]` of [`TriStats::table`]; `omega` is
/// [`omega`]'s; out `[heads, rows]`.
pub fn scores_reference(
    k: impl Fn(usize, usize, usize) -> f32,
    heads: usize,
    rows: usize,
    head_dim: usize,
    stats: &[f32],
    omega: &[f32],
    g: &TriScore,
) -> Vec<f32> {
    let freq = head_dim / 2;
    let (tc, hc, _) = freq_split(head_dim);
    assert_eq!(stats.len(), 3 * heads * freq, "stats rows");
    assert_eq!(omega.len(), freq, "omega");
    let mut out = vec![0f32; heads * rows];
    for h in 0..heads {
        let q_re = &stats[h * freq..][..freq];
        let q_im = &stats[(heads + h) * freq..][..freq];
        let q_abs = &stats[(2 * heads + h) * freq..][..freq];
        for r in 0..rows {
            let pos = g.pos0 + r;
            let frame = (pos / g.tpf) as f32;
            let rem = pos % g.tpf;
            let (hh, ww) = ((rem / g.grid_w) as f32, (rem % g.grid_w) as f32);
            let delta0 = g.current_end_frame as f32 - frame;
            let mut base = [0f64; 32];
            let mut extra = 0f64;
            for f in 0..freq {
                let coord = if f < tc {
                    frame
                } else if f < tc + hc {
                    hh
                } else {
                    ww
                };
                let ang = coord * omega[f];
                let (sa, ca) = ang.sin_cos();
                let (kr, ki) = (k(h, r, 2 * f), k(h, r, 2 * f + 1));
                // k_pre = k_post · e^(−i·ang)
                let pr = kr * ca + ki * sa;
                let pi = ki * ca - kr * sa;
                let (qr, qi) = (q_re[f], q_im[f]);
                // q̄ · conj(k_pre)
                let phi = (qi * pr - qr * pi).atan2(qr * pr + qi * pi);
                let kabs = pr.hypot(pi);
                let qm = qr.hypot(qi);
                let amp = qm * kabs;
                extra += ((q_abs[f] - qm) * kabs) as f64;
                for (o, b) in base.iter_mut().enumerate().take(g.offsets) {
                    let phase = if f < tc {
                        (delta0 + (1u32 << o) as f32) * omega[f] + phi
                    } else {
                        phi
                    };
                    *b += (amp * phase.cos()) as f64;
                }
            }
            let combined = base[..g.offsets].iter().map(|b| (*b + extra) as f32);
            out[h * rows + r] = if g.agg_max {
                combined.fold(f32::NEG_INFINITY, f32::max)
            } else {
                combined.sum::<f32>() / g.offsets as f32
            };
        }
    }
    out
}

/// How a compression of `seq_len` valid rows splits them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    /// Protected sink rows at the front.
    pub sink: usize,
    /// Rows the dynamic region spans, right after the sink.
    pub dynamic_len: usize,
    /// Rows kept out of it.
    pub dynamic_keep: usize,
    /// Most recent rows kept whole.
    pub keep_last: usize,
    /// `sink + dynamic_keep + keep_last`.
    pub new_len: usize,
}

impl Budget {
    /// `_compress_*`'s arithmetic: the sink has priority over the tail, the
    /// tail over the dynamic region.
    pub fn new(cfg: &TriConfig, seq_len: usize, sink_tokens: usize, tpf: usize) -> Self {
        let keep_count = cfg.budget_tokens.min(seq_len);
        let mut keep_last = keep_count.min(cfg.keep_last_frames * tpf);
        let sink = sink_tokens.min(seq_len);
        if sink + keep_last > keep_count {
            keep_last = keep_count - sink;
        }
        let dynamic_len = seq_len.saturating_sub(keep_last + sink);
        let dynamic_keep = keep_count.saturating_sub(keep_last + sink);
        Self {
            sink,
            dynamic_len,
            dynamic_keep,
            keep_last,
            new_len: sink + dynamic_keep + keep_last,
        }
    }
}

/// The rows a compression keeps: `keep[l]` is `[heads, new_len]` slot
/// indices (one entry for every layer with `PerHead`), each row sorted.
/// `scores` is `[layers, heads, dynamic_len]` as the device op wrote them.
pub fn plan_keep(
    cfg: &TriConfig,
    b: &Budget,
    scores: &[f32],
    layers: usize,
    heads: usize,
    seq_len: usize,
) -> Vec<Vec<u32>> {
    // Nothing is ranked when the sink and the tail fill the budget: the
    // caller may then pass no scores at all.
    let t = if b.dynamic_keep > 0 { b.dynamic_len } else { 0 };
    assert_eq!(scores.len(), layers * heads * t, "scores shape");
    let normalise = |row: &[f32]| -> Vec<f32> {
        if !cfg.normalize || row.is_empty() {
            return row.to_vec();
        }
        let n = row.len() as f32;
        let mean = row.iter().sum::<f32>() / n;
        let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
        let std = var.sqrt().max(1e-6);
        row.iter().map(|x| (x - mean) / std).collect()
    };
    let rows: Vec<Vec<f32>> = (0..layers * heads)
        .map(|i| normalise(&scores[i * t..][..t]))
        .collect();
    let topk = |row: &[f32]| -> Vec<u32> {
        let mut idx: Vec<u32> = (0..row.len() as u32).collect();
        // Highest first; equal scores keep the lower index first.
        idx.sort_by(|&a, &b| {
            row[b as usize]
                .partial_cmp(&row[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        idx.truncate(b.dynamic_keep);
        idx
    };
    let assemble = |picks: Vec<u32>| -> Vec<u32> {
        let mut keep: Vec<u32> = (0..b.sink as u32).collect();
        keep.extend(picks.into_iter().map(|i| i + b.sink as u32));
        keep.extend((seq_len - b.keep_last) as u32..seq_len as u32);
        keep.sort_unstable();
        debug_assert_eq!(keep.len(), b.new_len);
        keep
    };
    let pick = |row: &[f32]| {
        if b.dynamic_keep > 0 && t > 0 {
            topk(row)
        } else {
            Vec::new()
        }
    };
    match cfg.pruning {
        Pruning::LayerPerHead => (0..layers)
            .map(|l| {
                (0..heads)
                    .flat_map(|h| assemble(pick(&rows[l * heads + h])))
                    .collect()
            })
            .collect(),
        Pruning::PerHead { layer_max } => {
            let keep: Vec<u32> = (0..heads)
                .flat_map(|h| {
                    let agg: Vec<f32> = (0..t)
                        .map(|i| {
                            let it = (0..layers).map(|l| rows[l * heads + h][i]);
                            if layer_max {
                                it.fold(f32::NEG_INFINITY, f32::max)
                            } else {
                                it.sum::<f32>() / layers as f32
                            }
                        })
                        .collect();
                    assemble(pick(&agg))
                })
                .collect();
            vec![keep]
        }
    }
}

/// The oracle of [`crate::Backend::kv_gather`]: `dst[h, j] = src[h, keep[h ·
/// n + j]]` over `[heads, stride, d]` rows.
pub fn gather_reference(
    src: &[f32],
    heads: usize,
    stride: usize,
    d: usize,
    keep: &[u32],
    n: usize,
) -> Vec<f32> {
    let mut dst = vec![0f32; heads * stride * d];
    for h in 0..heads {
        for j in 0..n {
            let r = keep[h * n + j] as usize;
            dst[(h * stride + j) * d..][..d].copy_from_slice(&src[(h * stride + r) * d..][..d]);
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_built_in_calibration_is_longlive_1_3b() {
        let s = TriStats::longlive_1_3b().unwrap();
        assert_eq!((s.layers, s.heads, s.freq), (30, 12, 64));
        s.check(30, 12, 128).unwrap();
        assert!(s.check(30, 12, 64).is_err());
        assert_eq!(s.q_abs.len(), 30 * 12 * 64);
        assert!(s.q_abs.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(
            s.q_re
                .iter()
                .zip(&s.q_im)
                .zip(&s.q_abs)
                .all(|((r, i), a)| r.hypot(*i) <= a * (1.0 + 1e-5))
        );
    }

    #[test]
    fn offsets_are_powers_of_two_up_to_the_maximum() {
        let mut c = TriConfig::released(9360, 3);
        assert_eq!(c.offset_count(), 8);
        c.offset_max_frames = 4;
        assert_eq!(c.offset_count(), 3);
        c.offset_max_frames = 0;
        assert_eq!(c.offset_count(), 1);
    }

    #[test]
    fn omega_follows_the_rope_split() {
        let w = omega(128, 10000.0);
        assert_eq!(w.len(), 64);
        assert_eq!(freq_split(128), (22, 21, 21));
        assert_eq!(w[0], 1.0);
        assert!((w[1] - (1.0 / 10000f64.powf(1.0 / 22.0)) as f32).abs() < 1e-7);
        assert_eq!(w[22], 1.0);
        assert_eq!(w[43], 1.0);
        assert_eq!(freq_split(12), (2, 2, 2));
    }

    #[test]
    fn the_released_budget_keeps_only_sink_and_tail_with_a_three_frame_sink() {
        // triattention_120f.yaml: 9360 of 18720 tokens, sink 3, last 3.
        let b = Budget::new(&TriConfig::released(9360, 3), 14040, 3 * 1560, 1560);
        assert_eq!(b.sink, 4680);
        assert_eq!(b.keep_last, 4680);
        assert_eq!(b.dynamic_keep, 0);
        assert_eq!(b.new_len, 9360);
        // triattention_interactive.yaml: sink 1 leaves 3120 to the scores.
        let b = Budget::new(&TriConfig::released(9360, 3), 14040, 1560, 1560);
        assert_eq!((b.dynamic_len, b.dynamic_keep), (7800, 3120));
    }

    #[test]
    fn plan_keep_breaks_ties_to_the_lower_index_and_sorts() {
        let cfg = TriConfig {
            normalize: false,
            ..TriConfig::released(5, 1)
        };
        // seq 8, sink 1, last 1 (tpf 1): dynamic rows 1..7, keep 3 of 6.
        let b = Budget::new(&cfg, 8, 1, 1);
        assert_eq!((b.dynamic_len, b.dynamic_keep, b.new_len), (6, 3, 5));
        let scores = [0.0, 2.0, 2.0, 1.0, 5.0, 2.0];
        let keep = plan_keep(&cfg, &b, &scores, 1, 1, 8);
        assert_eq!(keep, vec![vec![0, 2, 3, 5, 7]]);
    }
}
