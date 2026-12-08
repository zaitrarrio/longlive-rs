//! Causal (Self-Forcing style) generation: the DiT run block by block over a
//! per-layer K/V cache, so a video of any length is generated in pieces with
//! memory fixed by the cache size, not the video length.
//!
//! Per block of `block_frames` latent frames (Self-Forcing: 3): noise, the
//! few-step DMD denoise (each step one forward that writes this block's keys
//! and values into the cache and attends to the cache), then one forward on
//! the clean result at timestep 0 that rewrites the block's cache entries
//! with clean keys/values for the blocks after it. Within a block attention
//! is full; across blocks it is causal (a block only sees the cache).
//!
//! The cache keeps `sink_frames` first frames forever and a rolling window of
//! the most recent frames up to `cap_frames` in all (LongLive's "frame sink +
//! short window"). It is a ring: attention does not care about key order and
//! RoPE is applied before a key is stored, so an evicted slot is simply
//! overwritten instead of shifting the cache (WebGPU cannot copy a buffer
//! onto itself). Checked against strobe's PyTorch `causal_forward`
//! (tests/hf_parity.rs, scripts/reference/make_causal_fixture.py).
//!
//! LongLive (NVlabs) runs on the same ring, with three additions:
//!
//! * **Protected sinks.** The first `sink_frames` frames are never evicted
//!   (LongLive's global sink). LongLive 2.0's multi-shot sink *pins* the
//!   first chunk of every new shot ([`KvCache::pin`]): once every older
//!   non-sink frame has left the cache the pinned frames are protected like
//!   the sink, until the next shot's pin replaces them (they are then the
//!   oldest unprotected frames and leave first). Eviction is always "oldest
//!   unprotected frame", which on a ring is the reference's roll of the
//!   buffer past its protected prefix (`wan_5b/modules/causal_model.py`).
//! * **Prompt-switch recache** (LongLive 1.0's interactive mode,
//!   [`CausalRollout::switch_prompt`]): the last `min(cap, done)` clean
//!   frames run again at t = 0 under the new prompt; frames that hold a slot
//!   rewrite their keys / values, except the sink once the recache does not
//!   start at frame 0 ([`KvCache::begin_recache`]).
//! * **Block-relative RoPE** ([`Memory::Relative`], LongLive 1.0's
//!   Infinity-RoPE variant): keys are stored without RoPE and rotated on
//!   every forward at their rank among the cached frames (`[sink | window]`
//!   in time order), queries at the last ranks, so positions never grow.
//!
//! The sampler is either the DMD re-noise ladder (Self-Forcing, LongLive 1.0)
//! or UniPC (LongLive 2.0, [`longlive_core::unipc`]), with optional CFG over a
//! second cache under a negative prompt, an I2V first frame clamped at t = 0
//! and, with `independent_first_frame`, a one-frame first block.
//!
//! [`Memory::MemRope`] is History Forcing's long-video memory (MemRoPE):
//! the cache is laid out `[sink | long EMA | short EMA | recent | block]`
//! in slot order, keys are stored without RoPE and rotated at their slot
//! index on every forward (block-relative RoPE: the current block's queries
//! sit at the last slots, so positions never grow), and the frames a new
//! block evicts from the front of the recent window are averaged (over all
//! their tokens, per head and channel) into the two memory frames,
//! `m ← α·mean + (1 − α)·m` with α 0.01 (long) and 0.1 (short); the first
//! eviction sets both to the mean. Checked against MemRoPE's PyTorch
//! attention (`scripts/reference/make_memrope_fixture.py`).

use crate::dit::{Prompt, StepMods, WanDit, Workspace};
use longlive_core::{
    Backend, Error, Result,
    rng::{Noise, Rng},
    rope::rope_table_at,
    triattn::{Budget, TriConfig, TriScore, TriStats, omega, plan_keep},
    unipc::{UniPc, UniPcSchedule},
};
use std::collections::HashMap;
use std::sync::Arc;

/// What the cache keeps once it is full.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Memory {
    /// A sink and a rolling window of the most recent frames, keys rotated
    /// at their absolute frame before they are stored (Self-Forcing,
    /// LongLive).
    Window,
    /// MemRoPE (History Forcing): a sink, two EMA memory frames and a
    /// recent window, keys rotated at their slot index on every forward.
    MemRope { alpha_long: f32, alpha_short: f32 },
    /// The window ring with block-relative RoPE (LongLive 1.0's
    /// Infinity-RoPE, `causal_model_infinity.py`): keys stored unrotated and
    /// rotated at their rank among the cached frames on every forward.
    Relative,
}

/// How a block is denoised.
#[derive(Debug, Clone, PartialEq)]
pub enum Sampler {
    /// Few-step DMD: `x0 = x − σ·v`, re-noised to the next σ with fresh
    /// noise ([`CausalConfig::timesteps`]; Self-Forcing, LongLive 1.0).
    Dmd,
    /// UniPC (order 2, bh2) on `steps` sigmas shifted by `shift`, a fresh
    /// scheduler per block (LongLive 2.0, LongLive-Plug).
    UniPc { steps: usize, shift: f64 },
}

/// The rollout's shape and schedule.
#[derive(Debug, Clone)]
pub struct CausalConfig {
    /// Latent frames generated per block.
    pub block_frames: usize,
    /// Latent frames the cache holds, sink and current block included.
    pub cap_frames: usize,
    /// First latent frames kept in the cache for the whole video.
    pub sink_frames: usize,
    /// DiT timesteps of the few-step denoise, in order; σ = t / 1000.
    pub timesteps: Vec<f32>,
    /// Store the K/V cache as 16-bit values where the backend can
    /// ([`Backend::kv_caps`]): half the cache memory (phones), f16 rounding
    /// of keys and values. Ignored where unsupported, and with MemRoPE (its
    /// `kv_ema` / `rope_heads` / shifts work on f32 caches).
    pub half_kv: bool,
    /// The LongLive 2.0 NVFP4 release's 4-bit K/V cache (`kv_quant`): cached
    /// keys and values stored as FourOverSix NVFP4, one maximum per
    /// `block_frames` chunk of a forward, decoded to the activations'
    /// precision for each forward while the forward's own block attends to
    /// itself unrounded ([`Backend::kv4_store`] / [`Backend::kv4_load`]).
    /// Window cache only, `head_dim % 64 == 0`.
    pub kv_quant: bool,
    /// The cache policy once it is full.
    pub memory: Memory,
    pub sampler: Sampler,
    /// LongLive 2.0's `independent_first_frame` (`configs/inference_i2v.yaml`;
    /// off in the T2V `inference.yaml`): with an image the first block's
    /// frame 0 is clamped to the image latent at t = 0; without one the
    /// rollout starts with a one-frame block.
    pub independent_first_frame: bool,
    /// Pin the first chunk of every new shot as a shot sink (LongLive 2.0's
    /// `multi_shot_sink`).
    pub shot_sink: bool,
    /// Temporal RoPE offset added per shot (`multi_shot_rope_offset`, φ):
    /// shot i runs at `frame + i·φ`.
    pub shot_rope_offset: f32,
    /// On a scene cut, forget every non-sink frame before the cut chunk's
    /// clean rewrite (`shot_clean_recache`; off in the release).
    pub shot_clean_recache: bool,
    /// Classifier-free guidance scale; 1 runs one forward per step.
    pub guidance_scale: f32,
    /// A new shot without a cut recaches the window under the new prompt
    /// ([`CausalRollout::switch_prompt`], LongLive 1.0's interactive mode);
    /// LongLive 2.0 marks shots with cuts instead and only switches the text.
    pub switch_recache: bool,
    /// TriAttention's KV compression of the window ([`KvCompress`]): after
    /// every `every_frames` generated frames (and after a recache) a cache
    /// past the token budget is pruned to it with the calibrated
    /// trigonometric score. Window cache only, no 4-bit cache, no shot sinks.
    pub tri: Option<KvCompress>,
}

/// TriAttention (Mao et al., `WeianMao/triattention`, `longlive/
/// kv_compression.py`) on LongLive 1.0's window: the config and the model's
/// calibrated query statistics ([`longlive_core::triattn`]).
#[derive(Debug, Clone)]
pub struct KvCompress {
    pub cfg: TriConfig,
    pub stats: Arc<TriStats>,
}

impl CausalConfig {
    /// Self-Forcing's DMD checkpoint (Wan2.1-T2V-1.3B): 3-frame blocks, the
    /// 4-step list 1000 / 750 / 500 / 250 warped onto the shift-5 flow
    /// schedule (`timesteps[1000 − step]`), and LongLive's 3-frame sink with a
    /// 12-frame cache.
    pub fn self_forcing() -> Self {
        let warp = |step: f64| {
            // σ = linspace(1, 1/1000, 1000)[1000 − step], shifted by 5.
            let i = 1000.0 - step;
            let s = 1.0 - i * (1.0 - 1.0 / 1000.0) / 999.0;
            let s = 5.0 * s / (1.0 + 4.0 * s);
            (s * 1000.0) as f32
        };
        Self {
            block_frames: 3,
            cap_frames: 12,
            sink_frames: 3,
            timesteps: [1000.0, 750.0, 500.0, 250.0].map(warp).to_vec(),
            half_kv: false,
            kv_quant: false,
            tri: None,
            memory: Memory::Window,
            sampler: Sampler::Dmd,
            independent_first_frame: false,
            shot_sink: false,
            shot_rope_offset: 0.0,
            shot_clean_recache: false,
            guidance_scale: 1.0,
            switch_recache: true,
        }
    }

    /// LongLive 1.0 (`configs/longlive_inference.yaml`): Self-Forcing's
    /// rollout with the LongLive generator: 3-frame blocks, a 12-frame window
    /// (`local_attn_size`) with a 3-frame global sink, DMD steps 1000 / 750 /
    /// 500 / 250 warped onto shift 5, `context_noise` 0.
    pub fn longlive() -> Self {
        Self::self_forcing()
    }

    /// LongLive 1.0's Infinity-RoPE variant
    /// (`longlive_inference_infinity.yaml`, `use_infinite_attention`).
    pub fn longlive_infinity() -> Self {
        Self {
            memory: Memory::Relative,
            ..Self::longlive()
        }
    }

    /// LongLive 2.0 (`configs/inference.yaml`, Wan2.2-TI2V-5B): 8-frame
    /// blocks, a 32-frame window with an 8-frame global sink, multi-shot
    /// sinks with RoPE offset 8 per shot, 4 UniPC steps at shift 5, CFG off,
    /// whole blocks from frame 0 (`independent_first_frame` off: the model
    /// was trained on 8-frame chunks, and a one-frame first block made every
    /// T2V clip cartoon-like with speckles building up block by block,
    /// `docs/runs/2026-12-06-runpod-pro6000-real-weights`).
    pub fn longlive2() -> Self {
        Self {
            block_frames: 8,
            cap_frames: 32,
            sink_frames: 8,
            timesteps: Vec::new(),
            half_kv: false,
            kv_quant: false,
            tri: None,
            memory: Memory::Window,
            sampler: Sampler::UniPc {
                steps: 4,
                shift: 5.0,
            },
            independent_first_frame: false,
            shot_sink: true,
            shot_rope_offset: 8.0,
            shot_clean_recache: false,
            guidance_scale: 1.0,
            switch_recache: false,
        }
    }

    /// The LongLive 2.0 NVFP4 releases (`configs/nvfp4/inference_nvfp4.yaml`,
    /// Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S4 / -S2): the 2.0 rollout
    /// with `sampling_steps` 4 (S4) or 2 (S2) and the 4-bit K/V cache.
    pub fn longlive2_nvfp4(steps: usize) -> Self {
        Self {
            sampler: Sampler::UniPc { steps, shift: 5.0 },
            kv_quant: true,
            ..Self::longlive2()
        }
    }

    /// LongLive 2.0 I2V (`configs/inference_i2v.yaml`): the T2V rollout with
    /// `independent_first_frame`, frame 0 of the first block held at the
    /// image latent.
    pub fn longlive2_i2v() -> Self {
        Self {
            independent_first_frame: true,
            ..Self::longlive2()
        }
    }

    /// History Forcing's DMD checkpoint (the same Wan2.1-T2V-1.3B causal
    /// generator and 4-step schedule as Self-Forcing) with its MemRoPE
    /// memory: a 12-frame cache of 3 sink frames, a long and a short EMA
    /// frame (α 0.01 / 0.1), 4 recent frames and the 3-frame block
    /// (`configs/long_video/inference.yaml`).
    pub fn history_forcing() -> Self {
        Self {
            memory: Memory::MemRope {
                alpha_long: 0.01,
                alpha_short: 0.1,
            },
            // A MemRoPE cache holds averages, not frames: nothing to recache.
            switch_recache: false,
            ..Self::self_forcing()
        }
    }

    /// Set the cache size and sink, in latent frames.
    pub fn cache_frames(&mut self, cap: usize, sink: usize) -> &mut Self {
        self.cap_frames = cap;
        self.sink_frames = sink;
        self
    }
}

/// One run of consecutive block frames stored in consecutive cache slots.
#[derive(Debug, Clone, Copy)]
struct Run {
    /// First frame within the block.
    from: usize,
    /// First cache slot.
    slot: usize,
    frames: usize,
}

/// Per-layer K/V cache, `[heads, cap_frames · tokens_per_frame, head_dim]`.
pub struct KvCache<B: Backend> {
    k: Vec<B::Buf>,
    v: Vec<B::Buf>,
    /// The valid prefix packed with its own stride while the cache fills,
    /// for backends whose attention cannot read a cache in place.
    pack: Option<(B::Buf, B::Buf)>,
    /// Attention reads the cache in place ([`Backend::attention_kv`]).
    strided: bool,
    /// 16-bit storage.
    half: bool,
    heads: usize,
    head_dim: usize,
    tpf: usize,
    cap: usize,
    sink: usize,
    /// Absolute latent frame held by each slot.
    slot_frame: Vec<Option<usize>>,
    runs: Vec<Run>,
    block_frames: usize,
    last_start: Option<usize>,
    memory: Memory,
    /// MemRoPE: valid frames (a prefix of the slots), the current block's
    /// first slot, whether the memory frames hold an EMA yet, and the key
    /// RoPE table for slot positions `0..cap`.
    valid: usize,
    block_slot: usize,
    ema_ready: bool,
    key_rope: Option<(B::Buf, B::Buf)>,
    /// The pinned shot sink, if any.
    pin: Option<Pin>,
    /// [`Memory::Relative`]: the host RoPE rows of positions `0..cap`
    /// (`[cap · tpf, head_dim / 2]` cos then sin), from which the per-slot
    /// key table is rebuilt whenever the slots change.
    rel_bank: Option<(Vec<f32>, Vec<f32>)>,
    /// The rank each slot's key was last rotated at (Relative), to skip
    /// re-uploading an unchanged table.
    rel_ranks: Vec<Option<usize>>,
    /// The 4-bit cache ([`CausalConfig::kv_quant`]); `k` / `v` are then empty.
    kv4: Option<Kv4Cache<B>>,
    /// TriAttention's compressed window ([`CausalConfig::tri`]): the cache
    /// is then a token prefix, not frame slots.
    tri: Option<TriState<B>>,
}

/// [`CausalConfig::tri`]'s state. The valid rows are the prefix `[0,
/// valid)` of every layer's cache (the reference's `local_end_index`), the
/// current block's rows right after them until [`KvCache::end_block`]
/// commits them; a roll evicts the oldest non-sink rows (the reference's
/// `roll_and_insert`), a compression gathers the kept rows into `spare` and
/// swaps it in. Positions are "tail-anchored" like `_sync_position_state`:
/// the last valid row sits at `current_end_frame · tpf − 1` and the dynamic
/// region counts back from it contiguously, whatever rows earlier
/// compressions removed (the reference rebuilds its position state from
/// scratch on every call, with that same assumption).
struct TriState<B: Backend> {
    cfg: TriConfig,
    /// `[layers, 3, heads, freq]` ([`TriStats::table`]).
    stats: B::Buf,
    layer_len: usize,
    /// Per-frequency RoPE rates and the token grid's width
    /// ([`KvCache::set_tri_geometry`]).
    omega: Option<B::Buf>,
    grid_w: Option<usize>,
    /// One K/V-sized buffer the gathers write into.
    spare: B::Buf,
    /// Committed rows.
    valid: usize,
    /// Rows the current block adds when committed.
    pending: usize,
    /// The current forward's store: `(block row offset, cache row, rows)`.
    write: (usize, usize, usize),
    last_compressed_frame: usize,
    layers: usize,
}

/// [`CausalConfig::kv_quant`]'s storage: per layer one word buffer of K and
/// one of V ([`longlive_core::quant::Kv4Layout`] over `[heads, cap · tpf,
/// head_dim]`), and one shared full-precision scratch K / V the forward
/// attends to (the decoded cache with the current block written in raw).
struct Kv4Cache<B: Backend> {
    k: Vec<B::Buf>,
    v: Vec<B::Buf>,
    scratch: (B::Buf, B::Buf),
    /// Frames sharing one maximum (`block_frames`).
    unit: usize,
}

/// One block's keys and values in every layer, `[heads, frames · tpf,
/// head_dim]` each, keys rotated at the frame they were written at:
/// Agentic LongLive's memory block (`_Engine.write_block` returns one,
/// `load_blocks` puts them in the cache).
pub struct KvBlock<B: Backend> {
    k: Vec<B::Buf>,
    v: Vec<B::Buf>,
    frames: usize,
    tpf: usize,
    heads: usize,
    head_dim: usize,
    /// The temporal RoPE position of its first frame.
    position: usize,
}

impl<B: Backend> KvBlock<B> {
    /// Latent frames held.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// The RoPE frame the block was written at.
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn layers(&self) -> usize {
        self.k.len()
    }

    /// Layer `li`'s keys, `[heads, frames · tpf, head_dim]`.
    pub fn k(&self, li: usize) -> &B::Buf {
        &self.k[li]
    }

    /// Layer `li`'s values, `[heads, frames · tpf, head_dim]`.
    pub fn v(&self, li: usize) -> &B::Buf {
        &self.v[li]
    }
}

/// A pinned shot sink: frames `start .. start + len`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Pin {
    start: usize,
    len: usize,
    /// A pinned frame was evicted before the pin reached the front (the
    /// reference's floating pin rolled past its protected prefix): the rest
    /// is no longer protected.
    broken: bool,
}

impl<B: Backend> KvCache<B> {
    pub fn new(
        be: &B,
        layers: usize,
        heads: usize,
        head_dim: usize,
        tpf: usize,
        cfg: &CausalConfig,
    ) -> Result<Self> {
        if cfg.cap_frames < cfg.sink_frames + cfg.block_frames {
            return Err(Error::Geometry(format!(
                "cache of {} frames cannot hold a {}-frame sink and a {}-frame block",
                cfg.cap_frames, cfg.sink_frames, cfg.block_frames
            )));
        }
        if let Memory::MemRope { .. } = cfg.memory
            && cfg.cap_frames < cfg.sink_frames + 2 + cfg.block_frames
        {
            return Err(Error::Geometry(format!(
                "MemRoPE cache of {} frames cannot hold a {}-frame sink, two memory frames and a {}-frame block",
                cfg.cap_frames, cfg.sink_frames, cfg.block_frames
            )));
        }
        let n = heads * cfg.cap_frames * tpf * head_dim;
        let (strided, can_half) = be.kv_caps(head_dim);
        let memrope = matches!(cfg.memory, Memory::MemRope { .. } | Memory::Relative);
        // MemRoPE's ops (kv_ema, rope_heads, the recent-window shift) and the
        // relative key rotation read the cache as f32 (bf16 on CUDA): no
        // 16-bit cache there.
        let half = cfg.half_kv && can_half && !memrope;
        let kv4 = if cfg.kv_quant {
            if cfg.memory != Memory::Window {
                return Err(Error::Geometry(
                    "the 4-bit K/V cache needs the window cache (no MemRoPE / Infinity-RoPE)"
                        .into(),
                ));
            }
            if !head_dim.is_multiple_of(64) {
                return Err(Error::Geometry(format!(
                    "the 4-bit K/V cache needs head_dim % 64 == 0, got {head_dim}"
                )));
            }
            let words = longlive_core::quant::kv4_words(heads, cfg.cap_frames * tpf, head_dim);
            Some(Kv4Cache {
                k: (0..layers).map(|_| be.alloc_words(words)).collect(),
                v: (0..layers).map(|_| be.alloc_words(words)).collect(),
                scratch: (be.alloc(n), be.alloc(n)),
                unit: cfg.block_frames.max(1),
            })
        } else {
            None
        };
        let per_layer = if kv4.is_some() { 0 } else { layers };
        let tri = match &cfg.tri {
            None => None,
            Some(t) => {
                if cfg.memory != Memory::Window {
                    return Err(Error::Geometry(
                        "TriAttention's KV compression needs the window cache (no MemRoPE / Infinity-RoPE)"
                            .into(),
                    ));
                }
                if kv4.is_some() {
                    return Err(Error::Geometry(
                        "TriAttention's KV compression works on the full-precision cache (no 4-bit K/V cache)"
                            .into(),
                    ));
                }
                if t.cfg.budget_tokens >= cfg.cap_frames * tpf {
                    return Err(Error::Geometry(format!(
                        "TriAttention budget of {} tokens is not below the {}-frame window ({} tokens): nothing would be compressed",
                        t.cfg.budget_tokens,
                        cfg.cap_frames,
                        cfg.cap_frames * tpf
                    )));
                }
                if t.cfg.offset_count() > 8 {
                    return Err(Error::Geometry(format!(
                        "TriAttention offset_max_frames {} probes more than 8 offsets",
                        t.cfg.offset_max_frames
                    )));
                }
                if !head_dim.is_multiple_of(2) {
                    return Err(Error::Geometry(format!(
                        "TriAttention needs an even head_dim, got {head_dim}"
                    )));
                }
                t.stats.check(layers, heads, head_dim)?;
                Some(TriState {
                    cfg: t.cfg.clone(),
                    stats: be.upload_table(&t.stats.table()),
                    layer_len: t.stats.layer_table_len(),
                    omega: None,
                    grid_w: None,
                    spare: be.alloc_kv(n, half),
                    valid: 0,
                    pending: 0,
                    write: (0, 0, 0),
                    last_compressed_frame: 0,
                    layers,
                })
            }
        };
        Ok(Self {
            k: (0..per_layer).map(|_| be.alloc_kv(n, half)).collect(),
            v: (0..per_layer).map(|_| be.alloc_kv(n, half)).collect(),
            // MemRoPE always needs a scratch (rotated keys, the shift).
            pack: (kv4.is_none() && (!strided || memrope)).then(|| (be.alloc(n), be.alloc(n))),
            strided,
            half,
            heads,
            head_dim,
            tpf,
            cap: cfg.cap_frames,
            sink: cfg.sink_frames,
            slot_frame: vec![None; cfg.cap_frames],
            runs: Vec::new(),
            block_frames: 0,
            last_start: None,
            memory: cfg.memory,
            valid: 0,
            block_slot: 0,
            ema_ready: false,
            key_rope: None,
            pin: None,
            rel_bank: None,
            rel_ranks: vec![None; cfg.cap_frames],
            kv4,
            tri,
        })
    }

    /// TriAttention's token geometry: the grid's width (a token's `(h, w)`
    /// within its frame) and the DiT's RoPE theta, from which the
    /// per-frequency rates are built ([`omega`]). Required before the first
    /// compression; a no-op without [`CausalConfig::tri`].
    pub fn set_tri_geometry(&mut self, be: &B, grid_w: usize, rope_theta: f64) {
        if let Some(t) = self.tri.as_mut() {
            assert_eq!(
                grid_w * (self.tpf / grid_w),
                self.tpf,
                "grid width divides tokens per frame"
            );
            t.omega = Some(be.upload_table(&omega(self.head_dim, rope_theta)));
            t.grid_w = Some(grid_w);
        }
    }

    /// Whether the window is TriAttention-compressed.
    pub fn compresses(&self) -> bool {
        self.tri.is_some()
    }

    /// Valid rows of a compressed cache (`local_end_index`), the current
    /// block's included.
    pub fn valid_tokens(&self) -> Option<usize> {
        self.tri.as_ref().map(|t| t.valid + t.pending)
    }

    /// Whether keys are stored without RoPE and rotated at their slot on
    /// every forward (MemRoPE); `head_split` then leaves K unrotated.
    pub fn rotates_keys(&self) -> bool {
        matches!(self.memory, Memory::MemRope { .. } | Memory::Relative)
    }

    /// [`Memory::Relative`]: the RoPE table of positions `0..cap`
    /// (`rope_table(cfg, (cap, gh, gw), 0)`), kept on the host; the key
    /// table is rebuilt from it per slot as frames come and go.
    pub fn set_relative_bank(&mut self, cos: Vec<f32>, sin: Vec<f32>) {
        assert_eq!(cos.len(), self.cap * self.tpf * self.head_dim / 2);
        self.rel_bank = Some((cos, sin));
        self.rel_ranks = vec![None; self.cap];
    }

    /// Each slot's rank among the cached frames in time order (the
    /// Infinity-RoPE position of its key).
    fn slot_ranks(&self) -> Vec<Option<usize>> {
        let mut order: Vec<(usize, usize)> = self
            .slot_frame
            .iter()
            .enumerate()
            .filter_map(|(s, f)| f.map(|f| (f, s)))
            .collect();
        order.sort_unstable();
        let mut r = vec![None; self.cap];
        for (rank, (_, s)) in order.into_iter().enumerate() {
            r[s] = Some(rank);
        }
        r
    }

    /// Rebuild and upload the per-slot key table when the ranks changed.
    fn refresh_relative(&mut self, be: &B) {
        let Some((bc, bs)) = &self.rel_bank else {
            return;
        };
        let ranks = self.slot_ranks();
        if ranks == self.rel_ranks && self.key_rope.is_some() {
            return;
        }
        let row = self.tpf * self.head_dim / 2;
        let (mut cos, mut sin) = (vec![0f32; self.cap * row], vec![0f32; self.cap * row]);
        for (s, r) in ranks.iter().enumerate() {
            if let Some(r) = r {
                cos[s * row..][..row].copy_from_slice(&bc[r * row..][..row]);
                sin[s * row..][..row].copy_from_slice(&bs[r * row..][..row]);
            }
        }
        self.key_rope = Some((be.upload_table(&cos), be.upload_table(&sin)));
        self.rel_ranks = ranks;
    }

    /// Pin frames `start .. start + len` as the shot sink (replacing any
    /// earlier pin). They are protected once no older non-sink frame is
    /// left in the cache.
    pub fn pin(&mut self, start: usize, len: usize) {
        self.pin = Some(Pin {
            start,
            len,
            broken: false,
        });
    }

    /// Forget every frame past the sink (LongLive 2.0's
    /// `shot_clean_recache`); the next [`KvCache::begin_block`] allocates
    /// afresh.
    pub fn forget_after_sink(&mut self) {
        for f in &mut self.slot_frame {
            if f.is_some_and(|f| f >= self.sink) {
                *f = None;
            }
        }
        self.pin = None;
        self.last_start = None;
        self.runs.clear();
    }

    /// Empty the cache (Agentic LongLive's `reset_cache`): every slot, the
    /// pin, MemRoPE's memory.
    pub fn reset(&mut self) {
        self.slot_frame.iter_mut().for_each(|f| *f = None);
        self.pin = None;
        self.last_start = None;
        self.runs.clear();
        self.block_frames = 0;
        self.valid = 0;
        self.block_slot = 0;
        self.ema_ready = false;
        self.rel_ranks = vec![None; self.cap];
        if let Some(t) = self.tri.as_mut() {
            t.valid = 0;
            t.pending = 0;
            t.write = (0, 0, 0);
            t.last_compressed_frame = 0;
        }
    }

    /// Agentic LongLive's `load_blocks` on the ring: empty the cache, then
    /// block `j`'s K/V into the slots after the blocks before it, as frames
    /// numbered from 0 in that order (the release's buffer order, which is
    /// also its eviction order: the first `sink_frames` are the global
    /// sink, the rest leave oldest first). The keys keep the RoPE they were
    /// written with.
    pub fn load_blocks(&mut self, be: &B, blocks: &[&KvBlock<B>]) -> Result<()> {
        self.check_blocks_op()?;
        let total: usize = blocks.iter().map(|b| b.frames).sum();
        if total > self.cap {
            return Err(Error::Geometry(format!(
                "{total} memory frames do not fit a {}-frame cache",
                self.cap
            )));
        }
        for (j, b) in blocks.iter().enumerate() {
            if (b.layers(), b.heads, b.head_dim, b.tpf)
                != (self.k.len(), self.heads, self.head_dim, self.tpf)
            {
                return Err(Error::Geometry(format!(
                    "memory block {j} is {} layers × {} heads × {} channels at {} tokens per frame, the cache {} × {} × {} at {}",
                    b.layers(),
                    b.heads,
                    b.head_dim,
                    b.tpf,
                    self.k.len(),
                    self.heads,
                    self.head_dim,
                    self.tpf
                )));
            }
        }
        self.reset();
        let (tpf, stride) = (self.tpf, self.cap * self.tpf);
        let mut at = 0;
        for b in blocks {
            let rows = b.frames * tpf;
            for li in 0..self.k.len() {
                for (src, dst) in [(&b.k[li], &self.k[li]), (&b.v[li], &self.v[li])] {
                    be.kv_store(
                        src,
                        rows,
                        0,
                        rows,
                        self.heads,
                        self.head_dim,
                        dst,
                        at * tpf,
                        stride,
                        self.half,
                    );
                }
            }
            for f in at..at + b.frames {
                self.slot_frame[f] = Some(f);
            }
            at += b.frames;
        }
        Ok(())
    }

    /// The K/V of cached frames `start .. start + frames` (one run of
    /// slots) as a block written at RoPE frame `position`.
    pub fn read_block(
        &self,
        be: &B,
        start: usize,
        frames: usize,
        position: usize,
    ) -> Result<KvBlock<B>> {
        self.check_blocks_op()?;
        if self.half {
            return Err(Error::Geometry(
                "memory blocks are read from an f32 cache (half_kv off)".into(),
            ));
        }
        let runs = self.runs_for(start, frames, false);
        let [run] = runs[..] else {
            return Err(Error::Geometry(format!(
                "frames {start}..{} are not one run of cache slots",
                start + frames
            )));
        };
        if run.frames != frames {
            return Err(Error::Geometry(format!(
                "frames {start}..{} are not all cached",
                start + frames
            )));
        }
        let (tpf, hd, heads) = (self.tpf, self.head_dim, self.heads);
        let rows = frames * tpf;
        let read = |bufs: &[B::Buf]| -> Vec<B::Buf> {
            bufs.iter()
                .map(|src| {
                    let dst = be.alloc(heads * rows * hd);
                    be.kv_store(
                        src,
                        self.cap * tpf,
                        run.slot * tpf,
                        rows,
                        heads,
                        hd,
                        &dst,
                        0,
                        rows,
                        false,
                    );
                    dst
                })
                .collect()
        };
        Ok(KvBlock {
            k: read(&self.k),
            v: read(&self.v),
            frames,
            tpf,
            heads,
            head_dim: hd,
            position,
        })
    }

    /// Memory blocks hold keys rotated at absolute frames: the window
    /// policy only.
    fn check_blocks_op(&self) -> Result<()> {
        if self.tri.is_some() {
            return Err(Error::Geometry(
                "memory blocks are frame slots (no TriAttention-compressed cache)".into(),
            ));
        }
        if self.kv4.is_some() {
            return Err(Error::Geometry(
                "memory blocks are read from a full-precision cache (no 4-bit K/V cache)".into(),
            ));
        }
        if self.memory != Memory::Window {
            return Err(Error::Geometry(
                "memory blocks need the window cache (keys rotated before they are stored)".into(),
            ));
        }
        Ok(())
    }

    /// Latent frames currently cached, sorted.
    pub fn cached_frames(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.slot_frame.iter().filter_map(|f| *f).collect();
        v.sort_unstable();
        v
    }

    /// Whether frame `f` cannot be evicted now.
    fn protected(&self, f: usize, pin_front: bool) -> bool {
        f < self.sink
            || (pin_front
                && self
                    .pin
                    .is_some_and(|p| !p.broken && f >= p.start && f < p.start + p.len))
    }

    /// Whether the pin has reached the front (no older non-sink frame left).
    fn pin_at_front(&self) -> bool {
        match self.pin {
            Some(p) if !p.broken => !self
                .slot_frame
                .iter()
                .any(|f| f.is_some_and(|f| f >= self.sink && f < p.start)),
            _ => false,
        }
    }

    /// Runs over block frames `start .. start + frames` that hold slots,
    /// skipping the protected sink when `keep_sink`.
    fn runs_for(&self, start: usize, frames: usize, keep_sink: bool) -> Vec<Run> {
        let mut runs: Vec<Run> = Vec::new();
        for j in 0..frames {
            let f = start + j;
            if keep_sink && f < self.sink {
                continue;
            }
            let Some(s) = self.slot_frame.iter().position(|&x| x == Some(f)) else {
                continue;
            };
            match runs.last_mut() {
                Some(r) if r.slot + r.frames == s && r.from + r.frames == j => r.frames += 1,
                _ => runs.push(Run {
                    from: j,
                    slot: s,
                    frames: 1,
                }),
            }
        }
        runs
    }

    /// Prepare a recache forward over frames `start .. start + frames`
    /// already generated (LongLive 1.0's `_recache_after_switch`): frames
    /// that hold a slot rewrite it, the sink only when `start == 0` (the
    /// reference's `write_start_index = max(local_start, sink)` on a
    /// recompute), and every query attends to every cached frame.
    pub fn begin_recache(&mut self, be: &B, start: usize, frames: usize) -> Result<()> {
        if matches!(self.memory, Memory::MemRope { .. }) {
            return Err(Error::Geometry(
                "a MemRoPE cache cannot be recached after a prompt switch".into(),
            ));
        }
        if let Some(t) = self.tri.as_mut() {
            // The reference's recompute: `local_end_index` stays, the replayed
            // tokens land in `[max(local_end − n, sink), local_end)` (the sink
            // only when the recache starts at frame 0), so the last
            // `local_end − write_start` of them overwrite whatever rows the
            // compressions had kept there. A `local_start` below 0 (a cache
            // compressed below the replayed length) is clamped to 0 here.
            let tokens = frames * self.tpf;
            let floor = if start > 0 { self.sink * self.tpf } else { 0 };
            let write_start = t.valid.saturating_sub(tokens).max(floor).min(t.valid);
            let len = t.valid - write_start;
            t.write = (tokens - len, write_start, len);
            t.pending = 0;
            self.last_start = None;
            self.block_frames = frames;
            return Ok(());
        }
        self.runs = self.runs_for(start, frames, start > 0);
        self.last_start = None;
        self.block_frames = frames;
        self.refresh_relative(be);
        Ok(())
    }

    /// Commit the block's rows of a TriAttention cache after its clean
    /// rewrite and compress when due (`maybe_compress` after every block):
    /// `current_end_frame` is the number of frames generated, the block's
    /// included. A no-op without [`CausalConfig::tri`].
    pub fn end_block(&mut self, be: &B, current_end_frame: usize) -> Result<()> {
        let Some(t) = self.tri.as_mut() else {
            return Ok(());
        };
        t.valid += t.pending;
        t.pending = 0;
        t.write = (0, 0, 0);
        self.maybe_compress(be, current_end_frame, false)
    }

    /// After a recache ([`KvCache::begin_recache`] and its forward) of a
    /// TriAttention cache: the interactive recipe's forced compression with
    /// `current_end_frame = current_start_frame` (`_recache_then_compress`).
    pub fn recache_done(&mut self, be: &B, done_frames: usize) -> Result<()> {
        let Some(t) = self.tri.as_mut() else {
            return Ok(());
        };
        t.write = (0, 0, 0);
        self.maybe_compress(be, done_frames, true)
    }

    /// `LongLiveKVCompressor.maybe_compress`: nothing before `every_frames`
    /// frames since the last compression (unless forced) or while the cache
    /// is within budget; otherwise score the dynamic region on the device,
    /// rank on the host and gather the kept rows of every layer.
    fn maybe_compress(&mut self, be: &B, current_end_frame: usize, force: bool) -> Result<()> {
        let Self {
            k,
            v,
            tri,
            heads,
            head_dim,
            tpf,
            cap,
            sink,
            half,
            ..
        } = self;
        let Some(t) = tri.as_mut() else {
            return Ok(());
        };
        let (heads, hd, tpf, sink_t) = (*heads, *head_dim, *tpf, *sink * *tpf);
        if !force && current_end_frame - t.last_compressed_frame < t.cfg.every_frames {
            return Ok(());
        }
        if t.valid <= t.cfg.budget_tokens {
            return Ok(());
        }
        let (Some(omega), Some(grid_w)) = (&t.omega, t.grid_w) else {
            return Err(Error::Geometry(
                "TriAttention cache without its geometry (KvCache::set_tri_geometry)".into(),
            ));
        };
        let stride = *cap * tpf;
        let b = Budget::new(&t.cfg, t.valid, sink_t, tpf);
        let dyn_len = b.dynamic_len;
        let scores = if b.dynamic_keep > 0 && dyn_len > 0 {
            let global_end = current_end_frame * tpf;
            let g = TriScore {
                tpf,
                grid_w,
                // Tail-anchored: the dynamic region's first row sits
                // `valid − sink` rows before the global end.
                pos0: global_end.checked_sub(t.valid - sink_t).ok_or_else(|| {
                    Error::Geometry(format!(
                        "TriAttention: {} valid rows past a global end of {global_end} tokens",
                        t.valid
                    ))
                })?,
                current_end_frame,
                offsets: t.cfg.offset_count(),
                agg_max: t.cfg.offsets == longlive_core::triattn::OffsetAgg::Max,
            };
            let out = be.alloc_words(t.layers * heads * dyn_len);
            for (li, kl) in k.iter().enumerate() {
                be.kv_tri_scores(
                    kl,
                    heads,
                    stride,
                    hd,
                    *half,
                    sink_t,
                    dyn_len,
                    &t.stats,
                    li * t.layer_len,
                    omega,
                    &g,
                    &out,
                    li * heads * dyn_len,
                );
            }
            be.download(&out)
        } else {
            Vec::new()
        };
        let keep = plan_keep(&t.cfg, &b, &scores, t.layers, heads, t.valid);
        let uploads: Vec<B::Buf> = keep.iter().map(|k| be.upload_words(k)).collect();
        for li in 0..t.layers {
            let kb = &uploads[li.min(uploads.len() - 1)];
            for bufs in [&mut *k, &mut *v] {
                be.kv_gather(
                    &bufs[li], heads, stride, hd, *half, kb, 0, b.new_len, &t.spare,
                );
                std::mem::swap(&mut bufs[li], &mut t.spare);
            }
        }
        t.valid = b.new_len;
        t.last_compressed_frame = current_end_frame;
        Ok(())
    }

    /// The reference's `roll_and_insert` on a TriAttention cache: the
    /// oldest `over` non-sink rows go, the rest move down after the sink.
    fn tri_roll(&mut self, be: &B, over: usize) -> Result<()> {
        let Self {
            k,
            v,
            tri,
            heads,
            head_dim,
            tpf,
            cap,
            sink,
            half,
            ..
        } = self;
        let t = tri.as_mut().expect("a TriAttention cache");
        let (heads, hd, sink_t, stride) = (*heads, *head_dim, *sink * *tpf, *cap * *tpf);
        if t.valid < sink_t + over {
            return Err(Error::Geometry(format!(
                "KV cache of {} rows cannot evict {over} past a {sink_t}-row sink",
                t.valid
            )));
        }
        let new = t.valid - over;
        let rows: Vec<u32> = (0..sink_t as u32)
            .chain((sink_t + over) as u32..t.valid as u32)
            .collect();
        let keep: Vec<u32> = (0..heads).flat_map(|_| rows.iter().copied()).collect();
        let kb = be.upload_words(&keep);
        for li in 0..t.layers {
            for bufs in [&mut *k, &mut *v] {
                be.kv_gather(&bufs[li], heads, stride, hd, *half, &kb, 0, new, &t.spare);
                std::mem::swap(&mut bufs[li], &mut t.spare);
            }
        }
        t.valid = new;
        Ok(())
    }

    /// The RoPE table for slot positions `0..cap` (MemRoPE), `[cap · tpf,
    /// head_dim / 2]`: `rope_table(cfg, (cap, gh, gw), 0)`.
    pub fn set_key_rope(&mut self, cos: B::Buf, sin: B::Buf) {
        self.key_rope = Some((cos, sin));
    }

    /// The temporal RoPE position of the block starting at latent frame
    /// `start` (call after [`KvCache::begin_block`]): the frame itself, or
    /// with MemRoPE its first slot.
    pub fn query_frame(&self, start: usize) -> usize {
        match self.memory {
            Memory::Window => start,
            Memory::MemRope { .. } => self.block_slot,
            // The block's frames are the newest: the last ranks.
            Memory::Relative => self.frames().saturating_sub(self.block_frames),
        }
    }

    /// Choose the slots for the block starting at latent frame `start`. The
    /// same block again (the next denoise step, the clean rewrite) keeps its
    /// slots. A new block fills free slots first, then the oldest non-sink;
    /// with MemRoPE it is appended, and once the cache is full the frames it
    /// evicts are folded into the memory frames and the rest of the recent
    /// window moves up (on the device, every layer, before the block runs).
    pub fn begin_block(&mut self, be: &B, start: usize, frames: usize) -> Result<()> {
        if self.last_start == Some(start) && self.block_frames == frames {
            return Ok(());
        }
        if self.tri.is_some() {
            // Appended after the valid rows; the oldest non-sink rows roll
            // out when they would not fit (the reference's eviction rule).
            let tokens = frames * self.tpf;
            let valid = self.tri.as_ref().expect("checked").valid;
            if valid + tokens > self.cap * self.tpf {
                self.tri_roll(be, valid + tokens - self.cap * self.tpf)?;
            }
            let t = self.tri.as_mut().expect("checked");
            t.write = (0, t.valid, tokens);
            t.pending = tokens;
            self.last_start = Some(start);
            self.block_frames = frames;
            return Ok(());
        }
        if let Memory::MemRope {
            alpha_long,
            alpha_short,
        } = self.memory
        {
            self.memrope_block(be, frames, [alpha_long, alpha_short])?;
            self.runs = vec![Run {
                from: 0,
                slot: self.block_slot,
                frames,
            }];
            self.last_start = Some(start);
            self.block_frames = frames;
            return Ok(());
        }
        // Free slots first, then the oldest unprotected frame. The pin's
        // protection is decided once per block, as the reference decides its
        // protected prefix once per roll.
        let pin_front = self.pin_at_front();
        let mut slots = Vec::with_capacity(frames);
        for j in 0..frames {
            let free = (0..self.cap).find(|&s| self.slot_frame[s].is_none() && !slots.contains(&s));
            let slot = match free {
                Some(s) => s,
                None => (0..self.cap)
                    .filter(|s| !slots.contains(s))
                    .filter(|&s| {
                        self.slot_frame[s].is_some_and(|f| !self.protected(f, pin_front))
                    })
                    .min_by_key(|&s| self.slot_frame[s])
                    .ok_or_else(|| {
                        Error::Geometry(format!(
                            "KV cache of {} frames cannot take a {frames}-frame block past its protected frames",
                            self.cap
                        ))
                    })?,
            };
            if let (Some(f), Some(p)) = (self.slot_frame[slot], self.pin.as_mut())
                && f >= p.start
                && f < p.start + p.len
            {
                p.broken = true;
            }
            self.slot_frame[slot] = Some(start + j);
            slots.push(slot);
        }
        self.runs = self.runs_for(start, frames, false);
        self.last_start = Some(start);
        self.block_frames = frames;
        self.refresh_relative(be);
        Ok(())
    }

    fn memrope_block(&mut self, be: &B, frames: usize, alphas: [f32; 2]) -> Result<()> {
        if self.valid + frames <= self.cap {
            self.block_slot = self.valid;
            self.valid += frames;
            return Ok(());
        }
        let (tpf, hd) = (self.tpf, self.head_dim);
        let stride = self.cap * tpf * hd;
        let mem = self.sink + 2;
        let evict = self.valid + frames - self.cap;
        if self.valid < mem + evict {
            return Err(Error::Geometry(format!(
                "MemRoPE: {} valid frames cannot lose {evict} after a {}-frame sink and two memory frames",
                self.valid, self.sink
            )));
        }
        let kept = self.valid - mem - evict;
        let alphas = if self.ema_ready { alphas } else { [1.0, 1.0] };
        let (pk, pv) = self.pack.as_ref().expect("a MemRoPE scratch");
        for (bufs, scratch) in [(&self.k, pk), (&self.v, pv)] {
            for buf in bufs {
                be.kv_ema(
                    buf,
                    self.heads,
                    stride,
                    hd,
                    mem * tpf,
                    evict * tpf,
                    self.sink * tpf,
                    tpf,
                    alphas,
                );
                if kept > 0 {
                    // Shift the kept recent frames up through the scratch
                    // (a buffer cannot be copied onto itself on WebGPU).
                    let len = kept * tpf * hd;
                    for h in 0..self.heads {
                        be.copy(
                            buf,
                            h * stride + (mem + evict) * tpf * hd,
                            scratch,
                            h * len,
                            len,
                        );
                    }
                    for h in 0..self.heads {
                        be.copy(scratch, h * len, buf, h * stride + mem * tpf * hd, len);
                    }
                }
            }
        }
        self.ema_ready = true;
        self.block_slot = mem + kept;
        self.valid = self.block_slot + frames;
        Ok(())
    }

    /// Valid frames (all of them once the cache is full).
    pub fn frames(&self) -> usize {
        if let Some(t) = &self.tri {
            return (t.valid + t.pending).div_ceil(self.tpf);
        }
        match self.memory {
            Memory::Window | Memory::Relative => {
                self.slot_frame.iter().filter(|s| s.is_some()).count()
            }
            Memory::MemRope { .. } => self.valid,
        }
    }

    /// Write layer `li`'s block keys/values (`[heads, n, d]`) into their
    /// slots, then attend `q` to every valid cache entry into `out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend(
        &self,
        be: &B,
        li: usize,
        q: &B::Buf,
        k: &B::Buf,
        v: &B::Buf,
        n: usize,
        out: &B::Buf,
        attn8: longlive_core::attn8::Attn8,
    ) {
        let (hd, tpf, heads) = (self.head_dim, self.tpf, self.heads);
        // The 8-bit recipes ([`longlive_core::attn8`]) over the attended keys:
        // the cache's valid rows, the block's own included.
        let attn_kv =
            |k: &B::Buf, v: &B::Buf, sk: usize, stride: usize, half: bool| match attn8.pv8() {
                None => be.attention_kv(q, k, v, heads, n, sk, stride, hd, half, out),
                Some(pv8) => be.attention_kv_qk8(q, k, v, heads, n, sk, stride, hd, half, pv8, out),
            };
        let stride = self.cap * tpf;
        if let Some(q4) = &self.kv4 {
            self.attend_kv4(be, q4, li, q, k, v, n, out);
            return;
        }
        if let Some(t) = &self.tri {
            // A token prefix: the block's rows (or a recache's tail) stored
            // once, every query attending to the whole prefix.
            let (from, row, len) = t.write;
            if len > 0 {
                be.kv_store(
                    k,
                    n,
                    from,
                    len,
                    heads,
                    hd,
                    &self.k[li],
                    row,
                    stride,
                    self.half,
                );
                be.kv_store(
                    v,
                    n,
                    from,
                    len,
                    heads,
                    hd,
                    &self.v[li],
                    row,
                    stride,
                    self.half,
                );
            }
            let rows = t.valid + t.pending;
            if self.strided {
                attn_kv(&self.k[li], &self.v[li], rows, stride, self.half);
            } else {
                let (pk, pv) = self.pack.as_ref().expect("a packing cache");
                let len = rows * hd;
                for h in 0..heads {
                    be.copy(&self.k[li], h * stride * hd, pk, h * len, len);
                    be.copy(&self.v[li], h * stride * hd, pv, h * len, len);
                }
                match attn8.pv8() {
                    None => be.attention(q, pk, pv, heads, n, rows, hd, out),
                    Some(pv8) => be.attention_qk8(q, pk, pv, heads, n, rows, hd, pv8, out),
                }
            }
            return;
        }
        // One store per run of slots, all heads at once.
        for r in &self.runs {
            let (from, len, row) = (r.from * tpf, r.frames * tpf, r.slot * tpf);
            be.kv_store(
                k,
                n,
                from,
                len,
                heads,
                hd,
                &self.k[li],
                row,
                stride,
                self.half,
            );
            be.kv_store(
                v,
                n,
                from,
                len,
                heads,
                hd,
                &self.v[li],
                row,
                stride,
                self.half,
            );
        }
        // The valid frames are the prefix [0, valid) while the cache fills
        // (nothing evicted yet), all of it once full.
        let valid = self.frames();
        debug_assert!(
            matches!(self.memory, Memory::MemRope { .. })
                || self.slot_frame[..valid].iter().all(Option::is_some),
            "cached frames must be a prefix of the slots"
        );
        if let Some((cos, sin)) = &self.key_rope
            && self.rotates_keys()
        {
            // Rotate the valid prefix at slot positions into the scratch.
            // Where attention reads a strided cache (or the cache is full)
            // the scratch keeps the cache's layout and V is read in place;
            // otherwise both are packed per head.
            let rows = valid * tpf;
            let (pk, pv) = self.pack.as_ref().expect("a MemRoPE scratch");
            let in_place = self.strided || valid == self.cap;
            let kstride = if in_place { stride } else { rows };
            be.rope_heads(
                &self.k[li],
                0,
                stride * hd,
                pk,
                0,
                kstride * hd,
                heads,
                rows,
                hd,
                (cos, sin),
            );
            let v = if in_place {
                &self.v[li]
            } else {
                for h in 0..heads {
                    be.copy(&self.v[li], h * stride * hd, pv, h * rows * hd, rows * hd);
                }
                pv
            };
            attn_kv(pk, v, rows, kstride, false);
            return;
        }
        assert!(
            !self.rotates_keys(),
            "MemRoPE cache without its key RoPE table"
        );
        if valid == self.cap || self.strided {
            attn_kv(&self.k[li], &self.v[li], valid * tpf, stride, self.half);
        } else {
            // Pack the prefix so each head is contiguous (f32 caches only).
            let (pk, pv) = self.pack.as_ref().expect("a packing cache");
            let len = valid * tpf * hd;
            for h in 0..heads {
                be.copy(&self.k[li], h * stride * hd, pk, h * len, len);
                be.copy(&self.v[li], h * stride * hd, pv, h * len, len);
            }
            match attn8.pv8() {
                None => be.attention(q, pk, pv, heads, n, valid * tpf, hd, out),
                Some(pv8) => be.attention_qk8(q, pk, pv, heads, n, valid * tpf, hd, pv8, out),
            }
        }
    }
}

impl<B: Backend> KvCache<B> {
    /// [`KvCache::attend`] over the 4-bit cache (the release's `kv_quant`):
    /// the block's K/V go raw into the scratch and FourOverSix-quantized into
    /// their slots (one maximum per `unit` frames of the forward), every
    /// other valid slot is decoded into the scratch, and `q` attends to it.
    #[allow(clippy::too_many_arguments)]
    fn attend_kv4(
        &self,
        be: &B,
        q4: &Kv4Cache<B>,
        li: usize,
        q: &B::Buf,
        k: &B::Buf,
        v: &B::Buf,
        n: usize,
        out: &B::Buf,
    ) {
        let (hd, tpf, heads) = (self.head_dim, self.tpf, self.heads);
        let stride = self.cap * tpf;
        let valid = self.frames();
        debug_assert!(
            self.slot_frame[..valid].iter().all(Option::is_some),
            "cached frames must be a prefix of the slots"
        );
        // The scratch keeps the cache's layout where attention reads it in
        // place (or the cache is full), else the valid prefix packed per head.
        let in_place = self.strided || valid == self.cap;
        let ds = if in_place { stride } else { valid * tpf };
        let (sk, sv) = &q4.scratch;
        let frames = n / tpf;
        let mut current = vec![false; self.cap];
        for r in &self.runs {
            for j in 0..r.frames {
                current[r.slot + j] = true;
            }
            for (src, store, scr) in [(k, &q4.k[li], sk), (v, &q4.v[li], sv)] {
                be.kv_store(
                    src,
                    n,
                    r.from * tpf,
                    r.frames * tpf,
                    heads,
                    hd,
                    scr,
                    r.slot * tpf,
                    ds,
                    false,
                );
                // Split the run at the forward's `unit`-frame chunks: each
                // chunk is one cache block of the release, one maximum.
                let mut f = r.from;
                while f < r.from + r.frames {
                    let u0 = f / q4.unit * q4.unit;
                    let u1 = (u0 + q4.unit).min(frames);
                    let end = u1.min(r.from + r.frames);
                    be.kv4_store(
                        src,
                        n,
                        (u0 * tpf, (u1 - u0) * tpf),
                        f * tpf,
                        (end - f) * tpf,
                        heads,
                        hd,
                        store,
                        (r.slot + f - r.from) * tpf,
                        stride,
                    );
                    f = end;
                }
            }
        }
        // Decode the other valid slots, run by run.
        let mut s = 0;
        while s < valid {
            if current[s] {
                s += 1;
                continue;
            }
            let e = (s..valid).find(|&e| current[e]).unwrap_or(valid);
            for (store, scr) in [(&q4.k[li], sk), (&q4.v[li], sv)] {
                be.kv4_load(
                    store,
                    heads,
                    hd,
                    stride,
                    s * tpf,
                    (e - s) * tpf,
                    scr,
                    s * tpf,
                    ds,
                );
            }
            s = e;
        }
        if in_place {
            be.attention_kv(q, sk, sv, heads, n, valid * tpf, stride, hd, false, out);
        } else {
            be.attention(q, sk, sv, heads, n, valid * tpf, hd, out);
        }
    }
}

/// What the next block is conditioned on.
pub struct BlockInput<'p, B: Backend> {
    pub prompt: &'p Prompt<B>,
    /// The negative prompt for CFG (`guidance_scale != 1`).
    pub negative: Option<&'p Prompt<B>>,
    /// The block starts a new shot (LongLive 2.0's scene-cut prompts,
    /// [`crate::script::SCENE_CUT_PREFIX`]):
    /// the shot RoPE offset advances and, with `shot_sink`, the block is
    /// pinned after its clean rewrite. Ignored on the first block.
    pub scene_cut: bool,
}

/// Block-by-block generation state: the DiT workspaces, the cache (two with
/// CFG), the sampler and the noise source.
pub struct CausalRollout<'a, B: Backend> {
    dit: &'a WanDit<B>,
    cfg: CausalConfig,
    /// One workspace per block size (the one-frame first block, a recache).
    ws: HashMap<usize, Workspace<B>>,
    ffn_chunk: usize,
    cache: KvCache<B>,
    /// The negative prompt's cache under CFG.
    neg: Option<KvCache<B>>,
    /// DMD: one table per step; UniPC: one per scheduler timestep.
    mods: Vec<StepMods<B>>,
    clean_mods: StepMods<B>,
    unipc: Option<UniPc<B>>,
    x: B::Buf,
    v: B::Buf,
    v_neg: B::Buf,
    noise: B::Buf,
    rng: Noise,
    next_frame: usize,
    blocks_done: usize,
    shot: usize,
    /// Temporal RoPE offset of the current shot (`rope_temporal_offset`):
    /// `shot · φ` in one rollout, φ after a memory prefill.
    rope_offset: f64,
    /// The I2V image latent, `[C, h, w]` (normalised).
    image: Option<B::Buf>,
    /// The last `cap` clean latent frames, `[C, h, w]` each, for a recache.
    history: Vec<(usize, B::Buf)>,
    /// [`Self::load_blocks`] put memory in the cache: the next block starts
    /// a shot (the RoPE gap φ and its pinned first chunk) whatever its
    /// `scene_cut`, as the release's `generate` does after a load.
    memory_shot: bool,
    /// [`Self::write_block`] left memory scratch in the cache: no block
    /// runs before [`Self::load_blocks`] (or [`Self::prefill`]).
    memory_scratch: bool,
    /// Latent `(height, width)`.
    pub latent_hw: (usize, usize),
}

impl<'a, B: Backend> CausalRollout<'a, B> {
    /// `latent_hw` is the latent grid. `ffn_chunk` bounds the FFN's hidden
    /// buffer as in [`WanDit::workspace`].
    pub fn new(
        be: &B,
        dit: &'a WanDit<B>,
        cfg: CausalConfig,
        latent_hw: (usize, usize),
        ffn_chunk: usize,
        seed: u64,
    ) -> Result<Self> {
        let c = &dit.cfg;
        let (lh, lw) = latent_hw;
        if lh % c.patch != 0 || lw % c.patch != 0 {
            return Err(Error::Geometry(format!(
                "latent {lh}×{lw} is not a multiple of the patch"
            )));
        }
        let (gh, gw) = (lh / c.patch, lw / c.patch);
        let tpf = gh * gw;
        if cfg.tri.is_some() && (cfg.shot_sink || cfg.shot_clean_recache) {
            return Err(Error::Geometry(
                "TriAttention's KV compression is LongLive 1.0's window: no shot sinks or shot recaches"
                    .into(),
            ));
        }
        let new_cache = || -> Result<KvCache<B>> {
            let mut cache = KvCache::new(be, c.layers, c.heads, c.head_dim, tpf, &cfg)?;
            cache.set_tri_geometry(be, gw, c.rope_theta);
            match cfg.memory {
                Memory::MemRope { .. } => {
                    let t = longlive_core::rope::rope_table(c, (cfg.cap_frames, gh, gw), 0);
                    cache.set_key_rope(be.upload_table(&t.cos), be.upload_table(&t.sin));
                }
                Memory::Relative => {
                    let t = longlive_core::rope::rope_table(c, (cfg.cap_frames, gh, gw), 0);
                    cache.set_relative_bank(t.cos, t.sin);
                }
                Memory::Window => {}
            }
            Ok(cache)
        };
        let cache = new_cache()?;
        let cfg_on = cfg.guidance_scale != 1.0;
        let neg = cfg_on.then(new_cache).transpose()?;
        let (mods, unipc) = match &cfg.sampler {
            Sampler::Dmd => {
                if cfg_on {
                    return Err(Error::Geometry("CFG needs the UniPC sampler".into()));
                }
                (
                    cfg.timesteps
                        .iter()
                        .map(|&t| dit.step_mods(be, t))
                        .collect(),
                    None,
                )
            }
            Sampler::UniPc { steps, shift } => {
                let sched = UniPcSchedule::new(*steps, *shift);
                let mods = sched
                    .timesteps
                    .iter()
                    .map(|&t| dit.step_mods(be, t))
                    .collect();
                let n = c.in_channels * cfg.block_frames * lh * lw;
                (mods, Some(UniPc::new(be, sched, n)))
            }
        };
        let clean_mods = dit.step_mods(be, 0.0);
        let n = c.in_channels * cfg.block_frames.max(cfg.cap_frames) * lh * lw;
        let mut ws = HashMap::new();
        ws.insert(
            cfg.block_frames,
            dit.workspace(
                be,
                (cfg.block_frames, lh, lw),
                ffn_chunk,
                Some(crate::dit::Attention::Dense),
            ),
        );
        Ok(Self {
            dit,
            ws,
            ffn_chunk,
            cache,
            neg,
            mods,
            clean_mods,
            unipc,
            x: be.alloc(n),
            v: be.alloc(n),
            v_neg: be.alloc(if cfg_on { n } else { 1 }),
            noise: be.alloc(n),
            rng: Noise::Rng(Rng::new(seed)),
            next_frame: 0,
            blocks_done: 0,
            shot: 0,
            rope_offset: 0.0,
            image: None,
            history: Vec::new(),
            memory_shot: false,
            memory_scratch: false,
            latent_hw,
            cfg,
        })
    }

    pub fn config(&self) -> &CausalConfig {
        &self.cfg
    }

    /// Draw the rollout's noise from `noise` instead of the seed: each
    /// block's starting latent `[C, frames, h, w]`, then (DMD) one re-noise
    /// draw of the same size per step after the first.
    pub fn set_noise(&mut self, noise: Noise) {
        self.rng = noise;
    }

    /// Replayed draws not consumed yet.
    pub fn noise_remaining(&self) -> usize {
        self.rng.remaining()
    }

    /// Latent frames generated so far.
    pub fn frames_done(&self) -> usize {
        self.next_frame
    }

    /// The shot index (scene cuts so far).
    pub fn shot(&self) -> usize {
        self.shot
    }

    /// The cache (inspection, Agentic LongLive's memory writes).
    pub fn cache(&self) -> &KvCache<B> {
        &self.cache
    }

    /// Latent frames the next block generates: one for LongLive 2.0's
    /// independent first frame without an image, else `block_frames`.
    pub fn next_block_frames(&self) -> usize {
        if self.next_frame == 0 && self.cfg.independent_first_frame && self.image.is_none() {
            1
        } else {
            self.cfg.block_frames
        }
    }

    /// Condition the first block on an image (LongLive 2.0 I2V): `latent` is
    /// the image's normalised latent frame, `[C, h, w]`; frame 0 of the first
    /// block is held at it with timestep 0 while the rest denoise.
    pub fn set_image(&mut self, be: &B, latent: &[f32]) -> Result<()> {
        let c = &self.dit.cfg;
        let (lh, lw) = self.latent_hw;
        if self.next_frame != 0 {
            return Err(Error::Geometry(
                "the I2V image must come before the first block".into(),
            ));
        }
        if !self.cfg.independent_first_frame {
            return Err(Error::Geometry(
                "I2V needs a rollout with independent_first_frame (LongLive 2.0)".into(),
            ));
        }
        if latent.len() != c.in_channels * lh * lw {
            return Err(Error::Geometry(format!(
                "image latent has {} values, expected {} × {lh} × {lw}",
                latent.len(),
                c.in_channels
            )));
        }
        self.image = Some(be.upload(latent));
        Ok(())
    }

    fn workspace(&mut self, be: &B, frames: usize) -> &Workspace<B> {
        let (lh, lw) = self.latent_hw;
        let (dit, chunk) = (self.dit, self.ffn_chunk);
        self.ws.entry(frames).or_insert_with(|| {
            dit.workspace(
                be,
                (frames, lh, lw),
                chunk,
                Some(crate::dit::Attention::Dense),
            )
        })
    }

    /// The query / key RoPE table of `frames` frames at the cache's query
    /// position plus the shot offset.
    fn rope(&self, be: &B, start: usize, frames: usize) -> (B::Buf, B::Buf) {
        let c = &self.dit.cfg;
        let (lh, lw) = self.latent_hw;
        let t0 = self.cache.query_frame(start) as f64 + self.rope_offset;
        let rope = rope_table_at(c, (frames, lh / c.patch, lw / c.patch), t0);
        (be.upload_table(&rope.cos), be.upload_table(&rope.sin))
    }

    /// Hold frame 0 of the block at the image latent.
    fn clamp_image(&self, be: &B, frames: usize) {
        if let Some(img) = &self.image {
            let (lh, lw) = self.latent_hw;
            let plane = lh * lw;
            for ch in 0..self.dit.cfg.in_channels {
                be.copy(img, ch * plane, &self.x, ch * frames * plane, plane);
            }
        }
    }

    /// One flow prediction into `self.v` (CFG-combined when on).
    #[allow(clippy::too_many_arguments)]
    fn predict(
        &mut self,
        be: &B,
        frames: usize,
        mods: Option<&StepMods<B>>,
        step: usize,
        input: &BlockInput<'_, B>,
        rope: (&B::Buf, &B::Buf),
        n: usize,
    ) {
        self.workspace(be, frames);
        let ws = &self.ws[&frames];
        let mods = mods.unwrap_or(&self.mods[step]);
        self.dit.forward_causal(
            be,
            ws,
            &self.x,
            mods,
            input.prompt,
            &self.v,
            rope,
            &self.cache,
        );
        if let Some(neg) = &self.neg {
            let np = input
                .negative
                .expect("CFG needs a negative prompt (BlockInput::negative)");
            self.dit
                .forward_causal(be, ws, &self.x, mods, np, &self.v_neg, rope, neg);
            let s = self.cfg.guidance_scale;
            // u + s (c − u) into v (v_neg is the unconditional flow).
            be.lincomb(&self.noise, &[(1.0 - s, &self.v_neg), (s, &self.v)], n);
            be.copy(&self.noise, 0, &self.v, 0, n);
        }
    }

    /// Queue the next block under `prompt` (no CFG, no scene cut).
    pub fn next_block(&mut self, be: &B, prompt: &Prompt<B>) -> Result<&B::Buf> {
        self.next_block_with(
            be,
            &BlockInput {
                prompt,
                negative: None,
                scene_cut: false,
            },
        )
    }

    /// Queue the next block: denoise from fresh noise, then rewrite its cache
    /// entries from the clean result. Returns the block's clean latent on the
    /// device, `[C, frames, h, w]` with `frames` = [`Self::next_block_frames`]
    /// before the call (the buffer may be longer), valid until the next call.
    pub fn next_block_with(&mut self, be: &B, input: &BlockInput<'_, B>) -> Result<&B::Buf> {
        let c = &self.dit.cfg;
        let (lh, lw) = self.latent_hw;
        if self.memory_scratch {
            return Err(Error::Geometry(
                "write_block left memory scratch in the cache: load_blocks before the next block"
                    .into(),
            ));
        }
        let nf = self.next_block_frames();
        let start = self.next_frame;
        let n = c.in_channels * nf * lh * lw;
        let scene_cut = (input.scene_cut || self.memory_shot) && self.blocks_done > 0;
        self.memory_shot = false;
        if scene_cut && self.cfg.shot_rope_offset != 0.0 {
            self.shot += 1;
            self.rope_offset += self.cfg.shot_rope_offset as f64;
        }
        self.cache.begin_block(be, start, nf)?;
        if let Some(neg) = self.neg.as_mut() {
            neg.begin_block(be, start, nf)?;
        }
        let (cos, sin) = self.rope(be, start, nf);
        be.write(&self.x, &self.rng.normal(n)?);
        let i2v = self.image.is_some() && start == 0;
        match self.cfg.sampler.clone() {
            Sampler::Dmd => {
                let steps = self.cfg.timesteps.len();
                for i in 0..steps {
                    self.predict(be, nf, None, i, input, (&cos, &sin), n);
                    let st = self.cfg.timesteps[i] / 1000.0;
                    let next = (i + 1 < steps).then(|| self.cfg.timesteps[i + 1] / 1000.0);
                    if next.is_some() {
                        be.write(&self.noise, &self.rng.normal(n)?);
                    }
                    be.dmd_step(
                        &self.x,
                        &self.v,
                        next.map(|_| &self.noise),
                        st,
                        next.unwrap_or(0.0),
                        n,
                    );
                }
            }
            Sampler::UniPc { .. } => {
                let mut u = self.unipc.take().expect("a UniPC sampler");
                u.reset();
                let tpf = (lh / c.patch) * (lw / c.patch);
                let mut i = 0;
                while !u.done() {
                    let frame_mods = if i2v {
                        // Frame 0 is the image: timestep 0 there.
                        self.clamp_image(be, nf);
                        let mut ts = vec![u.timestep(); nf];
                        ts[0] = 0.0;
                        Some(self.dit.step_mods_frames(be, &ts, tpf))
                    } else {
                        None
                    };
                    self.predict(be, nf, frame_mods.as_ref(), i, input, (&cos, &sin), n);
                    u.step_n(be, &self.v, &self.x, n);
                    if i2v {
                        self.clamp_image(be, nf);
                    }
                    i += 1;
                }
                self.unipc = Some(u);
            }
        }
        if scene_cut && self.cfg.shot_clean_recache {
            self.cache.forget_after_sink();
            self.cache.begin_block(be, start, nf)?;
            if let Some(neg) = self.neg.as_mut() {
                neg.forget_after_sink();
                neg.begin_block(be, start, nf)?;
            }
        }
        // The clean rewrite: same slots, timestep 0, output unused.
        self.workspace(be, nf);
        let ws = &self.ws[&nf];
        self.dit.forward_causal(
            be,
            ws,
            &self.x,
            &self.clean_mods,
            input.prompt,
            &self.v,
            (&cos, &sin),
            &self.cache,
        );
        if let (Some(neg), Some(np)) = (&self.neg, input.negative) {
            self.dit.forward_causal(
                be,
                ws,
                &self.x,
                &self.clean_mods,
                np,
                &self.v_neg,
                (&cos, &sin),
                neg,
            );
        }
        if scene_cut && self.cfg.shot_sink {
            let len = self.cfg.sink_frames.min(nf);
            self.cache.pin(start, len);
            if let Some(neg) = self.neg.as_mut() {
                neg.pin(start, len);
            }
        }
        self.remember(be, start, nf);
        self.cache.end_block(be, start + nf)?;
        if let Some(neg) = self.neg.as_mut() {
            neg.end_block(be, start + nf)?;
        }
        self.next_frame += nf;
        self.blocks_done += 1;
        Ok(&self.x)
    }

    /// Keep the block's clean frames for a later recache.
    fn remember(&mut self, be: &B, start: usize, nf: usize) {
        let c = &self.dit.cfg;
        let (lh, lw) = self.latent_hw;
        let plane = lh * lw;
        for j in 0..nf {
            let buf = if self.history.len() >= self.cfg.cap_frames {
                self.history.remove(0).1
            } else {
                be.alloc(c.in_channels * plane)
            };
            for ch in 0..c.in_channels {
                be.copy(&self.x, (ch * nf + j) * plane, &buf, ch * plane, plane);
            }
            self.history.push((start + j, buf));
        }
    }

    /// Start a new shot from memory (Agentic LongLive's `load_blocks` after
    /// `write_block`): the cache is emptied, then each memory block
    /// (`[C, block_frames, h, w]` clean latent, its text) is written at frame
    /// `j · block_frames`, at t = 0 with RoPE offset 0, attending to the
    /// blocks before it. The next block starts right after them; give it
    /// `scene_cut` to add the shot gap φ and pin its first chunk, as the
    /// release does after a prefill. The first memory block falls in the
    /// global sink when `sink_frames ≤ block_frames`.
    ///
    /// This is the anchor memory's approximation of the release (blocks at
    /// consecutive positions, each attending to every block before it); the
    /// release's own chain, positions and contexts is
    /// [`crate::memory_chain::MemoryChain`] over [`Self::write_block`] /
    /// [`Self::load_blocks`].
    pub fn prefill(
        &mut self,
        be: &B,
        blocks: &[(&[f32], &Prompt<B>)],
        negative: Option<&Prompt<B>>,
    ) -> Result<()> {
        let c = &self.dit.cfg;
        let (lh, lw) = self.latent_hw;
        let f = self.cfg.block_frames;
        let n = c.in_channels * f * lh * lw;
        if (blocks.len() + 1) * f > self.cfg.cap_frames {
            return Err(Error::Geometry(format!(
                "{} memory blocks and the next block do not fit a {}-frame cache",
                blocks.len(),
                self.cfg.cap_frames
            )));
        }
        if self.cfg.guidance_scale != 1.0 && negative.is_none() {
            return Err(Error::Geometry(
                "a CFG prefill needs the negative prompt".into(),
            ));
        }
        self.cache.reset();
        if let Some(neg) = self.neg.as_mut() {
            neg.reset();
        }
        self.rope_offset = 0.0;
        self.history.clear();
        self.memory_scratch = false;
        self.memory_shot = false;
        for (j, (latent, prompt)) in blocks.iter().enumerate() {
            if latent.len() != n {
                return Err(Error::Geometry(format!(
                    "memory block {j} has {} values, expected {n}",
                    latent.len()
                )));
            }
            let start = j * f;
            be.write(&self.x, latent);
            self.cache.begin_block(be, start, f)?;
            if let Some(neg) = self.neg.as_mut() {
                neg.begin_block(be, start, f)?;
            }
            let (cos, sin) = self.rope(be, start, f);
            self.workspace(be, f);
            let ws = &self.ws[&f];
            self.dit.forward_causal(
                be,
                ws,
                &self.x,
                &self.clean_mods,
                prompt,
                &self.v,
                (&cos, &sin),
                &self.cache,
            );
            if let (Some(neg), Some(np)) = (&self.neg, negative) {
                self.dit.forward_causal(
                    be,
                    ws,
                    &self.x,
                    &self.clean_mods,
                    np,
                    &self.v_neg,
                    (&cos, &sin),
                    neg,
                );
            }
            self.remember(be, start, f);
        }
        self.next_frame = blocks.len() * f;
        // A prefilled cache counts as a started video: the next block may cut.
        self.blocks_done = self.blocks_done.max(1);
        Ok(())
    }

    /// Memory blocks need the window cache and one forward per block.
    fn check_memory_blocks(&self) -> Result<()> {
        if self.cfg.tri.is_some() {
            return Err(Error::Geometry(
                "memory blocks are frame slots (no TriAttention-compressed cache)".into(),
            ));
        }
        if self.cfg.memory != Memory::Window {
            return Err(Error::Geometry(
                "memory blocks need the window cache (LongLive 2.0)".into(),
            ));
        }
        if self.neg.is_some() {
            return Err(Error::Geometry(
                "memory blocks run without CFG (Agentic LongLive's LongLive 2.0, guidance 1)"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Agentic LongLive's `_Engine.write_block`: one clean forward (t = 0,
    /// RoPE offset 0) of the memory block `latent` (`[C, block_frames, h,
    /// w]`, normalised) under `prompt` at temporal position `position`,
    /// attending to the `context` blocks (which keep the positions they were
    /// written at), returning its K/V. The cache is used as scratch (reset,
    /// then the context and the block): [`Self::load_blocks`] must follow
    /// before the next block. The context and the block must fit the cache.
    pub fn write_block(
        &mut self,
        be: &B,
        latent: &[f32],
        prompt: &Prompt<B>,
        position: usize,
        context: &[&KvBlock<B>],
    ) -> Result<KvBlock<B>> {
        self.check_memory_blocks()?;
        let c = &self.dit.cfg;
        let (lh, lw) = self.latent_hw;
        let f = self.cfg.block_frames;
        let n = c.in_channels * f * lh * lw;
        if latent.len() != n {
            return Err(Error::Geometry(format!(
                "memory block has {} values, expected {n}",
                latent.len()
            )));
        }
        let ctx: usize = context.iter().map(|b| b.frames()).sum();
        if ctx + f > self.cfg.cap_frames {
            return Err(Error::Geometry(format!(
                "a memory context of {ctx} frames and a {f}-frame block do not fit a {}-frame cache",
                self.cfg.cap_frames
            )));
        }
        self.memory_scratch = true;
        self.memory_shot = false;
        self.cache.load_blocks(be, context)?;
        // The block takes the slots after the context; its RoPE is its own
        // position, not its slot.
        self.cache.begin_block(be, ctx, f)?;
        let rope = rope_table_at(c, (f, lh / c.patch, lw / c.patch), position as f64);
        let (cos, sin) = (be.upload_table(&rope.cos), be.upload_table(&rope.sin));
        be.write(&self.x, latent);
        self.workspace(be, f);
        let ws = &self.ws[&f];
        self.dit.forward_causal(
            be,
            ws,
            &self.x,
            &self.clean_mods,
            prompt,
            &self.v,
            (&cos, &sin),
            &self.cache,
        );
        self.cache.read_block(be, ctx, f, position)
    }

    /// Agentic LongLive's `_Engine.load_blocks`: the cache emptied and
    /// `blocks` put in, in order; generation continues at latent frame
    /// `video_start` (the release's reference clock, `global_end_index =
    /// video_start · seq`). The next block starts a shot after the memory as
    /// the release's `generate` does: the RoPE gap φ
    /// (`shot_rope_offset`, the offset restarting from 0) and its first chunk
    /// pinned as the shot sink, whatever its `scene_cut`; its text carries
    /// [`crate::script::SCENE_CUT_PREFIX`] from the second shot on (the
    /// caller's prompt). No blocks: a fresh start at `video_start` (0 in the
    /// release) with no gap. Video K/V of earlier shots are gone.
    pub fn load_blocks(
        &mut self,
        be: &B,
        blocks: &[&KvBlock<B>],
        video_start: usize,
    ) -> Result<()> {
        self.check_memory_blocks()?;
        let total: usize = blocks.iter().map(|b| b.frames()).sum();
        if video_start < total {
            return Err(Error::Geometry(format!(
                "{total} memory frames cannot precede a video starting at frame {video_start}"
            )));
        }
        self.cache.load_blocks(be, blocks)?;
        self.memory_scratch = false;
        self.history.clear();
        self.rope_offset = 0.0;
        self.next_frame = video_start;
        self.memory_shot = !blocks.is_empty();
        self.blocks_done = usize::from(!blocks.is_empty());
        Ok(())
    }

    /// Switch prompts between blocks (LongLive 1.0's interactive mode,
    /// `_recache_after_switch` with `global_sink`): the last `min(cap,
    /// frames_done)` clean frames run again at t = 0 under the new prompt,
    /// rewriting the cached keys / values of the frames that hold slots
    /// (the sink kept unless the recache starts at frame 0). The next block
    /// then continues under the new prompt.
    pub fn switch_prompt(
        &mut self,
        be: &B,
        prompt: &Prompt<B>,
        negative: Option<&Prompt<B>>,
    ) -> Result<()> {
        let done = self.next_frame;
        if done == 0 {
            return Ok(());
        }
        let n_re = self.cfg.cap_frames.min(done);
        let start = done - n_re;
        let c = &self.dit.cfg;
        let (lh, lw) = self.latent_hw;
        let plane = lh * lw;
        if self.history.first().is_none_or(|h| h.0 > start) {
            return Err(Error::Geometry(format!(
                "recache needs frames {start}..{done}, the rollout kept {:?}",
                self.history.first().map(|h| h.0)
            )));
        }
        let first = self
            .history
            .iter()
            .position(|h| h.0 == start)
            .expect("checked");
        for (j, (_, buf)) in self.history[first..].iter().enumerate() {
            for ch in 0..c.in_channels {
                be.copy(buf, ch * plane, &self.x, (ch * n_re + j) * plane, plane);
            }
        }
        self.cache.begin_recache(be, start, n_re)?;
        if let Some(neg) = self.neg.as_mut() {
            neg.begin_recache(be, start, n_re)?;
        }
        let (cos, sin) = self.rope(be, start, n_re);
        self.workspace(be, n_re);
        let ws = &self.ws[&n_re];
        self.dit.forward_causal(
            be,
            ws,
            &self.x,
            &self.clean_mods,
            prompt,
            &self.v,
            (&cos, &sin),
            &self.cache,
        );
        if let (Some(neg), Some(np)) = (&self.neg, negative) {
            self.dit.forward_causal(
                be,
                ws,
                &self.x,
                &self.clean_mods,
                np,
                &self.v_neg,
                (&cos, &sin),
                neg,
            );
        }
        self.cache.recache_done(be, done)?;
        if let Some(neg) = self.neg.as_mut() {
            neg.recache_done(be, done)?;
        }
        Ok(())
    }
}

/// `[C, T, h, w]` → frame-major `[T, C, h, w]` (what TAEHV decodes).
pub fn frame_major(latent: &[f32], channels: usize, frames: usize, plane: usize) -> Vec<f32> {
    let mut z = Vec::with_capacity(latent.len());
    for f in 0..frames {
        for ch in 0..channels {
            z.extend_from_slice(&latent[(ch * frames + f) * plane..][..plane]);
        }
    }
    z
}
