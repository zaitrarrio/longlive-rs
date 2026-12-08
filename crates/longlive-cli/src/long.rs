//! `longlive long`: causal rollouts of any length: Self-Forcing, History
//! Forcing, LongLive 1.0 (interactive prompt switches, Infinity-RoPE) and
//! LongLive 2.0 (multi-shot, I2V, CFG), streamed to a Y4M as each block
//! decodes.

use anyhow::{Context, Result, bail};
use longlive_core::{
    Backend,
    config::{TaeConfig, WanConfig},
    geometry::Geometry,
    lora::{Adapter, Merged},
    quant::WeightQuant,
    weights::{SafetensorsDir, Synthetic, WeightSource, missing, wan_manifest},
};
use longlive_model::{
    causal::{BlockInput, CausalConfig, CausalRollout, KvCompress},
    dit::WanDit,
    memory::{Anchor, AnchorBank, Recall},
    script::{SCENE_CUT_PREFIX, Script},
};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// The causal model families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Variant {
    /// gdhe17/Self-Forcing (Wan2.1-T2V-1.3B DMD): sink + rolling window.
    SelfForcing,
    /// xzxxntxdy/History-Forcing: MemRoPE's EMA memory frames.
    HistoryForcing,
    /// NVlabs LongLive 1.0 (Wan2.1-T2V-1.3B + its rank-256 LoRA): 3-frame
    /// blocks, 12-frame window with a 3-frame sink; prompt switches recache.
    Longlive,
    /// LongLive 1.0 with Infinity-RoPE (keys rotated at their rank in the
    /// cache: no position grows with the video).
    LongliveInfinity,
    /// LongLive 1.0 with TriAttention's KV compression on the released
    /// calibration (compiled in): the 12-frame window pruned to half its
    /// tokens after every block and switch (`--kv-compress` / `--kv-budget`
    /// override the stats and the budget).
    #[value(name = "longlive-tri")]
    LongliveTri,
    /// NVlabs LongLive 2.0 (Wan2.2-TI2V-5B + its rank-128 LoRA): 8-frame
    /// blocks, 32-frame window, multi-shot sinks, UniPC 4 steps, I2V.
    Longlive2,
    /// The LongLive 2.0 NVFP4 release, 4 steps
    /// (Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S4: LoRA merged, W4A4
    /// block linears, 4-bit K/V cache).
    #[value(name = "longlive2-nvfp4-s4")]
    Longlive2Nvfp4S4,
    /// The LongLive 2.0 NVFP4 release, 2 steps (…-NVFP4-S2).
    #[value(name = "longlive2-nvfp4-s2")]
    Longlive2Nvfp4S2,
}

impl Variant {
    /// LongLive 2.0 and its NVFP4 releases (Wan2.2-TI2V-5B, scene cuts).
    pub fn is_longlive2(self) -> bool {
        matches!(
            self,
            Variant::Longlive2 | Variant::Longlive2Nvfp4S4 | Variant::Longlive2Nvfp4S2
        )
    }

    /// The TriAttention stats `--kv-compress` falls back to: the compiled-in
    /// LongLive-1.3B calibration on `longlive-tri` (the tiny model's own
    /// synthetic ones under `--synthetic`), none elsewhere.
    pub fn default_kv_compress(self, synthetic: bool) -> Option<PathBuf> {
        (self == Variant::LongliveTri).then(|| {
            PathBuf::from(if synthetic {
                "synthetic"
            } else {
                KV_COMPRESS_BUILTIN
            })
        })
    }

    /// The NVFP4 releases.
    pub fn is_nvfp4(self) -> bool {
        matches!(self, Variant::Longlive2Nvfp4S4 | Variant::Longlive2Nvfp4S2)
    }

    pub fn model(self) -> WanConfig {
        if self.is_longlive2() {
            WanConfig::wan22_ti2v_5b()
        } else {
            WanConfig::wan21_1_3b()
        }
    }

    pub fn rollout(self) -> CausalConfig {
        match self {
            Variant::SelfForcing => CausalConfig::self_forcing(),
            Variant::HistoryForcing => CausalConfig::history_forcing(),
            Variant::Longlive => CausalConfig::longlive(),
            Variant::LongliveInfinity => CausalConfig::longlive_infinity(),
            Variant::LongliveTri => CausalConfig::longlive(),
            Variant::Longlive2 => CausalConfig::longlive2(),
            Variant::Longlive2Nvfp4S4 => CausalConfig::longlive2_nvfp4(4),
            Variant::Longlive2Nvfp4S2 => CausalConfig::longlive2_nvfp4(2),
        }
    }

    /// `--weights native` on an NVFP4 release: its stored FourOverSix codes
    /// as they are (`model_4o6.pt`, W4A4), or TransformerEngine's recipe made
    /// at load from the merged bf16 weights (`model_te.pt`). Any other
    /// variant, or an explicit `--weights`, keeps `given`.
    pub fn weights_for(self, given: WeightQuant, src: &dyn WeightSource) -> WeightQuant {
        if !self.is_nvfp4() || given != WeightQuant::Native {
            return given;
        }
        if src.contains("blocks.0.attn1.to_q.weight.nvfp4") {
            given
        } else {
            WeightQuant::nvfp4(true, longlive_core::quant::Fp4Recipe::Te)
        }
    }

    /// The released adapter's `alpha` / `rank` (its config's `adapter:`).
    pub fn lora_alpha_rank(self) -> Option<(f32, usize)> {
        match self {
            Variant::Longlive | Variant::LongliveInfinity | Variant::LongliveTri => {
                Some((256.0, 256))
            }
            Variant::Longlive2 => Some((128.0, 128)),
            _ => None,
        }
    }

    /// What the studio calls it.
    pub fn label(self) -> &'static str {
        match self {
            Variant::SelfForcing => "Self-Forcing",
            Variant::HistoryForcing => "History Forcing",
            Variant::Longlive => "LongLive 1.0",
            Variant::LongliveInfinity => "LongLive 1.0 · Infinity-RoPE",
            Variant::LongliveTri => "LongLive 1.0 · TriAttention",
            Variant::Longlive2 => "LongLive 2.0",
            Variant::Longlive2Nvfp4S4 => "LongLive 2.0 · NVFP4 S4",
            Variant::Longlive2Nvfp4S2 => "LongLive 2.0 · NVFP4 S2",
        }
    }

    /// The base model it runs on.
    pub fn base(self) -> &'static str {
        if self.is_longlive2() {
            "Wan2.2-TI2V-5B"
        } else {
            "Wan2.1-T2V-1.3B"
        }
    }

    /// `(width, height, frames)` of the release's inference config.
    pub fn default_shape(self) -> (usize, usize, usize) {
        match self {
            // 1280×704, 128 latent frames (`image_or_video_shape`): 16
            // blocks of 8.
            Variant::Longlive2 => (1280, 704, 509),
            // `configs/nvfp4/inference_nvfp4.yaml`: 384 latent frames, 48
            // blocks of 8 (64 s at 24 fps).
            Variant::Longlive2Nvfp4S4 | Variant::Longlive2Nvfp4S2 => (1280, 704, 1533),
            // 832×480, 120 latent frames (`num_output_frames: 120`).
            _ => (832, 480, 477),
        }
    }

    pub fn cut_prefix(self) -> Option<&'static str> {
        self.is_longlive2().then_some(SCENE_CUT_PREFIX)
    }

    pub fn default_tae(self) -> TaeConfig {
        if self.is_longlive2() {
            TaeConfig::taew2_2()
        } else {
            TaeConfig::taew2_1()
        }
    }
}

/// The 4-bit K/V cache (`--kv-quant`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum KvQuant {
    /// The variant's: on for the NVFP4 releases (`kv_quant: true`), else off.
    Auto,
    /// FourOverSix NVFP4 K/V, one maximum per 8-frame block (any LongLive 2.0
    /// / Self-Forcing window cache with head_dim % 64 == 0).
    On,
    Off,
}

/// TriAttention's ranking unit (`kv_pruning_mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum KvPruning {
    /// Top-k per (layer, head): every layer keeps its own rows (the
    /// released configs).
    LayerPerHead,
    /// Top-k per head over the layers' aggregated scores: every layer keeps
    /// the same rows.
    PerHead,
}

/// How the geometric frame offsets combine (`kv_score_aggregation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum KvScoreAgg {
    Mean,
    Max,
}

/// How `per-head` pruning aggregates the layers (`kv_perhead_layer_aggregation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum KvLayerAgg {
    /// The mean of the layers' normalised scores (`mean_of_layer_max`).
    Mean,
    Max,
}

/// `--kv-compress builtin`: the compiled-in LongLive-1.3B calibration.
pub const KV_COMPRESS_BUILTIN: &str = "builtin";

/// `--kv-compress …` as a [`KvCompress`] for a model and window.
#[allow(clippy::too_many_arguments)]
pub fn kv_compress(
    stats: &Path,
    synthetic: bool,
    cfg: &WanConfig,
    ccfg: &CausalConfig,
    tpf: usize,
    budget: Option<usize>,
    every: Option<usize>,
    keep_last: Option<usize>,
    pruning: KvPruning,
    score_agg: KvScoreAgg,
    layer_agg: KvLayerAgg,
    offset_max: usize,
) -> Result<KvCompress> {
    use longlive_core::triattn::{OffsetAgg, Pruning, TriConfig, TriStats};
    let stats = if stats == Path::new("synthetic") {
        if !synthetic {
            bail!("--kv-compress synthetic needs --synthetic; give the converted calibration file");
        }
        TriStats::synthetic(cfg.layers, cfg.heads, cfg.head_dim / 2, 11)
    } else if stats == Path::new(KV_COMPRESS_BUILTIN) {
        TriStats::longlive_1_3b()?
    } else {
        TriStats::load(stats).with_context(|| format!("reading {}", stats.display()))?
    };
    let window = ccfg.cap_frames * tpf;
    let mut tri = TriConfig::released(budget.unwrap_or(window / 2), ccfg.block_frames);
    if let Some(e) = every {
        tri.every_frames = e.max(1);
    }
    if let Some(k) = keep_last {
        tri.keep_last_frames = k;
    }
    tri.pruning = match pruning {
        KvPruning::LayerPerHead => Pruning::LayerPerHead,
        KvPruning::PerHead => Pruning::PerHead {
            layer_max: layer_agg == KvLayerAgg::Max,
        },
    };
    tri.offsets = match score_agg {
        KvScoreAgg::Mean => OffsetAgg::Mean,
        KvScoreAgg::Max => OffsetAgg::Max,
    };
    tri.offset_max_frames = offset_max;
    if tri.budget_tokens >= window {
        bail!(
            "--kv-budget {} is not below the {}-frame window of {window} tokens",
            tri.budget_tokens,
            ccfg.cap_frames
        );
    }
    Ok(KvCompress {
        cfg: tri,
        stats: std::sync::Arc::new(stats),
    })
}

/// Cross-shot memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum MemoryMode {
    /// The rollout's own cache only (the release's behaviour).
    None,
    /// Anchor memory: `[global anchor, recalled anchor]` prefilled per cut.
    Anchors,
}

#[derive(clap::Args)]
pub struct LongArgs {
    #[arg(long, value_enum, default_value_t = crate::BackendKind::Auto)]
    pub backend: crate::BackendKind,
    #[arg(long, value_enum, default_value_t = Variant::Longlive)]
    pub variant: Variant,
    /// The converted base generator (`scripts/convert_longlive.py`,
    /// `scripts/convert_self_forcing.py`): a safetensors file or directory.
    #[arg(long, required_unless_present = "synthetic")]
    pub transformer: Option<PathBuf>,
    /// An adapter merged into the DiT at load, `FILE[:STRENGTH]` (repeat to
    /// stack): LongLive's `lora.pt` converted with
    /// `scripts/convert_longlive.py --state generator_lora`.
    #[arg(long = "lora")]
    pub loras: Vec<String>,
    /// TAEHV (the default) or the Wan VAE decodes each block as it comes.
    #[command(flatten)]
    pub decoder: crate::decoder::DecoderArgs,
    /// The variant's rollout on the tiny model (`WanConfig::tiny`, or
    /// `tiny_wan22` for LongLive 2.0) with synthetic weights, a tiny TAEHV
    /// (or tiny Wan VAE) and one deterministic embedding per block text: the whole CLI path
    /// (scripts, stories, memory, the Y4M) without checkpoints.
    #[arg(long)]
    pub synthetic: bool,
    #[arg(long)]
    pub width: Option<usize>,
    #[arg(long)]
    pub height: Option<usize>,
    /// Video frames (4n + 1). The rollout runs whole blocks and writes them
    /// all, so the file can be a few frames longer.
    #[arg(long)]
    pub frames: Option<usize>,
    /// A prompt; repeat for consecutive shots (spread evenly).
    #[arg(long = "prompt")]
    pub prompts: Vec<String>,
    /// A shot script: one shot per line, `N | prompt` for a shot of N
    /// blocks, `~ prompt` for a switch without a cut (see `script.rs`).
    #[arg(long)]
    pub script: Option<PathBuf>,
    /// A structured story (JSON: character / location cards, shots with
    /// lengths and cameras; see `story.rs`).
    #[arg(long)]
    pub story: Option<PathBuf>,
    /// A MovieBench movie folder (`Annotation_Shot_Desc_*/<movie>/`): its
    /// shot annotations in time order, each a cut of its own length.
    #[arg(long)]
    pub moviebench: Option<PathBuf>,
    /// First MovieBench shot to render (in time order).
    #[arg(long, default_value_t = 0)]
    pub moviebench_first: usize,
    /// MovieBench shots to render (all by default; --frames then follows them).
    #[arg(long)]
    pub moviebench_shots: Option<usize>,
    /// Cross-shot memory (LongLive 2.0): `anchors` refills the cache before
    /// every cut with the video's first block and the remembered block that
    /// best matches the new shot's characters / location (else the previous
    /// shot's last block), Agentic LongLive's memory prefill.
    #[arg(long, value_enum, default_value_t = MemoryMode::None)]
    pub memory: MemoryMode,
    /// Precomputed UMT5 embeddings instead of prompts, one file per shot.
    #[arg(long = "embeds")]
    pub embeds: Vec<PathBuf>,
    /// The checkpoint's `text_encoder/` directory (with --prompt / --script).
    #[arg(long)]
    pub text_encoder: Option<PathBuf>,
    /// `tokenizer/tokenizer.json`.
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    /// LongLive 2.0 I2V: the image's normalised Wan 2.2 latent
    /// (`scripts/encode_image_wan22.py`; `latent` `[48, 1, h, w]`).
    #[arg(long)]
    pub image_latent: Option<PathBuf>,
    /// CFG scale (UniPC variants; 1 = off, the release's default).
    #[arg(long)]
    pub guidance: Option<f32>,
    /// CFG negative prompt.
    #[arg(long)]
    pub negative_prompt: Option<String>,
    /// Latent frames the K/V cache holds (sink and block included).
    #[arg(long)]
    pub cache_frames: Option<usize>,
    /// Latent frames kept at the front of the cache.
    #[arg(long)]
    pub sink_frames: Option<usize>,
    /// TriAttention's KV compression of the window (LongLive 1.0 variants;
    /// Mao et al., WeianMao/triattention): the model's calibrated query
    /// statistics, converted with `scripts/convert_triattention_stats.py`
    /// (`assets/triattention/longlive-1.3b-calibration-81f.safetensors` for
    /// Wan2.1-T2V-1.3B), or `synthetic` with --synthetic. The cache is
    /// pruned to --kv-budget tokens after every --kv-compress-every frames
    /// and after each prompt switch's recache.
    #[arg(long)]
    pub kv_compress: Option<PathBuf>,
    /// Tokens the compressed cache keeps (default: half the window).
    #[arg(long)]
    pub kv_budget: Option<usize>,
    /// Frames between compressions (default: a block).
    #[arg(long)]
    pub kv_compress_every: Option<usize>,
    /// Most recent frames never pruned (default: a block).
    #[arg(long)]
    pub kv_keep_last: Option<usize>,
    #[arg(long, value_enum, default_value_t = KvPruning::LayerPerHead)]
    pub kv_pruning: KvPruning,
    #[arg(long, value_enum, default_value_t = KvScoreAgg::Mean)]
    pub kv_score_agg: KvScoreAgg,
    #[arg(long, value_enum, default_value_t = KvLayerAgg::Mean)]
    pub kv_layer_agg: KvLayerAgg,
    /// Largest geometric frame offset probed by the score (1, 2, 4, … ≤ this).
    #[arg(long, default_value_t = 128)]
    pub kv_offset_max: usize,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Replay recorded noise instead of the seed: a safetensors file of
    /// `noise.00000`, `noise.00001`, … in the rollout's draw order (each
    /// block's start `[C, frames, h, w]`, then DMD's re-noise draws), as
    /// `scripts/reference/release_side_by_side.py` records the release's.
    #[arg(long)]
    pub noise_replay: Option<PathBuf>,
    /// Also write the clean latents, `latents` `[C, frames, h, w]` f32.
    #[arg(long)]
    pub latents_out: Option<PathBuf>,
    #[arg(long, default_value = "long.y4m")]
    pub out: PathBuf,
    #[arg(long)]
    pub ffn_chunk: Option<usize>,
    /// DiT block weights: native | int8 | int4[-hqq][-gN][-ffn] | mxfp8 (W8A8)
    /// | nvfp4 (W4A4) | nvfp4-a16, the block-scaled ones made at load;
    /// nvfp4-te[-a16] / nvfp4-4o6[-a16] the NVFP4 release's recipes
    /// (TransformerEngine, FourOverSix). On the NVFP4 variants `native`
    /// means the release's own: a stored model_4o6 as it is, a model_te
    /// quantized with nvfp4-te.
    #[arg(long, default_value = "native")]
    pub weights: WeightQuant,
    /// The NVFP4 release's 4-bit K/V cache: auto (the variant's) | on | off.
    #[arg(long, value_enum, default_value_t = KvQuant::Auto)]
    pub kv_quant: KvQuant,
    /// 8-bit self-attention: `qk8` (INT8 Q·Kᵀ) or `pv8` (FP8 P·V as well,
    /// implies qk8), dense and K/V-cached self-attention only. Off by default.
    #[arg(long, default_value = "off")]
    pub attn8: longlive_core::attn8::Attn8,
    /// Real-ESRGAN compact model: upscale each block as it decodes.
    #[arg(long)]
    pub upscale: Option<PathBuf>,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(2..=4))]
    pub upscale_x: u8,
}

/// The model's linear modules (`<name>` of every 2-D `<name>.weight`).
pub fn linear_modules(cfg: &WanConfig) -> HashSet<String> {
    wan_manifest(cfg)
        .into_iter()
        .filter(|(n, s)| s.len() == 2 && n.ends_with(".weight"))
        .map(|(n, _)| n.trim_end_matches(".weight").to_string())
        .collect()
}

/// `FILE[:STRENGTH]`.
pub fn parse_lora(spec: &str) -> Result<(PathBuf, f32)> {
    if let Some((f, s)) = spec.rsplit_once(':')
        && let Ok(s) = s.parse::<f32>()
    {
        return Ok((PathBuf::from(f), s));
    }
    Ok((PathBuf::from(spec), 1.0))
}

/// `lora_alpha` / `r` from a PEFT `adapter_config.json` beside the adapter
/// (LongLive-Plug's `adapter_model.safetensors`), if there is one.
pub fn peft_alpha_rank(adapter: &Path) -> Result<Option<(f32, usize)>> {
    let Some(cfg) = adapter.parent().map(|d| d.join("adapter_config.json")) else {
        return Ok(None);
    };
    if !cfg.is_file() {
        return Ok(None);
    }
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg)?)
        .with_context(|| format!("parsing {}", cfg.display()))?;
    let alpha = v.get("lora_alpha").and_then(|x| x.as_f64());
    let r = v.get("r").and_then(|x| x.as_u64());
    Ok(match (alpha, r) {
        (Some(a), Some(r)) if r > 0 => Some((a as f32, r as usize)),
        _ => None,
    })
}

/// The base checkpoint with every adapter merged.
pub fn open_dit_source(
    cfg: &WanConfig,
    transformer: &Path,
    loras: &[String],
    alpha_rank: Option<(f32, usize)>,
) -> Result<Box<dyn WeightSource>> {
    let base = SafetensorsDir::open(transformer)
        .with_context(|| format!("opening {}", transformer.display()))?;
    let miss = missing(&base, &wan_manifest(cfg));
    if !miss.is_empty() {
        bail!(
            "{} tensors missing from {}, e.g. {:?} (wrong --variant?)",
            miss.len(),
            transformer.display(),
            &miss[..miss.len().min(3)]
        );
    }
    if loras.is_empty() {
        return Ok(Box::new(base));
    }
    let adapters = loras
        .iter()
        .map(|spec| {
            let (path, strength) = parse_lora(spec)?;
            let ar = peft_alpha_rank(&path)?.or(alpha_rank);
            let a = Adapter::open(&path, ar.map(|x| x.0), ar.map(|x| x.1), strength)?;
            println!(
                "lora {} ×{strength}: {} modules",
                path.display(),
                a.modules().len()
            );
            Ok(a)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Box::new(Merged::new(base, adapters, &linear_modules(cfg))?))
}

/// A deterministic stand-in for a text's UMT5 embedding (`--synthetic`).
fn synthetic_embedding(text: &str, cfg: &WanConfig) -> Vec<f32> {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in text.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    longlive_core::rng::Rng::new(h).normal(cfg.text_len * cfg.text_dim)
}

/// The script from --script / --story / --moviebench / --prompt / --embeds.
fn script(a: &LongArgs, fps: usize, block_frames: usize) -> Result<Script> {
    let given = [
        a.script.is_some(),
        a.story.is_some(),
        a.moviebench.is_some(),
        !a.prompts.is_empty(),
        !a.embeds.is_empty(),
    ];
    if given.iter().filter(|g| **g).count() != 1 {
        bail!(
            "give exactly one of --script, --story, --moviebench, --prompt (repeatable), \
             --embeds (repeatable)"
        );
    }
    let read =
        |p: &Path| std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()));
    let mut s = if let Some(p) = &a.script {
        Script::parse_text(&read(p)?).map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))?
    } else if let Some(p) = &a.story {
        crate::story::parse_story(&read(p)?, fps, block_frames)
            .with_context(|| p.display().to_string())?
    } else if let Some(d) = &a.moviebench {
        crate::story::parse_moviebench(
            d,
            fps,
            block_frames,
            a.moviebench_first,
            a.moviebench_shots,
        )?
    } else if !a.prompts.is_empty() {
        Script::parse_text(&a.prompts.join("\n")).map_err(|e| anyhow::anyhow!("--prompt: {e}"))?
    } else {
        Script {
            // Placeholder texts: one shot per embeddings file.
            shots: a
                .embeds
                .iter()
                .map(|p| longlive_model::script::Shot {
                    prompt: p.display().to_string(),
                    blocks: None,
                    cut: true,
                    entities: Vec::new(),
                    location: None,
                })
                .collect(),
            negative: None,
        }
    };
    if a.negative_prompt.is_some() {
        s.negative = a.negative_prompt.clone();
    }
    Ok(s)
}

pub fn run<B: Backend>(be: &B, a: &LongArgs) -> Result<()> {
    let mut cfg = if a.synthetic {
        if a.variant.is_longlive2() {
            WanConfig::tiny_wan22()
        } else {
            WanConfig::tiny()
        }
    } else {
        a.variant.model()
    };
    let mut ccfg = a.variant.rollout();
    if a.image_latent.is_some() && a.variant.is_longlive2() {
        // `configs/inference_i2v.yaml` (`configs/nvfp4/inference_i2v_nvfp4.yaml`):
        // frame 0 of the first block is held at the image latent.
        ccfg.independent_first_frame = true;
    }
    match a.kv_quant {
        KvQuant::Auto => {}
        KvQuant::On => ccfg.kv_quant = true,
        KvQuant::Off => ccfg.kv_quant = false,
    }
    if a.synthetic && ccfg.kv_quant {
        // The 4-bit cache packs 64-channel rows: the tiny model's heads grow.
        cfg.head_dim = 64;
    }
    if let Some(c) = a.cache_frames {
        ccfg.cap_frames = c;
    }
    if let Some(s) = a.sink_frames {
        ccfg.sink_frames = s;
    }
    if let Some(g) = a.guidance {
        ccfg.guidance_scale = g;
    }
    let script = script(a, cfg.fps, ccfg.block_frames)?;
    let (dw, dh, df) = if a.synthetic {
        (96, 64, a.variant.default_shape().2)
    } else {
        a.variant.default_shape()
    };
    // A script whose every shot has a length sets the video's length.
    let scripted = script
        .shots
        .iter()
        .map(|s| s.blocks)
        .sum::<Option<usize>>()
        .map(|b| {
            let first = if ccfg.independent_first_frame && a.image_latent.is_none() {
                1
            } else {
                ccfg.block_frames
            };
            // b blocks: `first` latent frames, then b − 1 whole blocks.
            4 * (first + (b.max(1) - 1) * ccfg.block_frames - 1) + 1
        });
    let g = Geometry {
        width: a.width.unwrap_or(dw),
        height: a.height.unwrap_or(dh),
        frames: a.frames.or(scripted).unwrap_or(df),
    };
    g.validate(&cfg)?;
    if a.memory == MemoryMode::Anchors && ccfg.switch_recache {
        bail!(
            "--memory anchors needs scene cuts (--variant longlive2); {:?} switches prompts",
            a.variant
        );
    }
    if ccfg.guidance_scale != 1.0 && script.negative.is_none() && a.embeds.is_empty() {
        bail!("--guidance needs --negative-prompt (or a story's \"negative\")");
    }
    let (lt, lh, lw) = g.latent_for(&cfg);
    let kv_compress_stats = a
        .kv_compress
        .clone()
        .or_else(|| a.variant.default_kv_compress(a.synthetic));
    if let Some(stats) = &kv_compress_stats {
        if a.variant.is_longlive2() || a.variant == Variant::HistoryForcing {
            bail!("--kv-compress is LongLive 1.0's window (longlive, self-forcing)");
        }
        let tpf = (lh / cfg.patch) * (lw / cfg.patch);
        ccfg.tri = Some(kv_compress(
            stats,
            a.synthetic,
            &cfg,
            &ccfg,
            tpf,
            a.kv_budget,
            a.kv_compress_every,
            a.kv_keep_last,
            a.kv_pruning,
            a.kv_score_agg,
            a.kv_layer_agg,
            a.kv_offset_max,
        )?);
    }
    // Blocks: a one-frame first block with `independent_first_frame` and no
    // image, then whole blocks.
    let first = if ccfg.independent_first_frame && a.image_latent.is_none() {
        1
    } else {
        ccfg.block_frames
    };
    let blocks = 1 + lt.saturating_sub(first).div_ceil(ccfg.block_frames);
    let plan = script.plan(blocks, a.variant.cut_prefix());
    println!("{}", be.name());

    // Prompts: each distinct block text once.
    let mut texts: Vec<String> = Vec::new();
    for p in &plan {
        if !texts.contains(&p.text) {
            texts.push(p.text.clone());
        }
    }
    let t0 = std::time::Instant::now();
    let (embeds, negative): (Vec<Vec<f32>>, Option<Vec<f32>>) = if a.synthetic {
        let fake = |t: &str| synthetic_embedding(t, &cfg);
        let n =
            (ccfg.guidance_scale != 1.0).then(|| fake(script.negative.as_deref().unwrap_or("")));
        (texts.iter().map(|t| fake(t)).collect(), n)
    } else if a.embeds.is_empty() {
        let (Some(tok), Some(te)) = (&a.tokenizer, &a.text_encoder) else {
            bail!("prompts need --text-encoder and --tokenizer (or give --embeds)");
        };
        let enc = longlive_text::PromptEncoder::open(tok, te, longlive_text::Umt5Config::xxl())?;
        let e = texts
            .iter()
            .map(|t| enc.encode(t))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let n = if ccfg.guidance_scale != 1.0 {
            script
                .negative
                .as_deref()
                .map(|t| enc.encode(t))
                .transpose()?
        } else {
            None
        };
        (e, n)
    } else {
        if a.variant.cut_prefix().is_some() && script.shots.len() > 1 {
            eprintln!(
                "note: --embeds cannot carry LongLive 2.0's scene-cut prefix; encode \
                 \"{SCENE_CUT_PREFIX}<prompt>\" for each cut shot's first block yourself"
            );
        }
        let e = texts
            .iter()
            .map(|t| crate::gallery::load_embeds(Path::new(t), &cfg))
            .collect::<Result<Vec<_>>>()?;
        (e, None)
    };
    println!(
        "{} prompts encoded in {:.1}s",
        texts.len(),
        t0.elapsed().as_secs_f64()
    );

    let t0 = std::time::Instant::now();
    let mut dit = match &a.transformer {
        _ if a.synthetic => WanDit::load_with(
            be,
            cfg.clone(),
            &Synthetic { seed: 1 },
            a.variant.weights_for(a.weights, &Synthetic { seed: 1 }),
        )?,
        Some(tr) => {
            let src = open_dit_source(&cfg, tr, &a.loras, a.variant.lora_alpha_rank())?;
            let weights = a.variant.weights_for(a.weights, src.as_ref());
            if weights != a.weights {
                println!("{}: block linears as {weights}", a.variant.label());
            }
            WanDit::load_with(be, cfg.clone(), src.as_ref(), weights)?
        }
        None => bail!("--transformer is required without --synthetic"),
    };
    dit.set_attn8(a.attn8);
    let decoder =
        crate::decoder::Decoder::load(be, &a.decoder, &cfg, a.synthetic, a.variant.default_tae())?;
    let up = a
        .upscale
        .as_deref()
        .map(|p| crate::upscale::load(be, p, a.upscale_x as usize))
        .transpose()?;
    let prompts: Vec<_> = embeds.iter().map(|e| dit.prepare_prompt(be, e)).collect();
    let neg = negative.as_ref().map(|e| dit.prepare_prompt(be, e));
    be.sync();
    println!("load {:.1}s", t0.elapsed().as_secs_f64());

    println!(
        "{:?}: {blocks} blocks ({} latent frames each{}), cache {} (sink {}, {:?}), {:?}, {} shots",
        a.variant,
        ccfg.block_frames,
        if first == 1 { ", the first one" } else { "" },
        ccfg.cap_frames,
        ccfg.sink_frames,
        ccfg.memory,
        ccfg.sampler,
        script.shots.len()
    );
    if let Some(t) = &ccfg.tri {
        println!(
            "TriAttention: budget {} tokens of {}, every {} frames, last {} kept, {:?}, {:?} over {} offsets",
            t.cfg.budget_tokens,
            ccfg.cap_frames * (lh / cfg.patch) * (lw / cfg.patch),
            t.cfg.every_frames,
            t.cfg.keep_last_frames,
            t.cfg.pruning,
            t.cfg.offsets,
            t.cfg.offset_count()
        );
    }
    let mut roll = CausalRollout::new(
        be,
        &dit,
        ccfg.clone(),
        (lh, lw),
        a.ffn_chunk.unwrap_or(usize::MAX),
        a.seed,
    )?;
    if let Some(p) = &a.noise_replay {
        let n = longlive_core::rng::Noise::replay(p)?;
        println!(
            "noise: {} recorded draws from {}",
            n.remaining(),
            p.display()
        );
        roll.set_noise(n);
    }
    // Clean latents per block, `[C, nf, h, w]` each, for `--latents-out`.
    let mut kept: Vec<(usize, Vec<f32>)> = Vec::new();
    if let Some(p) = &a.image_latent {
        let st = SafetensorsDir::open(p)?;
        let z = st
            .get("latent", &[cfg.in_channels, 1, lh, lw])
            .or_else(|_| st.get("latent", &[cfg.in_channels, lh, lw]))
            .with_context(|| {
                format!(
                    "{}: `latent` must be [{}, 1, {lh}, {lw}]",
                    p.display(),
                    cfg.in_channels
                )
            })?;
        roll.set_image(be, &z)?;
    }
    let fps = cfg.fps as u32;
    let mut bank = AnchorBank::default();
    let mut st = decoder.stream();
    let mut y4m: Option<crate::Y4m> = None;
    let (mut frames, mut first_frame) = (0, None);
    // `LONGLIVE_PROFILE=1`: one table for the denoise (memory prefills and
    // recaches included) and one for the decode, from here on.
    be.profile_reset();
    let t0 = std::time::Instant::now();
    for (b, p) in plan.iter().enumerate() {
        be.profile_phase("denoise");
        let tb = std::time::Instant::now();
        let pi = texts.iter().position(|t| *t == p.text).expect("encoded");
        if p.new_shot && script.shots.len() > 1 {
            let t: String = p.text.chars().take(240).collect();
            println!("block {b}: shot {} text: {t}", p.shot);
        }
        // Wan 2.1 variants have no scene cut: every new shot is a switch
        // that recaches the window under the new prompt (LongLive 1.0).
        if p.new_shot && ccfg.switch_recache {
            roll.switch_prompt(be, &prompts[pi], neg.as_ref())?;
            println!("block {b}: shot {} (prompt switch, recache)", p.shot);
        }
        // Anchor memory: refill the cache before every cut.
        if p.cut && a.memory == MemoryMode::Anchors {
            let shot = &script.shots[p.shot];
            let mut mem: Vec<&Anchor> = Vec::new();
            if let Some(g) = bank.global() {
                mem.push(g);
            }
            let (m, why) = bank.recall(&shot.entities, shot.location.as_deref());
            if let Some(m) = m.or(bank.last.as_ref())
                && !mem
                    .iter()
                    .any(|g| std::ptr::eq(*g, m) || g.latent == m.latent)
            {
                mem.push(m);
            }
            let blocks: Vec<(&[f32], &longlive_model::dit::Prompt<B>)> = mem
                .iter()
                .map(|m| {
                    let i = texts.iter().position(|t| *t == m.text).expect("encoded");
                    (m.latent.as_slice(), &prompts[i])
                })
                .collect();
            roll.prefill(be, &blocks, neg.as_ref())?;
            println!(
                "block {b}: memory [{}] ({})",
                mem.iter()
                    .map(|m| format!("shot {}", m.shot))
                    .collect::<Vec<_>>()
                    .join(", "),
                match why {
                    Recall::Interpolate { shot, score } => {
                        format!("recalled shot {shot}, score {score}")
                    }
                    Recall::Extrapolate => "nothing matches: previous shot".into(),
                }
            );
        }
        let nf = roll.next_block_frames();
        let x = roll.next_block_with(
            be,
            &BlockInput {
                prompt: &prompts[pi],
                negative: neg.as_ref(),
                scene_cut: p.cut && !ccfg.switch_recache,
            },
        )?;
        if a.memory == MemoryMode::Anchors && nf == ccfg.block_frames {
            let n = cfg.out_channels * nf * lh * lw;
            let mut latent = be.download(x);
            latent.truncate(n);
            let shot = &script.shots[p.shot];
            let anchor = Anchor {
                shot: p.shot,
                latent,
                text: p.text.clone(),
                entities: shot.entities.clone(),
                location: shot.location.clone(),
            };
            if bank.anchors.last().is_none_or(|l| l.shot != p.shot) {
                bank.remember_first(anchor.clone());
            }
            bank.remember_last(anchor);
        }
        if a.latents_out.is_some() {
            let mut latent = be.download(x);
            latent.truncate(cfg.out_channels * nf * lh * lw);
            kept.push((nf, latent));
        }
        let den = tb.elapsed().as_secs_f64();
        be.profile_phase("decode");
        let crate::decoder::Packed {
            buf: packed,
            frames: n,
            h,
            w,
        } = decoder.block(be, &mut st, x, nf, lh, lw);
        let (rgb, h, w) = match &up {
            Some(up) => {
                be.profile_phase("upscale");
                let s = up.output_scale();
                (
                    crate::upscale::frames(be, up, &packed, n, h, w),
                    h * s,
                    w * s,
                )
            }
            None => {
                let raw = be.download_rgba8(&packed);
                (
                    longlive_core::backend::rgba_to_rgb(&raw[..n * h * w * 4]),
                    h,
                    w,
                )
            }
        };
        let y = match y4m.as_mut() {
            Some(y) => y,
            None => y4m.insert(crate::Y4m::create(&a.out, w, h, fps)?),
        };
        y.frames(&rgb)?;
        frames += n;
        first_frame.get_or_insert(t0.elapsed().as_secs_f64());
        println!(
            "block {b} (shot {}{}): denoise {den:.2}s  decode {:.2}s  {n} frames ({frames} total, {:.1} fps so far)",
            p.shot,
            if p.cut { ", cut" } else { "" },
            tb.elapsed().as_secs_f64() - den,
            frames as f64 / t0.elapsed().as_secs_f64()
        );
    }
    let total = t0.elapsed().as_secs_f64();
    println!(
        "{frames} frames ({:.1} s at {fps} fps) in {total:.2}s ({:.1} fps, first frames at {:.2}s)",
        frames as f64 / fps as f64,
        frames as f64 / total,
        first_frame.unwrap_or(0.0)
    );
    println!("wrote {}", a.out.display());
    if let Some(r) = be.profile_report() {
        print!("{r}");
    }
    if roll.noise_remaining() > 0 {
        println!(
            "note: {} replayed noise draws left unused",
            roll.noise_remaining()
        );
    }
    if let Some(p) = &a.latents_out {
        let c = cfg.out_channels;
        let plane = lh * lw;
        let total: usize = kept.iter().map(|k| k.0).sum();
        let mut all = vec![0f32; c * total * plane];
        let mut f0 = 0;
        for (nf, l) in &kept {
            for ch in 0..c {
                let src = &l[ch * nf * plane..(ch + 1) * nf * plane];
                let dst = (ch * total + f0) * plane;
                all[dst..dst + nf * plane].copy_from_slice(src);
            }
            f0 += nf;
        }
        longlive_core::export::write(
            p,
            &[(
                "latents".into(),
                safetensors::Dtype::F32,
                vec![c, total, lh, lw],
                longlive_core::export::f32_bytes(&all),
            )],
            Default::default(),
        )?;
        println!("wrote {} ([{c}, {total}, {lh}, {lw}])", p.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lora_specs() {
        assert_eq!(
            parse_lora("a/b.safetensors:0.5").unwrap(),
            (PathBuf::from("a/b.safetensors"), 0.5)
        );
        assert_eq!(
            parse_lora("C:/x.safetensors").unwrap(),
            (PathBuf::from("C:/x.safetensors"), 1.0)
        );
    }

    #[test]
    fn linears_cover_the_blocks() {
        let l = linear_modules(&WanConfig::wan21_1_3b());
        assert!(l.contains("blocks.0.attn1.to_q"));
        assert!(l.contains("blocks.29.ffn.net.2"));
    }

    #[test]
    fn release_shapes_validate() {
        for v in [
            Variant::Longlive,
            Variant::Longlive2,
            Variant::Longlive2Nvfp4S4,
        ] {
            let (w, h, f) = v.default_shape();
            Geometry {
                width: w,
                height: h,
                frames: f,
            }
            .validate(&v.model())
            .unwrap();
        }
    }
}
