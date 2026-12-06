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
    weights::{SafetensorsDir, WeightSource, missing, tae_manifest, wan_manifest},
};
use longlive_model::{
    causal::{BlockInput, CausalConfig, CausalRollout},
    dit::WanDit,
    script::{SCENE_CUT_PREFIX, Script},
    taehv::TaeHv,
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
    /// NVlabs LongLive 2.0 (Wan2.2-TI2V-5B + its rank-128 LoRA): 8-frame
    /// blocks, 32-frame window, multi-shot sinks, UniPC 4 steps, I2V.
    Longlive2,
}

impl Variant {
    pub fn model(self) -> WanConfig {
        match self {
            Variant::Longlive2 => WanConfig::wan22_ti2v_5b(),
            _ => WanConfig::wan21_1_3b(),
        }
    }

    pub fn rollout(self) -> CausalConfig {
        match self {
            Variant::SelfForcing => CausalConfig::self_forcing(),
            Variant::HistoryForcing => CausalConfig::history_forcing(),
            Variant::Longlive => CausalConfig::longlive(),
            Variant::LongliveInfinity => CausalConfig::longlive_infinity(),
            Variant::Longlive2 => CausalConfig::longlive2(),
        }
    }

    /// The released adapter's `alpha` / `rank` (its config's `adapter:`).
    fn lora_alpha_rank(self) -> Option<(f32, usize)> {
        match self {
            Variant::Longlive | Variant::LongliveInfinity => Some((256.0, 256)),
            Variant::Longlive2 => Some((128.0, 128)),
            _ => None,
        }
    }

    /// `(width, height, frames)` of the release's inference config.
    pub fn default_shape(self) -> (usize, usize, usize) {
        match self {
            // 1280×704, 121 latent frames: 1 + 15 blocks of 8.
            Variant::Longlive2 => (1280, 704, 481),
            // 832×480, 120 latent frames (`num_output_frames: 120`).
            _ => (832, 480, 477),
        }
    }

    fn cut_prefix(self) -> Option<&'static str> {
        (self == Variant::Longlive2).then_some(SCENE_CUT_PREFIX)
    }

    fn default_tae(self) -> TaeConfig {
        match self {
            Variant::Longlive2 => TaeConfig::taew2_2(),
            _ => TaeConfig::taew2_1(),
        }
    }
}

#[derive(clap::Args)]
pub struct LongArgs {
    #[arg(long, value_enum, default_value_t = crate::BackendKind::Auto)]
    pub backend: crate::BackendKind,
    #[arg(long, value_enum, default_value_t = Variant::Longlive)]
    pub variant: Variant,
    /// The converted base generator (`scripts/convert_longlive.py`,
    /// `scripts/convert_self_forcing.py`): a safetensors file or directory.
    #[arg(long)]
    pub transformer: PathBuf,
    /// An adapter merged into the DiT at load, `FILE[:STRENGTH]` (repeat to
    /// stack): LongLive's `lora.pt` converted with
    /// `scripts/convert_longlive.py --state generator_lora`.
    #[arg(long = "lora")]
    pub loras: Vec<String>,
    /// TAEHV decoder: `taew2_1.safetensors` (Wan 2.1 variants) or
    /// `taew2_2.safetensors` (LongLive 2.0).
    #[arg(long)]
    pub tae: PathBuf,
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
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    #[arg(long, default_value = "long.y4m")]
    pub out: PathBuf,
    #[arg(long)]
    pub ffn_chunk: Option<usize>,
    /// DiT block weights: native | int8 | int4[-hqq][-gN][-ffn].
    #[arg(long, default_value = "native")]
    pub weights: WeightQuant,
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

/// The script from --script / --prompt / --embeds.
fn script(a: &LongArgs) -> Result<Script> {
    let mut s = match (&a.script, a.prompts.is_empty(), a.embeds.is_empty()) {
        (Some(p), true, true) => Script::parse_text(
            &std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?,
        )
        .map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))?,
        (None, false, true) => Script::parse_text(&a.prompts.join("\n"))
            .map_err(|e| anyhow::anyhow!("--prompt: {e}"))?,
        (None, true, false) => Script {
            // Placeholder texts: one shot per embeddings file.
            shots: a
                .embeds
                .iter()
                .map(|p| longlive_model::script::Shot {
                    prompt: p.display().to_string(),
                    blocks: None,
                    cut: true,
                })
                .collect(),
            negative: None,
        },
        _ => bail!("give exactly one of --script, --prompt (repeatable), --embeds (repeatable)"),
    };
    s.negative = a.negative_prompt.clone();
    Ok(s)
}

pub fn run<B: Backend>(be: &B, a: &LongArgs) -> Result<()> {
    let cfg = a.variant.model();
    let mut ccfg = a.variant.rollout();
    if let Some(c) = a.cache_frames {
        ccfg.cap_frames = c;
    }
    if let Some(s) = a.sink_frames {
        ccfg.sink_frames = s;
    }
    if let Some(g) = a.guidance {
        ccfg.guidance_scale = g;
    }
    let (dw, dh, df) = a.variant.default_shape();
    let g = Geometry {
        width: a.width.unwrap_or(dw),
        height: a.height.unwrap_or(dh),
        frames: a.frames.unwrap_or(df),
    };
    g.validate(&cfg)?;
    let tcfg = TaeConfig::from_file_name(&a.tae.to_string_lossy())
        .unwrap_or_else(|| a.variant.default_tae());
    if tcfg.latent_channels != cfg.out_channels {
        bail!(
            "{} decodes {}-channel latents; {:?} makes {} (taew2_1 for Wan 2.1, taew2_2 for 2.2)",
            a.tae.display(),
            tcfg.latent_channels,
            a.variant,
            cfg.out_channels
        );
    }
    if ccfg.guidance_scale != 1.0 && a.negative_prompt.is_none() && a.embeds.is_empty() {
        bail!("--guidance needs --negative-prompt");
    }
    let script = script(a)?;
    let (lt, lh, lw) = g.latent_for(&cfg);
    // Blocks: the one-frame first block of T2V LongLive 2.0, then whole blocks.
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
    let (embeds, negative): (Vec<Vec<f32>>, Option<Vec<f32>>) = if a.embeds.is_empty() {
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
    let src = open_dit_source(&cfg, &a.transformer, &a.loras, a.variant.lora_alpha_rank())?;
    let dit = WanDit::load_with(be, cfg.clone(), src.as_ref(), a.weights)?;
    drop(src);
    let tsrc = SafetensorsDir::open(&a.tae)?;
    let miss = missing(&tsrc, &tae_manifest(&tcfg));
    if !miss.is_empty() {
        bail!(
            "{} tensors missing from {}, e.g. {:?}",
            miss.len(),
            a.tae.display(),
            &miss[..miss.len().min(3)]
        );
    }
    let taehv = TaeHv::load(be, tcfg, &tsrc)?;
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
    let mut roll = CausalRollout::new(
        be,
        &dit,
        ccfg.clone(),
        (lh, lw),
        a.ffn_chunk.unwrap_or(usize::MAX),
        a.seed,
    )?;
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
    let mut st = taehv.state();
    let mut y4m: Option<crate::Y4m> = None;
    let (mut frames, mut first_frame) = (0, None);
    let t0 = std::time::Instant::now();
    for (b, p) in plan.iter().enumerate() {
        let tb = std::time::Instant::now();
        let pi = texts.iter().position(|t| *t == p.text).expect("encoded");
        // Wan 2.1 variants have no scene cut: every new shot is a switch
        // that recaches the window under the new prompt (LongLive 1.0).
        if p.new_shot && ccfg.switch_recache {
            roll.switch_prompt(be, &prompts[pi], neg.as_ref())?;
            println!("block {b}: shot {} (prompt switch, recache)", p.shot);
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
        let chunk = taehv.launch_chunk_dev(be, &mut st, x, nf, lh, lw);
        let den = tb.elapsed().as_secs_f64();
        let packed = chunk.pack(be);
        let (n, h, w) = chunk.dims();
        let (rgb, h, w) = match &up {
            Some(up) => {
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
        for v in [Variant::Longlive, Variant::Longlive2] {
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
