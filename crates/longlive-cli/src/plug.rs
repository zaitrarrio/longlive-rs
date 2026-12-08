//! `longlive plug`: LongLive-Plug's transfer recipe on a dense Wan DiT
//! (`LongLive-Plug/inference.py`, README "Transfer inference"): the few-step
//! LoRA at 1.0 and the CFG LoRA at 0.5 merged into the downstream DiT, then
//! 4 UniPC steps at shift 5 with guidance 1 (one forward per step).

use anyhow::{Result, bail};
use longlive_core::{
    Backend,
    config::{TaeConfig, WanConfig},
    geometry::Geometry,
    quant::WeightQuant,
    schedule::DmdSchedule,
    weights::{SafetensorsDir, missing, tae_manifest},
};
use longlive_model::{
    dit::WanDit,
    pipeline::{Options, Pipeline, Timings},
    taehv::TaeHv,
};
use std::path::PathBuf;

/// The backbone families LongLive-Plug ships adapters for (MiniMax-H3 lives
/// in h3-rs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Family {
    /// Wan2.1-T2V-14B and its descendants: 832×480, 81 frames.
    Wan21_14b,
    /// Wan2.2-TI2V-5B and its descendants: 1280×704, 125 frames.
    Wan22_5b,
    /// Wan2.1-T2V-1.3B (no released adapters; for local adapters and tests).
    Wan21_1_3b,
}

impl Family {
    pub fn model(self) -> WanConfig {
        match self {
            Family::Wan21_14b => WanConfig::wan21_14b(),
            Family::Wan22_5b => WanConfig::wan22_ti2v_5b(),
            Family::Wan21_1_3b => WanConfig::wan21_1_3b(),
        }
    }

    /// `inference.py`'s defaults: `wan_default_config` resolution, 81 frames
    /// for Wan2.1, 125 for the 5B few-step recipe.
    pub fn default_shape(self) -> (usize, usize, usize) {
        match self {
            Family::Wan22_5b => (1280, 704, 125),
            _ => (832, 480, 81),
        }
    }

    fn default_tae(self) -> TaeConfig {
        match self {
            Family::Wan22_5b => TaeConfig::taew2_2(),
            _ => TaeConfig::taew2_1(),
        }
    }
}

#[derive(clap::Args)]
pub struct PlugArgs {
    #[arg(long, value_enum, default_value_t = crate::BackendKind::Auto)]
    pub backend: crate::BackendKind,
    #[arg(long, value_enum, default_value_t = Family::Wan22_5b)]
    pub family: Family,
    /// The downstream DiT (Diffusers names; `scripts/convert_longlive.py`
    /// converts native Wan names). Parameters the DiT does not use (a
    /// downstream model's extra branches) are left alone.
    #[arg(long)]
    pub transformer: PathBuf,
    /// The Few-Step LoRA (`adapter_model.safetensors`).
    #[arg(long)]
    pub few_step: Option<PathBuf>,
    #[arg(long, default_value_t = 1.0)]
    pub few_step_weight: f32,
    /// The CFG LoRA (distilled guidance).
    #[arg(long)]
    pub cfg_lora: Option<PathBuf>,
    /// Its weight: the guidance strength (the release: 0.5).
    #[arg(long, default_value_t = 0.5)]
    pub cfg_weight: f32,
    /// More adapters, `FILE[:STRENGTH]`.
    #[arg(long = "lora")]
    pub loras: Vec<String>,
    #[arg(long)]
    pub tae: PathBuf,
    #[arg(long)]
    pub prompt: Option<String>,
    #[arg(long)]
    pub embeds: Option<PathBuf>,
    #[arg(long)]
    pub text_encoder: Option<PathBuf>,
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    #[arg(long)]
    pub width: Option<usize>,
    #[arg(long)]
    pub height: Option<usize>,
    #[arg(long)]
    pub frames: Option<usize>,
    #[arg(long, default_value_t = 4)]
    pub steps: usize,
    #[arg(long, default_value_t = 5.0)]
    pub shift: f64,
    /// Sampler CFG (1 = one forward per step, the recipe).
    #[arg(long, default_value_t = 1.0)]
    pub guidance: f32,
    #[arg(long)]
    pub negative_prompt: Option<String>,
    #[arg(long, default_value_t = 20261000)]
    pub seed: u64,
    #[arg(long, default_value = "plug.y4m")]
    pub out: PathBuf,
    #[arg(long)]
    pub ffn_chunk: Option<usize>,
    #[arg(long, default_value_t = 2)]
    pub tae_chunk: usize,
    /// DiT block weights: native | int8 | int4[-hqq][-gN][-ffn] | mxfp8 (W8A8)
    /// | nvfp4 (W4A4) | nvfp4-a16, quantized at load after the adapters merge.
    #[arg(long, default_value = "native")]
    pub weights: WeightQuant,
    /// Start from recorded noise instead of the seed: `noise.00000`
    /// `[C, F, h, w]` (`release_side_by_side.py`'s layout).
    #[arg(long)]
    pub noise_replay: Option<PathBuf>,
    /// Also write the denoised latent, `latents` `[C, F, h, w]` f32.
    #[arg(long)]
    pub latents_out: Option<PathBuf>,
}

pub fn run<B: Backend>(be: &B, a: &PlugArgs) -> Result<()> {
    let cfg = a.family.model();
    let (dw, dh, df) = a.family.default_shape();
    let g = Geometry {
        width: a.width.unwrap_or(dw),
        height: a.height.unwrap_or(dh),
        frames: a.frames.unwrap_or(df),
    };
    g.validate(&cfg)?;
    let tcfg = TaeConfig::from_file_name(&a.tae.to_string_lossy())
        .unwrap_or_else(|| a.family.default_tae());
    if tcfg.latent_channels != cfg.out_channels {
        bail!(
            "{} decodes {}-channel latents; {:?} makes {}",
            a.tae.display(),
            tcfg.latent_channels,
            a.family,
            cfg.out_channels
        );
    }
    let mut loras = a.loras.clone();
    if let Some(f) = &a.few_step {
        loras.push(format!("{}:{}", f.display(), a.few_step_weight));
    }
    if let Some(f) = &a.cfg_lora {
        loras.push(format!("{}:{}", f.display(), a.cfg_weight));
    }
    if loras.is_empty() {
        eprintln!(
            "note: no adapter given: the downstream model runs as is at {} steps",
            a.steps
        );
    }
    if a.guidance != 1.0 && a.negative_prompt.is_none() {
        bail!("--guidance needs --negative-prompt");
    }
    println!("{}", be.name());
    let t0 = std::time::Instant::now();
    let (e, neg) = match (&a.prompt, &a.embeds) {
        (Some(p), None) => {
            let (Some(tok), Some(te)) = (&a.tokenizer, &a.text_encoder) else {
                bail!("--prompt needs --text-encoder and --tokenizer");
            };
            let enc =
                longlive_text::PromptEncoder::open(tok, te, longlive_text::Umt5Config::xxl())?;
            let n = if a.guidance != 1.0 {
                a.negative_prompt
                    .as_deref()
                    .map(|t| enc.encode(t))
                    .transpose()?
            } else {
                None
            };
            (enc.encode(p)?, n)
        }
        (None, Some(path)) => (crate::gallery::load_embeds(path, &cfg)?, None),
        _ => bail!("give one of --prompt, --embeds"),
    };
    if a.guidance != 1.0 && neg.is_none() {
        bail!("CFG from --embeds needs the text encoder for the negative prompt");
    }
    println!("prompt {:.1}s", t0.elapsed().as_secs_f64());
    let t0 = std::time::Instant::now();
    // Released recipes use alpha = rank (scale 1) unless the file says.
    let src = crate::long::open_dit_source(&cfg, &a.transformer, &loras, None)?;
    let dit = WanDit::load_with(be, cfg.clone(), src.as_ref(), a.weights)?;
    drop(src);
    let tsrc = SafetensorsDir::open(&a.tae)?;
    let miss = missing(&tsrc, &tae_manifest(&tcfg));
    if !miss.is_empty() {
        bail!(
            "{} is missing {:?}",
            a.tae.display(),
            &miss[..miss.len().min(3)]
        );
    }
    let pipe = Pipeline {
        dit,
        tae: TaeHv::load(be, tcfg, &tsrc)?,
        // Unused: the UniPC denoise has its own schedule.
        schedule: DmdSchedule::fastwan_1_3b(),
    };
    be.sync();
    println!("load {:.1}s", t0.elapsed().as_secs_f64());
    let opt = Options {
        geometry: g,
        seed: a.seed,
        ffn_chunk: a.ffn_chunk.unwrap_or(usize::MAX),
        tae_chunk: a.tae_chunk,
        attention: Some(longlive_model::Attention::Dense),
    };
    let mut t = Timings::default();
    let t0 = std::time::Instant::now();
    let noise = match &a.noise_replay {
        Some(p) => {
            let mut n = longlive_core::rng::Noise::replay(p)?;
            let v = n.normal(g.latent_len(&cfg))?;
            if n.remaining() > 0 {
                bail!(
                    "{}: {} draws left unused; plug takes one",
                    p.display(),
                    n.remaining()
                );
            }
            v
        }
        None => longlive_core::rng::Rng::new(a.seed).normal(g.latent_len(&cfg)),
    };
    let latent = pipe.denoise_unipc_from(
        be,
        noise,
        &e,
        neg.as_deref(),
        a.steps,
        a.shift,
        a.guidance,
        &opt,
        &mut t,
        &mut |_| {},
    )?;
    if let Some(p) = &a.latents_out {
        let (lt, lh, lw) = g.latent_for(&cfg);
        longlive_core::export::write(
            p,
            &[(
                "latents".into(),
                safetensors::Dtype::F32,
                vec![cfg.out_channels, lt, lh, lw],
                longlive_core::export::f32_bytes(&latent),
            )],
            Default::default(),
        )?;
        println!("wrote {}", p.display());
    }
    let video = pipe.decode(be, &latent, &g, a.tae_chunk, &mut t);
    println!(
        "total {:.2}s  denoise {:.2}s ({:?})  decode {:.2}s",
        t0.elapsed().as_secs_f64(),
        t.denoise_s(),
        t.steps_s
            .iter()
            .map(|s| format!("{s:.2}"))
            .collect::<Vec<_>>(),
        t.decode_s
    );
    crate::write_y4m(&a.out, &video, cfg.fps as u32)?;
    println!(
        "wrote {} ({} frames {}x{})",
        a.out.display(),
        video.frames,
        video.width,
        video.height
    );
    Ok(())
}
