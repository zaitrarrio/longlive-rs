//! `fastwan`: plan, check, bench and generate FastWan on CPU, WebGPU or CUDA.

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use longlive_core::{
    Backend,
    config::{TaeConfig, WanConfig},
    geometry::Geometry,
    plan::{Device, plan},
    schedule::DmdSchedule,
    weights::{SafetensorsDir, Synthetic, missing, tae_manifest, wan_manifest},
};
use longlive_model::{
    Video,
    dit::WanDit,
    pipeline::{Options, Pipeline},
    taehv::TaeHv,
};
use std::path::{Path, PathBuf};

mod decoder;
mod encode_image;
mod gallery;
mod long;
mod plug;
mod serve;
mod story;
mod upscale;
mod worker;

#[derive(Parser)]
#[command(
    name = "longlive",
    about = "FastWan text-to-video on CPU, WebGPU, CUDA or TPU"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum BackendKind {
    /// CUDA when built in and a device is present, else a TPU on a Cloud TPU VM (libtpu + a TPU device node), else WebGPU (Vulkan/DX12/Metal: NVIDIA, AMD, Intel, Apple).
    Auto,
    Cpu,
    Wgpu,
    Cuda,
    /// Google TPU through libtpu's PJRT C API (`LONGLIVE_PJRT_PLUGIN` names another plugin).
    Tpu,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum AttnKind {
    /// VSA on a checkpoint that carries to_gate_compress (FastWan) at 81+ frames
    /// (shorter clips decay at the end under VSA), dense otherwise.
    Auto,
    Dense,
    Vsa,
}

#[derive(clap::Args, Clone, Copy)]
struct AttnArgs {
    #[arg(long, value_enum, default_value_t = AttnKind::Auto)]
    attention: AttnKind,
    /// Fraction of key tiles VSA skips (FastVideo's default 0.8).
    #[arg(long, default_value_t = longlive_core::vsa::DEFAULT_SPARSITY)]
    vsa_sparsity: f64,
    /// DiT block weights on the device: `native` (bf16 / f16), `int8`
    /// (weight-only, per-128-column scales: half the memory), `int4…`,
    /// `mxfp8` (W8A8) or `nvfp4` (W4A4) / `nvfp4-a16`.
    #[arg(long, default_value = "native")]
    weights: longlive_core::quant::WeightQuant,
}

impl AttnArgs {
    fn get(&self) -> Option<longlive_model::Attention> {
        match self.attention {
            AttnKind::Auto => None,
            AttnKind::Dense => Some(longlive_model::Attention::Dense),
            AttnKind::Vsa => Some(longlive_model::Attention::Vsa {
                sparsity: self.vsa_sparsity,
            }),
        }
    }
}

#[derive(clap::Args, Clone)]
struct Shape {
    #[arg(long, default_value_t = 832)]
    width: usize,
    #[arg(long, default_value_t = 480)]
    height: usize,
    #[arg(long, default_value_t = 81)]
    frames: usize,
}

impl Shape {
    fn geometry(&self) -> Result<Geometry> {
        let g = Geometry {
            width: self.width,
            height: self.height,
            frames: self.frames,
        };
        g.validate(&WanConfig::wan21_1_3b())?;
        Ok(g)
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// The weights each variant needs: what is on disk (`status`), `fetch`
    /// from the Hub or R2 (a presigned plan), `verify`, `list`. Trees land at
    /// DIR/<tree>/ (`--dir`, else $WEIGHTS_DIR, else ./weights); `longlive
    /// weights --help` for the flags.
    #[command(disable_help_flag = true)]
    Weights {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Memory plan for a device, before allocating anything.
    Plan {
        #[command(flatten)]
        shape: Shape,
        /// Device memory budget.
        #[arg(long, default_value_t = 24.0)]
        vram_gib: f64,
        /// Largest buffer binding (WebGPU adapters cap this), MiB.
        #[arg(long)]
        max_binding_mib: Option<u64>,
        #[arg(long, value_enum, default_value_t = BackendKind::Cuda)]
        backend: BackendKind,
    },
    /// Every op and the tiny model against the CPU reference.
    Check {
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
    },
    /// Time the DMD steps (and decode) with synthetic weights at a real geometry.
    Bench {
        #[command(flatten)]
        shape: Shape,
        #[command(flatten)]
        attn: AttnArgs,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        /// DiT layers to build (30 for the real model; fewer for a quick look).
        #[arg(long, default_value_t = 30)]
        layers: usize,
        #[arg(long, default_value_t = false)]
        decode: bool,
    },
    /// LongLive Studio: a streaming engine and its page. One resident model;
    /// prompts switch live while the video plays.
    Serve {
        #[arg(long, default_value = "127.0.0.1:7860")]
        addr: String,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        #[arg(long, value_enum, default_value_t = long::Variant::Longlive)]
        variant: long::Variant,
        /// The DiT checkpoint (a directory of safetensors or one file).
        #[arg(long, required_unless_present = "synthetic")]
        transformer: Option<PathBuf>,
        /// LoRA files merged at load (LongLive's `lora.safetensors`).
        #[arg(long = "lora")]
        loras: Vec<String>,
        /// TAEHV (the default) or the Wan VAE decodes each block.
        #[command(flatten)]
        decoder: decoder::DecoderArgs,
        /// The UMT5 `text_encoder/` directory.
        #[arg(long, required_unless_present = "synthetic")]
        text_encoder: Option<PathBuf>,
        /// `tokenizer/tokenizer.json`.
        #[arg(long, required_unless_present = "synthetic")]
        tokenizer: Option<PathBuf>,
        /// The variant's rollout on a tiny random model: test the engine and
        /// page without weights (the video is noise).
        #[arg(long, default_value_t = false)]
        synthetic: bool,
        #[arg(long)]
        width: Option<usize>,
        #[arg(long)]
        height: Option<usize>,
        /// Longest video a job may run to, in seconds.
        #[arg(long, default_value_t = 60.0)]
        max_seconds: f64,
        /// Longest production (`"production": true` jobs, fed shot by shot
        /// until they end), in seconds of video.
        #[arg(long, default_value_t = 1800.0)]
        max_production_seconds: f64,
        /// DiT block weights: native | int8 | int4[-hqq][-gN][-ffn] | mxfp8
        /// (W8A8) | nvfp4 (W4A4) | nvfp4-a16 | nvfp4-te / nvfp4-4o6[-a16]
        /// (the NVFP4 release's recipes), quantized at load after the
        /// variant's LoRA merges. On the NVFP4 variants `native` is the
        /// release's own (stored model_4o6 codes, or nvfp4-te for model_te).
        #[arg(long, default_value = "native")]
        weights: longlive_core::quant::WeightQuant,
        /// 8-bit self-attention: `qk8` (INT8 Q·Kᵀ) or `pv8` (FP8 P·V as
        /// well, implies qk8), dense and K/V-cached self-attention only.
        #[arg(long, default_value = "off")]
        attn8: longlive_core::attn8::Attn8,
        /// TriAttention's KV compression (LongLive 1.0 variants): the
        /// converted calibration stats (`longlive long --kv-compress`), or
        /// `synthetic` with --synthetic; the released recipe otherwise.
        #[arg(long)]
        kv_compress: Option<PathBuf>,
        /// Tokens the compressed cache keeps (default: half the window).
        #[arg(long)]
        kv_budget: Option<usize>,
        #[arg(long)]
        ffn_chunk: Option<usize>,
        /// Precomputed prompts (`longlive encode --out-dir`): cached at load,
        /// offered as the page's examples.
        #[arg(long)]
        gallery: Option<PathBuf>,
        /// Let one web origin call this engine from the browser, e.g.
        /// https://longlive-rs.pages.dev for the hosted studio.
        #[arg(long)]
        allow_origin: Option<String>,
        /// Where UMT5 runs its projections: `auto` puts them on a CUDA GPU
        /// that has room beside the DiT, `gpu` insists, `cpu` keeps them on
        /// the host.
        #[arg(long, value_enum, default_value = "auto")]
        text_device: serve::TextDevice,
        /// Let a job write its frames as a Y4M file under this directory (`generate`'s
        /// `y4m`), lossless, beside the JPEGs: for a supervisor on the same host that wants
        /// `long`'s output from the resident engine.
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Write a quantized copy of the DiT: block linears as int8 / 4-bit codes,
    /// everything else f16 (the browser download format; see
    /// `longlive_core::export`). Load it with --transformer like the original.
    Quantize {
        /// The checkpoint's `transformer/` directory.
        #[arg(long)]
        transformer: PathBuf,
        /// Export a released LongLive variant (with its matching adapter).
        #[arg(long, value_enum)]
        variant: Option<long::Variant>,
        /// Adapter FILE[:STRENGTH], repeatable. Required for LongLive variants.
        #[arg(long = "lora")]
        loras: Vec<String>,
        /// native (all f16) | int8 | int4[-hqq][-gN][-ffn], e.g. int4-hqq-g64.
        #[arg(long)]
        weights: longlive_core::quant::WeightQuant,
        #[arg(long)]
        out: PathBuf,
    },
    /// Encode prompts once with the native UMT5 and store their embeddings as
    /// a gallery, so `serve --gallery` / `generate --embeds` run without the
    /// 11 GB text encoder.
    Encode {
        /// A FastWan download with text_encoder/ and tokenizer/.
        #[arg(long)]
        model_dir: PathBuf,
        /// A prompt (repeat for several).
        #[arg(long = "prompt")]
        prompts: Vec<String>,
        /// A text file with one prompt per line (blank lines and `#` lines skipped).
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// The gallery directory (created; existing prompts are kept).
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Generate a clip from precomputed UMT5 prompt embeddings.
    Generate {
        #[command(flatten)]
        shape: Shape,
        #[command(flatten)]
        attn: AttnArgs,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        /// The checkpoint's `transformer/` directory (Diffusers safetensors).
        #[arg(long)]
        transformer: PathBuf,
        /// `taew2_1.safetensors`.
        #[arg(long)]
        tae: PathBuf,
        /// safetensors holding `prompt_embeds` `[L, 4096]` (scripts/encode_prompt.py).
        #[arg(long, required_unless_present = "prompt")]
        embeds: Option<PathBuf>,
        /// Encode this prompt with the native UMT5 (needs --text-encoder and --tokenizer).
        #[arg(long, requires_all = ["text_encoder", "tokenizer"])]
        prompt: Option<String>,
        /// The checkpoint's `text_encoder/` directory.
        #[arg(long)]
        text_encoder: Option<PathBuf>,
        /// `tokenizer/tokenizer.json`.
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Generate this many times (same seed) and report each; the first run
        /// includes shader / kernel compilation.
        #[arg(long, default_value_t = 1)]
        runs: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value = "out.y4m")]
        out: PathBuf,
        #[arg(long)]
        ffn_chunk: Option<usize>,
        #[arg(long, default_value_t = 2)]
        tae_chunk: usize,
        /// Upscale after decoding with Real-ESRGAN's compact video model
        /// (`realesr-animevideov3.safetensors`; scripts/upscale/convert_esrgan.py).
        /// Long videos (--causal) upscale each block as it is decoded.
        #[arg(long)]
        upscale: Option<PathBuf>,
        /// Upscale factor: 4, or 2 (the ×4 network, then a 2×2 box filter on
        /// the GPU; about the same cost, a quarter of the pixels).
        #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(2..=4))]
        upscale_x: u8,
    },
    /// Causal rollout of any length, streamed to --out block by block:
    /// LongLive 1.0 / 2.0, Self-Forcing, History Forcing.
    Long(Box<long::LongArgs>),
    /// LongLive-Plug: few-step + CFG adapters merged into a dense Wan DiT
    /// (Wan2.1-14B or Wan2.2-TI2V-5B families), 4 UniPC steps.
    Plug(Box<plug::PlugArgs>),
    /// A picture as a Wan 2.2 VAE latent on the device: LongLive 2.0's I2V
    /// `--image-latent`, or (`--memory-block`) an Agentic LongLive memory
    /// block.
    EncodeImage(Box<encode_image::EncodeImageArgs>),
    /// RunPod serverless worker: take jobs (`{"args": [...], "uploads": {...}}`),
    /// run `longlive <args>` for each, PUT the named outputs, post the result.
    Worker {
        /// Run this one job (a JSON file: the job's input) without RunPod.
        #[arg(long)]
        test_input: Option<PathBuf>,
        /// Where each job gets its own working directory.
        #[arg(long, default_value = "/tmp/longlive-jobs")]
        work_dir: PathBuf,
    },
}

/// Run `f` with the selected backend.
macro_rules! with_backend {
    ($kind:expr, |$be:ident| $body:expr) => {{
        let kind = resolve($kind);
        match kind {
            BackendKind::Auto => unreachable!(),
            BackendKind::Cpu => {
                let $be = longlive_cpu::Cpu;
                $body
            }
            BackendKind::Wgpu => {
                let $be = longlive_wgpu::Wgpu::new().map_err(|e| anyhow::anyhow!("{e}"))?;
                if $be.is_software() && !allow_software() {
                    bail!(
                        "WebGPU found only a software rasterizer ({}): the GPU's Vulkan/DX12/Metal driver did not load. \
                         Fix the driver, or set LONGLIVE_ALLOW_SOFTWARE=1 to run on the CPU rasterizer anyway",
                        $be.adapter_info().name
                    );
                }
                $body
            }
            BackendKind::Tpu => {
                let $be = longlive_tpu::Tpu::new().map_err(|e| {
                    anyhow::anyhow!(
                        "TPU backend: {e} (pip install libtpu, or point LONGLIVE_PJRT_PLUGIN / \
                         TPU_LIBRARY_PATH at libtpu.so)"
                    )
                })?;
                $body
            }
            BackendKind::Cuda => {
                #[cfg(any(feature = "cuda", feature = "cuda-13"))]
                {
                    let $be = longlive_cuda::Cuda::new(0).map_err(|e| anyhow::anyhow!("{e}"))?;
                    $body
                }
                #[cfg(not(any(feature = "cuda", feature = "cuda-13")))]
                {
                    bail!("built without CUDA: cargo build --release --features cuda")
                }
            }
        }
    }};
}

/// Software WebGPU adapters are refused unless asked for; `check` always
/// allows them (it compares against the CPU reference, not a clock).
fn allow_software() -> bool {
    std::env::var("LONGLIVE_ALLOW_SOFTWARE").is_ok_and(|v| v == "1")
        || ALLOW_SW.load(std::sync::atomic::Ordering::Relaxed)
}
static ALLOW_SW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// UMT5-XXL's projections in bf16 (24 layers × 193 M) plus staging.
#[cfg(any(feature = "cuda", feature = "cuda-13"))]
const UMT5_GPU_BYTES: usize = 9_800_000_000;

/// How `serve` opens UMT5 on the GPU, if it does.
fn text_on_gpu(kind: BackendKind, dev: serve::TextDevice) -> Option<serve::TextOnGpu> {
    use serve::TextDevice;
    // `auto` never stops the engine: an error or a panic in the upload
    // (out of memory) leaves the prompts on the CPU.
    #[cfg(any(feature = "cuda", feature = "cuda-13"))]
    fn guarded(
        be_open: impl FnOnce() -> Result<longlive_text::PromptEncoder>,
        forced: bool,
    ) -> Result<Option<longlive_text::PromptEncoder>> {
        if forced {
            return be_open().map(Some);
        }
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(be_open)) {
            Ok(Ok(enc)) => Ok(Some(enc)),
            Ok(Err(e)) => {
                eprintln!("engine: the text encoder stays on the CPU: {e:#}");
                Ok(None)
            }
            Err(_) => {
                eprintln!("engine: the text encoder stays on the CPU (the GPU upload panicked)");
                Ok(None)
            }
        }
    }
    match (kind, dev) {
        (_, TextDevice::Cpu) | (BackendKind::Cpu, _) | (BackendKind::Auto, _) => {
            if dev == TextDevice::Gpu {
                eprintln!("engine: --text-device gpu on the CPU backend: the CPU encodes");
            }
            None
        }
        #[cfg(any(feature = "cuda", feature = "cuda-13"))]
        (BackendKind::Cuda, dev) => {
            let auto = dev == TextDevice::Auto;
            Some(Box::new(move |tok, te| {
                guarded(
                    || {
                        let be = longlive_cuda::Cuda::new(0).map_err(|e| anyhow::anyhow!("{e}"))?;
                        if auto && let Some((free, _)) = be.mem_info() {
                            let reserve = std::env::var("LONGLIVE_TEXT_RESERVE_GB")
                                .ok()
                                .and_then(|v| v.parse::<f64>().ok())
                                .unwrap_or(16.0);
                            let need = UMT5_GPU_BYTES + (reserve * 1e9) as usize;
                            if free < need {
                                bail!(
                                    "{:.1} GB free on the GPU after the DiT, {:.1} GB wanted \
                                     (encoder + LONGLIVE_TEXT_RESERVE_GB {reserve})",
                                    free as f64 / 1e9,
                                    need as f64 / 1e9
                                );
                            }
                        }
                        Ok(longlive_text::PromptEncoder::open_on(
                            tok,
                            te,
                            longlive_text::Umt5Config::xxl(),
                            be,
                        )?)
                    },
                    !auto,
                )
            }))
        }
        #[cfg(not(any(feature = "cuda", feature = "cuda-13")))]
        (BackendKind::Cuda, _) => None,
        // GPU prompt encoding is CUDA's: WebGPU keeps UMT5 on the CPU.
        (BackendKind::Wgpu | BackendKind::Tpu, dev) => {
            if dev == TextDevice::Gpu {
                eprintln!("engine: --text-device gpu runs on CUDA only: the CPU encodes");
            }
            None
        }
    }
}

fn resolve(kind: BackendKind) -> BackendKind {
    if kind != BackendKind::Auto {
        return kind;
    }
    #[cfg(any(feature = "cuda", feature = "cuda-13"))]
    if longlive_cuda::Cuda::new(0).is_ok() {
        return BackendKind::Cuda;
    }
    if longlive_tpu::available() {
        return BackendKind::Tpu;
    }
    BackendKind::Wgpu
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Cmd::Weights { args } = &cli.cmd {
        let table = weights::trees::Table::parse(include_str!("weights.tsv"))?;
        std::process::exit(weights::trees::run("longlive", args, &table)?);
    }
    if matches!(cli.cmd, Cmd::Check { .. } | Cmd::Plan { .. }) {
        ALLOW_SW.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    match cli.cmd {
        Cmd::Weights { .. } => unreachable!("handled above"),
        Cmd::Plan {
            shape,
            vram_gib,
            max_binding_mib,
            backend,
        } => {
            let act = if matches!(backend, BackendKind::Cuda | BackendKind::Tpu) {
                2
            } else {
                4
            };
            let mut dev = Device::gib(vram_gib, 2, act);
            if let Some(m) = max_binding_mib {
                dev.max_binding_bytes = m << 20;
            }
            let p = plan(
                &WanConfig::wan21_1_3b(),
                &TaeConfig::taew2_1(),
                &shape.geometry()?,
                &dev,
            );
            print!("{p}");
        }
        Cmd::Check { backend } => with_backend!(backend, |be| check(&be, resolve(backend))?),
        Cmd::Bench {
            attn,
            shape,
            backend,
            layers,
            decode,
        } => {
            with_backend!(backend, |be| bench(
                &be,
                &shape.geometry()?,
                layers,
                decode,
                attn.get(),
                attn.weights
            )?)
        }
        Cmd::Serve {
            addr,
            backend,
            variant,
            transformer,
            loras,
            decoder,
            text_encoder,
            tokenizer,
            synthetic,
            width,
            height,
            max_seconds,
            max_production_seconds,
            weights,
            attn8,
            kv_compress,
            kv_budget,
            ffn_chunk,
            gallery,
            allow_origin,
            text_device,
            out_dir,
        } => {
            let backend = resolve(backend);
            let text_gpu = text_on_gpu(backend, text_device);
            let w = if synthetic {
                serve::Weights::Synthetic
            } else {
                serve::Weights::Real {
                    transformer: transformer.expect("clap requires --transformer"),
                    loras,
                    text_encoder: text_encoder.expect("clap requires --text-encoder"),
                    tokenizer: tokenizer.expect("clap requires --tokenizer"),
                }
            };
            let settings = serve::Settings {
                addr,
                variant,
                weights: w,
                decoder,
                quant: weights,
                attn8,
                kv_compress,
                kv_budget,
                width,
                height,
                max_seconds,
                max_production_seconds,
                ffn_chunk: ffn_chunk.unwrap_or(usize::MAX),
                gallery,
                allow_origin,
                out_dir,
            };
            serve::serve(settings, move |s, shared, rx| {
                with_backend!(backend, |be| serve::engine(be, s, shared, rx, text_gpu))
            })?;
        }
        Cmd::Encode {
            model_dir,
            mut prompts,
            prompt_file,
            out_dir,
        } => {
            if let Some(f) = prompt_file {
                let text =
                    std::fs::read_to_string(&f).with_context(|| format!("read {}", f.display()))?;
                prompts.extend(
                    text.lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty() && !l.starts_with('#'))
                        .map(str::to_string),
                );
            }
            if prompts.is_empty() {
                bail!("give --prompt (repeatable) or --prompt-file");
            }
            let t0 = std::time::Instant::now();
            let enc = longlive_text::PromptEncoder::open(
                &model_dir.join("tokenizer").join("tokenizer.json"),
                &model_dir.join("text_encoder"),
                longlive_text::Umt5Config::xxl(),
            )?;
            println!("umt5 opened in {:.1}s", t0.elapsed().as_secs_f64());
            let dim = WanConfig::wan21_1_3b().text_dim;
            for p in &prompts {
                let t = std::time::Instant::now();
                let tokens = enc.tokenize(p)?.len();
                let e = enc.encode(p)?;
                let entry = gallery::Gallery::add(&out_dir, p, tokens, &e, dim)?;
                println!(
                    "{} ({tokens} tokens, {:.1}s): {p}",
                    entry.file,
                    t.elapsed().as_secs_f64()
                );
            }
            println!("gallery: {}", out_dir.join("gallery.json").display());
        }
        Cmd::Quantize {
            transformer,
            weights,
            out,
            variant,
            loras,
        } => {
            // Preserve the original non-causal export when no variant is requested.
            if variant.is_some() || !loras.is_empty() {
                let variant = variant.context("--lora requires --variant")?;
                if !matches!(variant, long::Variant::Longlive | long::Variant::LongliveInfinity | long::Variant::Longlive2) || loras.is_empty() {
                    bail!("browser export requires longlive, longlive-infinity or longlive2 and its released --lora");
                }
                let cfg = if variant.is_longlive2() {
                    WanConfig::wan22_ti2v_5b()
                } else {
                    WanConfig::wan21_1_3b()
                };
                let source = long::open_dit_source(&cfg, &transformer, &loras, variant.lora_alpha_rank())?;
                let tensors = longlive_core::export::quantize_source(&*source, &cfg, weights)?;
                let mut metadata = longlive_core::export::metadata(weights);
                metadata.insert("longlive.variant".into(), variant.label().into());
                longlive_core::export::write(&out, &tensors, metadata)?;
                println!("wrote merged checkpoint: {}", out.display());
                return Ok(());
            }
            let cfg = WanConfig::wan21_1_3b();
            let t0 = std::time::Instant::now();
            let src = SafetensorsDir::open(&transformer)?;
            let miss = missing(&src, &wan_manifest(&cfg));
            if !miss.is_empty() {
                bail!(
                    "{} tensors missing, e.g. {:?}",
                    miss.len(),
                    &miss[..miss.len().min(3)]
                );
            }
            let tensors = longlive_core::export::quantize_dit(&src, &cfg, weights)?;
            let bytes: usize = tensors.iter().map(|t| t.3.len()).sum();
            longlive_core::export::write(&out, &tensors, longlive_core::export::metadata(weights))?;
            let src_bytes: u64 = if transformer.is_file() {
                std::fs::metadata(&transformer)?.len()
            } else {
                std::fs::read_dir(&transformer)?
                    .filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                    .filter_map(|e| e.metadata().ok())
                    .map(|m| m.len())
                    .sum()
            };
            println!(
                "{weights}: {} tensors, {:.3} GB (source {:.3} GB) -> {} in {:.1}s",
                tensors.len(),
                bytes as f64 / 1e9,
                src_bytes as f64 / 1e9,
                out.display(),
                t0.elapsed().as_secs_f64()
            );
        }
        Cmd::Generate {
            attn,
            shape,
            backend,
            transformer,
            tae,
            embeds,
            prompt,
            text_encoder,
            tokenizer,
            runs,
            seed,
            out,
            ffn_chunk,
            tae_chunk,
            upscale,
            upscale_x,
        } => {
            let g = shape.geometry()?;
            let cfg = WanConfig::wan21_1_3b();
            let e = match (prompt, embeds) {
                (Some(p), _) => {
                    let t0 = std::time::Instant::now();
                    let enc = longlive_text::PromptEncoder::open(
                        tokenizer.as_deref().expect("clap requires --tokenizer"),
                        text_encoder
                            .as_deref()
                            .expect("clap requires --text-encoder"),
                        longlive_text::Umt5Config::xxl(),
                    )?;
                    let n = enc.tokenize(&p)?.len();
                    let e = enc.encode(&p)?;
                    println!(
                        "umt5 (cpu) {n} tokens in {:.2}s",
                        t0.elapsed().as_secs_f64()
                    );
                    e
                }
                (None, Some(path)) => gallery::load_embeds(&path, &cfg)?,
                (None, None) => bail!("give --prompt or --embeds"),
            };
            with_backend!(backend, |be| generate(
                &be,
                &g,
                &transformer,
                &tae,
                &e,
                seed,
                &out,
                ffn_chunk,
                tae_chunk,
                runs,
                attn.get(),
                attn.weights,
                upscale.as_deref().map(|p| (p, upscale_x as usize))
            )?)
        }
        Cmd::Plug(args) => with_backend!(args.backend, |be| plug::run(&be, &args))?,
        Cmd::Long(args) => with_backend!(args.backend, |be| long::run(&be, &args))?,
        Cmd::EncodeImage(args) => with_backend!(args.backend, |be| encode_image::run(&be, &args))?,
        Cmd::Worker {
            test_input,
            work_dir,
        } => worker::run(test_input, work_dir)?,
    }
    Ok(())
}

fn check<B: Backend>(be: &B, kind: BackendKind) -> Result<()> {
    println!("{}", be.name());
    // bf16 activations on CUDA: ~3 significant digits per op.
    // f16 math on WebGPU: ~3 significant digits in the 16-term partial sums.
    let wgpu_f16 = kind == BackendKind::Wgpu && be.name().ends_with("+f16");
    // bf16 activations on the TPU too, unless LONGLIVE_TPU_F32=1.
    let tpu_bf16 = kind == BackendKind::Tpu && !be.name().contains("f32 activations");
    let tol = if kind == BackendKind::Cuda || tpu_bf16 {
        3e-2
    } else if wgpu_f16 {
        1e-2
    } else {
        2e-3
    };
    let res = longlive_model::check::run_all(be, tol);
    let mut bad = 0;
    for r in &res {
        println!(
            "{:<48} rel {:.2e}  {}",
            r.name,
            r.rel_err,
            if r.ok { "ok" } else { "FAIL" }
        );
        bad += (!r.ok) as usize;
    }
    if bad > 0 {
        bail!("{bad} of {} checks failed (tolerance {tol:e})", res.len());
    }
    println!("all {} checks pass (tolerance {tol:e})", res.len());
    Ok(())
}

fn bench<B: Backend>(
    be: &B,
    g: &Geometry,
    layers: usize,
    decode: bool,
    attention: Option<longlive_model::Attention>,
    quant: longlive_core::quant::WeightQuant,
) -> Result<()> {
    let cfg = WanConfig {
        layers,
        ..WanConfig::wan21_1_3b()
    };
    println!(
        "{}  |  {}x{}x{}  {} tokens  {} layers",
        be.name(),
        g.width,
        g.height,
        g.frames,
        g.tokens(&cfg),
        layers
    );
    let src = Synthetic { seed: 1 };
    let t0 = std::time::Instant::now();
    let pipe = Pipeline {
        dit: WanDit::load_with(be, cfg.clone(), &src, quant)?,
        tae: Some(TaeHv::load(be, TaeConfig::taew2_1(), &src)?),
        schedule: DmdSchedule::fastwan_1_3b(),
    };
    println!("load (synthetic) {:.2}s", t0.elapsed().as_secs_f64());
    let embeds = vec![0.0; cfg.text_len * cfg.text_dim];
    let opt = Options {
        geometry: *g,
        seed: 7,
        ffn_chunk: usize::MAX,
        tae_chunk: 2,
        attention,
    };
    let mut t = longlive_model::Timings::default();
    be.profile_reset();
    let latent = pipe.denoise(be, &embeds, &opt, &mut t)?;
    if let Some(r) = be.profile_report() {
        print!("denoise {r}");
    }
    println!("prompt prep {:.3}s", t.prompt_s);
    for (i, s) in t.steps_s.iter().enumerate() {
        println!(
            "step {i} {:.3}s  ({:.1} ms/layer)",
            s,
            s * 1e3 / layers as f64
        );
    }
    println!(
        "denoise {:.3}s; scaled to 30 layers ≈ {:.2}s",
        t.denoise_s(),
        t.denoise_s() * 30.0 / layers as f64
    );
    if decode {
        be.profile_reset();
        let v = pipe.decode(be, &latent, g, opt.tae_chunk, &mut t);
        if let Some(r) = be.profile_report() {
            print!("decode {r}");
        }
        println!(
            "decode (TAEHV) {:.3}s -> {} frames {}x{}",
            t.decode_s, v.frames, v.width, v.height
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn generate<B: Backend>(
    be: &B,
    g: &Geometry,
    transformer: &Path,
    tae: &Path,
    e: &[f32],
    seed: u64,
    out: &Path,
    ffn_chunk: Option<usize>,
    tae_chunk: usize,
    runs: usize,
    attention: Option<longlive_model::Attention>,
    quant: longlive_core::quant::WeightQuant,
    upscale: Option<(&Path, usize)>,
) -> Result<()> {
    let cfg = WanConfig::wan21_1_3b();
    let tcfg = TaeConfig::from_file_name(&tae.to_string_lossy()).unwrap_or_else(TaeConfig::taew2_1);
    if tcfg.latent_channels != cfg.out_channels {
        bail!(
            "{} decodes {}-channel latents; FastWan 2.1 makes {} (use taew2_1)",
            tae.display(),
            tcfg.latent_channels,
            cfg.out_channels
        );
    }
    println!("{}", be.name());
    let t0 = std::time::Instant::now();
    let wsrc = SafetensorsDir::open(transformer)?;
    let miss = missing(&wsrc, &wan_manifest(&cfg));
    if !miss.is_empty() {
        bail!(
            "{} tensors missing from {}, e.g. {:?}",
            miss.len(),
            transformer.display(),
            &miss[..miss.len().min(3)]
        );
    }
    let tsrc = SafetensorsDir::open(tae)?;
    let miss = missing(&tsrc, &tae_manifest(&tcfg));
    if !miss.is_empty() {
        bail!(
            "{} tensors missing from {}, e.g. {:?}",
            miss.len(),
            tae.display(),
            &miss[..miss.len().min(3)]
        );
    }
    let pipe = Pipeline {
        dit: WanDit::load_with(be, cfg.clone(), &wsrc, quant)?,
        tae: Some(TaeHv::load(be, tcfg, &tsrc)?),
        schedule: DmdSchedule::fastwan_1_3b(),
    };
    be.sync();
    println!("load {:.1}s", t0.elapsed().as_secs_f64());
    let opt = Options {
        geometry: *g,
        seed,
        ffn_chunk: ffn_chunk.unwrap_or(usize::MAX),
        tae_chunk,
        attention,
    };
    let mut last = None;
    be.profile_reset();
    for run in 0..runs.max(1) {
        let t0 = std::time::Instant::now();
        let (video, t) = pipe.generate(be, e, &opt)?;
        println!(
            "run {run}: total {:.2}s  prompt {:.2}s  denoise {:.2}s ({:?})  decode {:.2}s",
            t0.elapsed().as_secs_f64(),
            t.prompt_s,
            t.denoise_s(),
            t.steps_s
                .iter()
                .map(|s| format!("{s:.2}"))
                .collect::<Vec<_>>(),
            t.decode_s
        );
        last = Some(video);
    }
    if let Some(r) = be.profile_report() {
        print!("all runs: {r}");
    }
    let mut video = last.expect("at least one run");
    if let Some((path, x)) = upscale {
        let up = upscale::load(be, path, x)?;
        let (h, w) = (video.height, video.width);
        be.profile_reset();
        let t0 = std::time::Instant::now();
        let words: Vec<u32> = video
            .rgb
            .chunks_exact(3)
            .map(|p| p[0] as u32 | (p[1] as u32) << 8 | (p[2] as u32) << 16)
            .collect();
        let rgb = upscale::frames(be, &up, &be.upload_words(&words), video.frames, h, w);
        let s = up.output_scale();
        println!(
            "upscale x{s} {:.2}s ({}x{} -> {}x{})",
            t0.elapsed().as_secs_f64(),
            w,
            h,
            w * s,
            h * s
        );
        if let Some(r) = be.profile_report() {
            print!("upscale: {r}");
        }
        video = Video {
            frames: video.frames,
            width: w * s,
            height: h * s,
            rgb,
        };
    }
    write_y4m(out, &video, 16)?;
    println!(
        "wrote {} ({} frames {}x{})",
        out.display(),
        video.frames,
        video.width,
        video.height
    );
    Ok(())
}

/// A YUV4MPEG2 file written frame by frame (see [`write_y4m`]).
pub(crate) struct Y4m {
    f: std::io::BufWriter<std::fs::File>,
    px: usize,
}

impl Y4m {
    pub(crate) fn create(path: &Path, w: usize, h: usize, fps: u32) -> Result<Self> {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(
            f,
            "YUV4MPEG2 W{w} H{h} F{fps}:1 Ip A1:1 C444 XCOLORRANGE=FULL"
        )?;
        Ok(Self { f, px: w * h })
    }

    /// Append frames given as packed RGB.
    pub(crate) fn frames(&mut self, rgb: &[u8]) -> Result<()> {
        use std::io::Write;
        let px = self.px;
        let mut planes = vec![0u8; 3 * px];
        for fr in rgb.chunks_exact(3 * px) {
            for i in 0..px {
                let (r, g, b) = (fr[3 * i] as f32, fr[3 * i + 1] as f32, fr[3 * i + 2] as f32);
                planes[i] = (0.299 * r + 0.587 * g + 0.114 * b)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                planes[px + i] = (128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                planes[2 * px + i] = (128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
            self.f.write_all(b"FRAME\n")?;
            self.f.write_all(&planes)?;
        }
        self.f.flush()?;
        Ok(())
    }
}

/// YUV4MPEG2, 4:4:4, BT.601 full range: plays in mpv/ffplay, converts with
/// `ffmpeg -i out.y4m out.mp4`, and needs no dependency to write.
fn write_y4m(path: &Path, v: &Video, fps: u32) -> Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        f,
        "YUV4MPEG2 W{} H{} F{fps}:1 Ip A1:1 C444 XCOLORRANGE=FULL",
        v.width, v.height
    )?;
    let px = v.width * v.height;
    let mut planes = vec![0u8; 3 * px];
    for fr in 0..v.frames {
        let rgb = &v.rgb[fr * px * 3..(fr + 1) * px * 3];
        for i in 0..px {
            let (r, g, b) = (
                rgb[3 * i] as f32,
                rgb[3 * i + 1] as f32,
                rgb[3 * i + 2] as f32,
            );
            planes[i] = (0.299 * r + 0.587 * g + 0.114 * b)
                .round()
                .clamp(0.0, 255.0) as u8;
            planes[px + i] = (128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b)
                .round()
                .clamp(0.0, 255.0) as u8;
            planes[2 * px + i] = (128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
        f.write_all(b"FRAME\n")?;
        f.write_all(&planes)?;
    }
    Ok(())
}

#[cfg(test)]
mod weights_table {
    use clap::ValueEnum;

    /// Every `long --variant` has a weights entry (plus the Plug recipes).
    #[test]
    fn covers_every_variant() {
        let t = weights::trees::Table::parse(include_str!("weights.tsv")).unwrap();
        for v in crate::long::Variant::value_variants() {
            let name = v.to_possible_value().unwrap().get_name().to_string();
            assert!(
                t.variants.iter().any(|(n, _)| *n == name),
                "{name} has no weights entry"
            );
        }
    }
}

