//! `longlive serve`: the LongLive Studio engine and its page.
//!
//! A job is a causal rollout that streams: blocks are denoised, decoded and
//! turned into JPEG frames one at a time, and the page plays them as they
//! land. Its shots are fixed up front (a story), and while it plays the page
//! can switch the prompt (LongLive 1.0 recaches the window; LongLive 2.0 can
//! also cut), keep the last shot going, or stop it.
//!
//! Three threads: the engine owns the GPU backend, the resident DiT (its
//! LoRA merged) and TAEHV; the text thread owns UMT5 on the CPU, so a live
//! prompt is encoded while the rollout keeps streaming and applies at the
//! first block after it is ready; the JPEG thread compresses each decoded
//! block. The HTTP thread only reads the shared job table, so polling never
//! waits on the GPU.
//!
//! ```text
//! GET  /                          the studio page (web/demo.html)
//! GET  /api/info                  variant, canvas, fps, limits, ready / error
//! POST /api/generate              {shots: [{prompt, seconds?, cut?, recall?, memory?}] | prompt, seconds?, seed?} → {id}
//! GET  /api/jobs/<id>             blocks, timings, events, frames ready
//! GET  /api/jobs/<id>/frames?from=N
//!                                 u32 LE count, then per frame u32 LE length + JPEG
//! POST /api/jobs/<id>/prompt      {prompt, cut?}: switch at the next block
//! POST /api/jobs/<id>/extend      {seconds}: keep the last shot going
//! POST /api/jobs/<id>/stop
//! POST /api/jobs/<id>/shots       a production's shots (`add_shots`); /end
//! ```
//!
//! Memory pictures (Agentic LongLive, LongLive 2.0 with `--vae`): a shot's
//! `memory` is `{g?: {key, image?, text}, m?: [{key, image?, text,
//! watermark?}], route?: keep | drop | recall, recall?: key}`. `image` is a
//! base64 PNG / JPEG (decoded on the HTTP thread; a key already given in
//! the job may come without one), `text` the caption (`G`) or the revealed
//! prompt the picture was drawn from (`M`). The engine VAE-encodes each new
//! picture once into a clean 8-latent block (`WanVaeEncoder::memory_block`)
//! and starts the shot through the release's K/V chain
//! ([`MemoryChain::start_shot`]): `G` at frame 0, the Ms after it, the
//! shot's first block at the gap φ, pinned. A picture shot after the first
//! must cut, and carries no anchor `recall`.
//!
//! It binds 127.0.0.1 by default and sends no CORS headers, so other web
//! pages cannot queue jobs on your GPU. `--allow-origin <url>` opens the API
//! to exactly one origin (the hosted studio) and to nothing else.

use crate::decoder::{Decoder, DecoderKind, Packed};
use crate::long::Variant;
use anyhow::{Context, Result, anyhow};
use base64::Engine as _;
use longlive_core::{
    Backend, config::WanConfig, geometry::Geometry, quant::WeightQuant, rng::Rng,
    weights::Synthetic,
};
use longlive_model::{
    causal::{BlockInput, CausalConfig, CausalRollout},
    dit::{Prompt, WanDit},
    memory::{Anchor, AnchorBank},
    memory_chain::{MemoryChain, MemoryPicture, ROPE_FRAMES, ShotRoute},
    resize::Rgb8,
    script::{BlockPlan, Script, Shot},
    wan_vae::{WanVaeConfig, WanVaeEncoder},
};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

const PAGE: &str = include_str!("../../../web/demo.html");
const KEEP_JOBS: usize = 6;
const MAX_QUEUE: usize = 2;
/// JPEG frames kept in memory at most; the oldest finished jobs go first.
const KEEP_BYTES: usize = 3 << 30;
/// A streaming job whose page has not polled for this long is stopped.
const IDLE: Duration = Duration::from_secs(60);
const MAX_SHOTS: usize = 16;
/// Shots a production may hold in all.
const MAX_PRODUCTION_SHOTS: usize = 4000;
/// Shots one `/shots` request may add.
const MAX_SHOTS_PER_POST: usize = 64;
const MAX_PENDING: usize = 4;
const MAX_PROMPT: usize = 2000;
/// Frames per `/frames` response.
const FRAMES_PER_FETCH: usize = 48;
/// A request body without pictures.
const MAX_BODY: usize = 256 * 1024;
/// A `generate` / `shots` body on an engine that takes memory pictures.
const MAX_BODY_PICTURES: usize = 48 << 20;
/// Memory pictures one shot may carry (`G` + the chain's four Ms).
const MAX_PICTURES_PER_SHOT: usize = 5;
/// One picture's encoded bytes (base64-decoded PNG / JPEG).
const MAX_PICTURE_BYTES: usize = 8 << 20;
/// One picture's longest side.
const MAX_PICTURE_SIDE: u32 = 4096;
const MAX_PICTURE_KEY: usize = 120;
const JPEG_QUALITY: u8 = 88;

pub enum Weights {
    /// The variant's rollout on the tiny model with random weights and
    /// hashed prompt embeddings: the engine and page without a download.
    Synthetic,
    Real {
        transformer: PathBuf,
        loras: Vec<String>,
        text_encoder: PathBuf,
        tokenizer: PathBuf,
    },
}

pub struct Settings {
    pub addr: String,
    pub variant: Variant,
    pub weights: Weights,
    /// TAEHV or the Wan VAE, on the engine thread after each block (the
    /// synthetic engine builds a tiny one of the kind asked for).
    pub decoder: crate::decoder::DecoderArgs,
    pub quant: WeightQuant,
    /// 8-bit self-attention (`--attn8`).
    pub attn8: longlive_core::attn8::Attn8,
    /// TriAttention's KV compression (`--kv-compress STATS`, `--kv-budget`;
    /// LongLive 1.0 variants), the released recipe otherwise.
    pub kv_compress: Option<PathBuf>,
    pub kv_budget: Option<usize>,
    pub width: Option<usize>,
    pub height: Option<usize>,
    /// Longest job, in seconds of video.
    pub max_seconds: f64,
    /// Longest production (a job fed shot by shot), in seconds of video.
    pub max_production_seconds: f64,
    pub ffn_chunk: usize,
    /// Precomputed prompts (`longlive encode`) put in the prompt cache at load.
    pub gallery: Option<PathBuf>,
    /// One web origin (e.g. `https://longlive-rs.pages.dev`) allowed to call
    /// the API from the browser: CORS plus Chrome's private-network
    /// preflight, for that origin only. `None` = same-origin only.
    pub allow_origin: Option<String>,
    /// `--out-dir`: where a job's `y4m` may be written.
    pub out_dir: Option<PathBuf>,
}

/// Where `serve` runs UMT5's projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum TextDevice {
    /// The GPU when the backend is CUDA and the device has room for the
    /// encoder (~9.3 GB) beside the loaded DiT plus
    /// `LONGLIVE_TEXT_RESERVE_GB` (16) for its activations; else the CPU.
    Auto,
    Cpu,
    /// The CUDA GPU; an error if it fails (WebGPU and the CPU backend
    /// encode on the CPU).
    Gpu,
}

/// Opens the text encoder on the GPU, or answers `None` (stay on the CPU):
/// `(tokenizer, text_encoder)`. Built by `main` for the chosen backend.
pub type TextOnGpu = Box<
    dyn FnOnce(&std::path::Path, &std::path::Path) -> Result<Option<longlive_text::PromptEncoder>>
        + Send,
>;

/// What the variant and weights fix before anything loads.
#[derive(Clone)]
struct Model {
    /// `--out-dir`, made and canonical.
    out_dir: Option<PathBuf>,
    variant: Variant,
    cfg: WanConfig,
    ccfg: CausalConfig,
    geometry: Geometry,
    max_blocks: usize,
    max_production_blocks: usize,
    /// LongLive 2.0: a new shot can start with a scene cut.
    cuts: bool,
    /// Anchor memory is offered (cuts without recache).
    memory: bool,
    /// Memory pictures are taken: anchor memory, a bf16 cache (the 4-bit
    /// one refuses memory blocks) and a VAE encoder (`--vae`, or the tiny
    /// one of the synthetic engine).
    pictures: bool,
}

impl Model {
    fn new(s: &Settings) -> Result<Self> {
        let synthetic = matches!(s.weights, Weights::Synthetic);
        let v = s.variant;
        let mut ccfg = v.rollout();
        let cfg = match (synthetic, v.is_longlive2()) {
            // The 4-bit K/V cache packs 64-channel rows.
            (true, true) if ccfg.kv_quant => WanConfig {
                head_dim: 64,
                ..WanConfig::tiny_wan22()
            },
            (true, true) => WanConfig::tiny_wan22(),
            (true, false) => WanConfig::tiny(),
            (false, _) => v.model(),
        };
        let (dw, dh, _) = if synthetic {
            (96, 64, 0)
        } else {
            v.default_shape()
        };
        let geometry = Geometry {
            width: s.width.unwrap_or(dw),
            height: s.height.unwrap_or(dh),
            frames: 4 * ccfg.block_frames + 1,
        };
        geometry.validate(&cfg)?;
        let kv_compress_stats = s
            .kv_compress
            .clone()
            .or_else(|| v.default_kv_compress(synthetic));
        if let Some(stats) = &kv_compress_stats {
            if v.is_longlive2() || v == Variant::HistoryForcing {
                return Err(anyhow!(
                    "--kv-compress is LongLive 1.0's window (longlive, self-forcing)"
                ));
            }
            let (_, lh, lw) = geometry.latent_for(&cfg);
            let tpf = (lh / cfg.patch) * (lw / cfg.patch);
            ccfg.tri = Some(crate::long::kv_compress(
                stats,
                synthetic,
                &cfg,
                &ccfg,
                tpf,
                s.kv_budget,
                None,
                None,
                crate::long::KvPruning::LayerPerHead,
                crate::long::KvScoreAgg::Mean,
                crate::long::KvLayerAgg::Mean,
                128,
            )?);
        }
        if !(s.max_seconds > 0.0 && s.max_seconds <= 600.0) {
            return Err(anyhow!("--max-seconds must be in (0, 600]"));
        }
        let max_blocks = crate::story::blocks_for(s.max_seconds, cfg.fps, ccfg.block_frames);
        if !(s.max_production_seconds > 0.0 && s.max_production_seconds <= 4.0 * 3600.0) {
            return Err(anyhow!("--max-production-seconds must be in (0, 14400]"));
        }
        let max_production_blocks =
            crate::story::blocks_for(s.max_production_seconds, cfg.fps, ccfg.block_frames);
        let cuts = v.cut_prefix().is_some();
        let memory = cuts && !ccfg.switch_recache;
        let pictures = memory && !ccfg.kv_quant && (synthetic || s.decoder.vae.is_some());
        let out_dir = match &s.out_dir {
            Some(d) => {
                std::fs::create_dir_all(d).with_context(|| format!("--out-dir {}", d.display()))?;
                Some(d.canonicalize()?)
            }
            None => None,
        };
        Ok(Self {
            out_dir,
            variant: v,
            memory,
            pictures,
            cuts,
            cfg,
            ccfg,
            geometry,
            max_blocks,
            max_production_blocks,
        })
    }

    fn fps(&self) -> usize {
        self.cfg.fps
    }

    fn blocks_for(&self, seconds: f64) -> usize {
        crate::story::blocks_for(seconds, self.cfg.fps, self.ccfg.block_frames)
    }

    fn seconds_of(&self, blocks: usize) -> f64 {
        (blocks * 4 * self.ccfg.block_frames) as f64 / self.cfg.fps as f64
    }

    /// Cache tokens per latent frame.
    fn tokens_per_frame(&self) -> usize {
        let (_, lh, lw) = self.geometry.latent_for(&self.cfg);
        (lh / self.cfg.patch) * (lw / self.cfg.patch)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Stage {
    Queued,
    Encoding,
    Streaming,
    Done,
    Stopped,
    Failed,
}

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Stage::Queued => "queued",
            Stage::Encoding => "encoding",
            Stage::Streaming => "streaming",
            Stage::Done => "done",
            Stage::Stopped => "stopped",
            Stage::Failed => "failed",
        }
    }

    fn finished(self) -> bool {
        matches!(self, Stage::Done | Stage::Stopped | Stage::Failed)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct ShotReq {
    prompt: String,
    blocks: usize,
    cut: bool,
    /// An earlier shot (0-based) whose first block is refilled into the
    /// cache before this shot's cut (anchor memory, LongLive 2.0).
    recall: Option<usize>,
    /// Agentic LongLive's memory pictures for this shot's start.
    memory: Option<ShotMemory>,
}

/// A memory picture as the request gives it; the engine encodes it once per
/// key.
#[derive(Clone, Debug, PartialEq)]
struct PictureReq {
    key: String,
    /// The caption (`G`) or the revealed prompt it was drawn from (`M`).
    text: String,
    /// The revealed prompt index an `M` was drawn from (the chain's order).
    watermark: i64,
    image: Arc<Rgb8>,
}

/// `LongLiveBackend._route`'s decision for a shot.
#[derive(Clone, Debug, PartialEq)]
enum PictureRoute {
    /// `[G, M…]`: the chain continues.
    Keep,
    /// `[G]`: a place not seen before.
    Drop,
    /// `[G, M_loc]`: back to the place of the named `M`.
    Recall(String),
}

#[derive(Clone, Debug, PartialEq)]
struct ShotMemory {
    g: Option<PictureReq>,
    ms: Vec<PictureReq>,
    route: PictureRoute,
}

impl ShotMemory {
    fn pictures(&self) -> impl Iterator<Item = &PictureReq> {
        self.g.iter().chain(self.ms.iter())
    }

    fn summary(&self) -> Value {
        json!({
            "g": self.g.as_ref().map(|g| &g.key),
            "m": self.ms.iter().map(|m| &m.key).collect::<Vec<_>>(),
            "route": match &self.route {
                PictureRoute::Keep => "keep",
                PictureRoute::Drop => "drop",
                PictureRoute::Recall(_) => "recall",
            },
            "recall": match &self.route { PictureRoute::Recall(k) => Some(k), _ => None },
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Switch {
    prompt: String,
    cut: bool,
}

struct Job {
    id: u64,
    seed: u64,
    shots: Vec<ShotReq>,
    stage: Stage,
    /// Planned blocks (grows with `extend`).
    blocks: usize,
    blocks_done: usize,
    denoise: Vec<f64>,
    decode: Vec<f64>,
    encode_s: f64,
    started: Option<Instant>,
    first_frame_s: Option<f64>,
    total_s: f64,
    width: usize,
    height: usize,
    frames: Vec<Vec<u8>>,
    bytes: usize,
    events: Vec<Value>,
    pending: VecDeque<Switch>,
    extend_blocks: usize,
    stop: Option<String>,
    last_seen: Instant,
    error: Option<String>,
    prompt_now: String,
    /// A production: fed shot by shot (`/shots`), waiting at the end of its
    /// queue until `/end`.
    production: bool,
    /// The production said THE END: finish when the queue runs out.
    ended: bool,
    /// Bumped on every change to `shots`; the engine re-plans on a change.
    shots_rev: u64,
    /// Shots whose first block the engine has taken; these never change.
    shots_started: usize,
    /// The engine reached the end of the queue and is waiting for shots.
    waiting: bool,
    /// `generate`'s `y4m`: the frames are also written here, lossless; the writer is
    /// taken out while a block is being written. A write error fails the job.
    y4m: Option<PathBuf>,
    y4m_out: Option<crate::Y4m>,
    y4m_error: Option<String>,
}

impl Job {
    fn status(&self, queue_position: Option<usize>) -> Value {
        json!({
            "id": self.id, "stage": self.stage.name(), "seed": self.seed,
            "shots": self.shots.iter().enumerate().map(|(i, s)| json!({"prompt": s.prompt, "blocks": s.blocks, "cut": s.cut, "recall": s.recall, "memory": s.memory.as_ref().map(ShotMemory::summary), "started": i < self.shots_started})).collect::<Vec<_>>(),
            "production": self.production, "ended": self.ended, "waiting": self.waiting,
            "shots_started": self.shots_started,
            "blocks": self.blocks, "blocks_done": self.blocks_done,
            "denoise": self.denoise, "decode": self.decode, "encode_s": self.encode_s,
            "elapsed_s": self.started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0),
            "first_frame_s": self.first_frame_s, "total_s": self.total_s,
            "width": self.width, "height": self.height, "frames": self.frames.len(),
            "events": self.events,
            "pending": self.pending.iter().map(|p| json!({"prompt": p.prompt, "cut": p.cut})).collect::<Vec<_>>(),
            "prompt": self.prompt_now, "error": self.error, "stopped": self.stop,
            "queue_position": queue_position,
            "y4m": self.y4m,
        })
    }
}

/// Prompt embeddings by text, filled by the text thread.
struct TextCache {
    state: Mutex<TextState>,
    cv: Condvar,
    tx: Mutex<Option<mpsc::Sender<String>>>,
}

#[derive(Default)]
struct TextState {
    done: HashMap<String, Result<Arc<Vec<f32>>, String>>,
    order: VecDeque<String>,
    pending: HashSet<String>,
}

impl TextCache {
    fn new() -> Self {
        Self {
            state: Mutex::new(TextState::default()),
            cv: Condvar::new(),
            tx: Mutex::new(None),
        }
    }

    /// Queue `text` for encoding unless it is done or on its way.
    fn request(&self, text: &str) {
        let mut s = self.state.lock().unwrap();
        if s.done.contains_key(text) || s.pending.contains(text) {
            return;
        }
        s.pending.insert(text.to_string());
        drop(s);
        if let Some(tx) = self.tx.lock().unwrap().as_ref() {
            let _ = tx.send(text.to_string());
        }
    }

    fn ready(&self, text: &str) -> bool {
        self.state.lock().unwrap().done.contains_key(text)
    }

    fn wait(&self, text: &str) -> Result<Arc<Vec<f32>>> {
        self.request(text);
        let mut s = self.state.lock().unwrap();
        loop {
            if let Some(r) = s.done.get(text) {
                return r.clone().map_err(|e| anyhow!("encoding the prompt: {e}"));
            }
            s = self.cv.wait(s).unwrap();
        }
    }

    fn put(&self, text: String, r: Result<Arc<Vec<f32>>, String>) {
        let mut s = self.state.lock().unwrap();
        s.pending.remove(&text);
        if s.done.insert(text.clone(), r).is_none() {
            s.order.push_back(text);
        }
        while s.order.len() > 64 {
            if let Some(old) = s.order.pop_front() {
                s.done.remove(&old);
            }
        }
        drop(s);
        self.cv.notify_all();
    }
}

pub struct Shared {
    jobs: Mutex<Vec<Job>>,
    info: Mutex<Value>,
    next: Mutex<u64>,
    text: TextCache,
    /// The variant's frame rate (a job's Y4M header).
    fps: usize,
}

impl Shared {
    fn with<R>(&self, id: u64, f: impl FnOnce(&mut Job) -> R) -> Option<R> {
        self.jobs
            .lock()
            .unwrap()
            .iter_mut()
            .find(|j| j.id == id)
            .map(f)
    }
}

/// The prompt side, owned by the text thread.
enum Text {
    Synthetic { len: usize, dim: usize },
    Umt5(Box<longlive_text::PromptEncoder>),
}

impl Text {
    fn encode(&self, prompt: &str) -> Result<Vec<f32>> {
        match self {
            Text::Synthetic { len, dim } => {
                let seed = prompt.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                    (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
                });
                Ok(Rng::new(seed).normal(len * dim))
            }
            Text::Umt5(enc) => Ok(enc.encode(prompt)?),
        }
    }

    fn device(&self) -> String {
        match self {
            Text::Synthetic { .. } => "synthetic".into(),
            Text::Umt5(enc) => enc.device(),
        }
    }
}

/// What the engine hands the JPEG thread, in order.
enum Out {
    Frames {
        id: u64,
        width: usize,
        height: usize,
        rgb: Vec<u8>,
    },
    End {
        id: u64,
        stage: Stage,
        error: Option<String>,
    },
}

fn jpeg(frame: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(frame.len() / 10);
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY)
        .encode(
            frame,
            width as u32,
            height as u32,
            image::ExtendedColorType::Rgb8,
        )
        .expect("JPEG encoding into memory");
    out
}

/// Compresses decoded blocks into the jobs' frames, in the engine's order.
fn jpeg_thread(shared: Arc<Shared>, rx: mpsc::Receiver<Out>) {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    for m in rx {
        match m {
            Out::Frames {
                id,
                width,
                height,
                rgb,
            } => {
                // The lossless copy first, outside the jobs lock: a block at 704p is ~90 MB.
                let wanted = shared
                    .jobs
                    .lock()
                    .unwrap()
                    .iter_mut()
                    .find(|j| j.id == id)
                    .and_then(|j| {
                        let path = j.y4m.clone().filter(|_| j.y4m_error.is_none())?;
                        Some((path, j.y4m_out.take()))
                    });
                if let Some((path, out)) = wanted {
                    let written = (|| -> Result<crate::Y4m> {
                        let mut y = match out {
                            Some(y) => y,
                            None => {
                                if let Some(dir) = path.parent() {
                                    std::fs::create_dir_all(dir)?;
                                }
                                crate::Y4m::create(&path, width, height, shared.fps as u32)?
                            }
                        };
                        y.frames(&rgb)?;
                        Ok(y)
                    })();
                    let mut jobs = shared.jobs.lock().unwrap();
                    if let Some(j) = jobs.iter_mut().find(|j| j.id == id) {
                        match written {
                            Ok(y) => j.y4m_out = Some(y),
                            Err(e) => j.y4m_error = Some(format!("{}: {e:#}", path.display())),
                        }
                    }
                }
                let px = width * height * 3;
                let frames: Vec<&[u8]> = rgb.chunks_exact(px).collect();
                let per = frames.len().div_ceil(threads).max(1);
                let jpegs: Vec<Vec<u8>> = std::thread::scope(|sc| {
                    let hs: Vec<_> = frames
                        .chunks(per)
                        .map(|c| {
                            sc.spawn(move || {
                                c.iter().map(|f| jpeg(f, width, height)).collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    hs.into_iter()
                        .flat_map(|h| h.join().expect("JPEG worker"))
                        .collect()
                });
                let mut jobs = shared.jobs.lock().unwrap();
                if let Some(j) = jobs.iter_mut().find(|j| j.id == id) {
                    if j.first_frame_s.is_none() {
                        j.first_frame_s = j.started.map(|t| t.elapsed().as_secs_f64());
                    }
                    j.width = width;
                    j.height = height;
                    j.bytes += jpegs.iter().map(Vec::len).sum::<usize>();
                    j.frames.extend(jpegs);
                }
                // Drop the oldest finished jobs while over the memory budget.
                while jobs.iter().map(|j| j.bytes).sum::<usize>() > KEEP_BYTES {
                    match jobs.iter().position(|j| j.stage.finished()) {
                        Some(i) => {
                            jobs.remove(i);
                        }
                        None => break,
                    }
                }
            }
            Out::End { id, stage, error } => {
                shared.with(id, |j| {
                    // The file is whole once the last block is in: closed before the job
                    // reads as finished. A clip whose file failed is a failed job.
                    j.y4m_out = None;
                    let (stage, error) = match j.y4m_error.take() {
                        Some(e) if error.is_none() => {
                            (Stage::Failed, Some(format!("could not write the Y4M: {e}")))
                        }
                        _ => (stage, error),
                    };
                    j.stage = stage;
                    j.error = error;
                    j.total_s = j.started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                });
            }
        }
    }
}

/// Loads everything, then runs jobs forever. Runs on the engine thread.
pub fn engine<B: Backend>(
    be: B,
    s: &Settings,
    shared: Arc<Shared>,
    rx: mpsc::Receiver<u64>,
    text_gpu: Option<TextOnGpu>,
) -> Result<()> {
    let m = Model::new(s)?;
    let t0 = Instant::now();
    let stage = |what: &str| {
        eprintln!("engine: {what} ({:.1}s)", t0.elapsed().as_secs_f64());
        let mut info = shared.info.lock().unwrap();
        info["loading"] = json!(what);
        info["loading_s"] = json!(t0.elapsed().as_secs_f64());
    };
    stage(&format!("starting on {}", be.name()));
    let cfg = &m.cfg;
    let (mut dit, decoder, text) = match &s.weights {
        Weights::Synthetic => (
            WanDit::load_with(&be, cfg.clone(), &Synthetic { seed: 1 }, s.quant)?,
            Decoder::load(&be, &s.decoder, cfg, true, m.variant.default_tae())?,
            Text::Synthetic {
                len: cfg.text_len,
                dim: cfg.text_dim,
            },
        ),
        Weights::Real {
            transformer,
            loras,
            text_encoder,
            tokenizer,
        } => {
            stage("opening the text encoder");
            let text = Text::Umt5(Box::new(longlive_text::PromptEncoder::open(
                tokenizer,
                text_encoder,
                longlive_text::Umt5Config::xxl(),
            )?));
            stage("checking the checkpoint");
            let src =
                crate::long::open_dit_source(cfg, transformer, loras, m.variant.lora_alpha_rank())?;
            stage(&format!(
                "loading the transformer onto the GPU ({})",
                m.variant.base()
            ));
            let dit = WanDit::load_with(
                &be,
                cfg.clone(),
                src.as_ref(),
                m.variant.weights_for(s.quant, src.as_ref()),
            )?;
            drop(src);
            stage(match s.decoder.decoder {
                DecoderKind::Taehv => "loading the TAEHV decoder",
                DecoderKind::Vae => "loading the Wan VAE decoder",
            });
            let decoder = Decoder::load(&be, &s.decoder, cfg, false, m.variant.default_tae())?;
            // Last, so the device's free memory is what the DiT left.
            let text = match text_gpu {
                Some(open) => {
                    stage("loading the text encoder onto the GPU");
                    match open(tokenizer, text_encoder)? {
                        Some(enc) => Text::Umt5(Box::new(enc)),
                        None => text,
                    }
                }
                None => text,
            };
            (dit, decoder, text)
        }
    };
    dit.set_attn8(s.attn8);
    // Memory pictures: the Wan VAE encoder, after the DiT and the decoder.
    let encoder = if m.pictures {
        stage("loading the VAE encoder for memory pictures");
        let enc = match &s.weights {
            Weights::Synthetic => WanVaeEncoder::from_source(
                &be,
                &Synthetic { seed: 5 },
                WanVaeConfig::tiny(8, cfg.out_channels),
            )?,
            Weights::Real { .. } => {
                let dir = s.decoder.vae.as_ref().expect("pictures need --vae");
                WanVaeEncoder::load(&be, dir)
                    .with_context(|| format!("loading the VAE encoder from {}", dir.display()))?
            }
        };
        let v = &enc.cfg;
        if v.z_dim != cfg.in_channels
            || v.spatial_factor() != cfg.vae_spatial
            || v.temporal_factor() != cfg.vae_temporal
        {
            return Err(anyhow!(
                "the VAE encodes {}-channel latents at ×{} / ×{}; the model takes {}-channel ones at ×{} / ×{} (Wan 2.2's VAE for TI2V-5B)",
                v.z_dim,
                v.spatial_factor(),
                v.temporal_factor(),
                cfg.in_channels,
                cfg.vae_spatial,
                cfg.vae_temporal
            ));
        }
        Some(enc)
    } else {
        None
    };
    let text_device = text.device();
    eprintln!("engine: prompts encode on {text_device}");
    shared.info.lock().unwrap()["text_device"] = json!(text_device);
    // The text thread: UMT5 (projections on the CPU or on their own GPU
    // stream) beside the streaming rollout.
    {
        let (tx, trx) = mpsc::channel::<String>();
        *shared.text.tx.lock().unwrap() = Some(tx);
        let sh = shared.clone();
        std::thread::Builder::new()
            .name("text".into())
            .spawn(move || {
                for t in trx {
                    let r = text.encode(&t).map(Arc::new).map_err(|e| format!("{e:#}"));
                    sh.text.put(t, r);
                }
            })
            .context("spawn the text thread")?;
    }
    if let Some(dir) = &s.gallery {
        let g = crate::gallery::Gallery::open(dir)?;
        let mut examples = Vec::new();
        for e in &g.entries {
            shared
                .text
                .put(e.prompt.clone(), Ok(Arc::new(g.embeds(e, cfg)?)));
            examples.push(e.prompt.clone());
        }
        eprintln!("engine: {} gallery prompts cached", examples.len());
        shared.info.lock().unwrap()["examples"] = json!(examples);
    }
    let (out_tx, out_rx) = mpsc::channel::<Out>();
    {
        let sh = shared.clone();
        std::thread::Builder::new()
            .name("jpeg".into())
            .spawn(move || jpeg_thread(sh, out_rx))
            .context("spawn the JPEG thread")?;
    }
    stage("waiting for the GPU");
    be.sync();
    {
        let mut info = shared.info.lock().unwrap();
        info["ready"] = json!(true);
        info["backend"] = json!(be.name());
        info["load_s"] = json!(t0.elapsed().as_secs_f64());
    }
    eprintln!(
        "engine ready on {} in {:.1}s",
        be.name(),
        t0.elapsed().as_secs_f64()
    );

    for id in rx {
        let Some(go) = shared.with(id, |j| {
            if j.stop.is_some() {
                return false;
            }
            j.started = Some(Instant::now());
            j.stage = Stage::Encoding;
            shared.info.lock().unwrap()["running"] = json!(id);
            true
        }) else {
            continue;
        };
        if !go {
            continue;
        }
        let end = match run_job(
            &be,
            &m,
            s,
            &dit,
            &decoder,
            encoder.as_ref(),
            &shared,
            &out_tx,
            id,
        ) {
            Ok(None) => Out::End {
                id,
                stage: Stage::Done,
                error: None,
            },
            Ok(Some(why)) => {
                eprintln!("job {id} stopped: {why}");
                Out::End {
                    id,
                    stage: Stage::Stopped,
                    error: None,
                }
            }
            Err(e) => {
                eprintln!("job {id} failed: {e:#}");
                Out::End {
                    id,
                    stage: Stage::Failed,
                    error: Some(format!("{e:#}")),
                }
            }
        };
        let _ = out_tx.send(end);
        shared.info.lock().unwrap()["running"] = Value::Null;
    }
    Ok(())
}

/// What the engine reads from the job table before each block.
struct Control {
    stop: Option<String>,
    extend: usize,
    switch: Option<Switch>,
    /// A production's shot list, when it changed since the last block.
    shots: Option<(Vec<ShotReq>, u64)>,
    ended: bool,
}

fn cut_text(prefix: Option<&str>, prompt: &str) -> String {
    format!("{}{prompt}", prefix.unwrap_or(""))
}

/// One streaming rollout. `Ok(Some(reason))` when it was stopped early.
#[allow(clippy::too_many_arguments)]
fn run_job<B: Backend>(
    be: &B,
    m: &Model,
    s: &Settings,
    dit: &WanDit<B>,
    decoder: &Decoder<B>,
    encoder: Option<&WanVaeEncoder<B>>,
    shared: &Shared,
    out: &mpsc::Sender<Out>,
    id: u64,
) -> Result<Option<String>> {
    let t = Instant::now();
    let (shots, seed, production, mut rev) = shared
        .with(id, |j| (j.shots.clone(), j.seed, j.production, j.shots_rev))
        .ok_or_else(|| anyhow!("job {id} was dropped"))?;
    let script_of = |shots: &[ShotReq]| Script {
        shots: shots
            .iter()
            .map(|sh| Shot {
                prompt: sh.prompt.clone(),
                blocks: Some(sh.blocks),
                cut: sh.cut && m.cuts,
                entities: Vec::new(),
                location: None,
            })
            .collect(),
        negative: None,
    };
    let prefix = m.variant.cut_prefix();
    let script = script_of(&shots);
    let total: usize = shots.iter().map(|sh| sh.blocks).sum();
    let mut plan: Vec<BlockPlan> = script.plan(total, prefix);
    let mut shot_prompts: Vec<String> = shots.iter().map(|sh| sh.prompt.clone()).collect();
    let mut shot_recall: Vec<Option<usize>> = shots.iter().map(|sh| sh.recall).collect();
    let mut shot_memory: Vec<Option<ShotMemory>> =
        shots.iter().map(|sh| sh.memory.clone()).collect();
    let mut shot_blocks: Vec<usize> = shots.iter().map(|sh| sh.blocks).collect();
    for p in &plan {
        shared.text.request(&p.text);
    }
    let mut prompts: HashMap<String, Prompt<B>> = HashMap::new();
    let prepare = |prompts: &mut HashMap<String, Prompt<B>>, text: &str| -> Result<()> {
        if !prompts.contains_key(text) {
            let e = shared.text.wait(text)?;
            prompts.insert(text.to_string(), dit.prepare_prompt(be, &e));
        }
        Ok(())
    };
    prepare(&mut prompts, &plan[0].text)?;
    shared.with(id, |j| {
        j.encode_s = t.elapsed().as_secs_f64();
        j.stage = Stage::Streaming;
        j.blocks = plan.len();
        j.prompt_now = shot_prompts[0].clone();
    });

    let cfg = &m.cfg;
    let ccfg = &m.ccfg;
    let (_, lh, lw) = m.geometry.latent_for(cfg);
    let mut roll = CausalRollout::new(be, dit, ccfg.clone(), (lh, lw), s.ffn_chunk, seed)?;
    let mut st = decoder.stream();
    let mut bank = AnchorBank::default();
    // Memory pictures: encoded once per key, written through the chain.
    let mut chain: MemoryChain<B> = MemoryChain::new(ccfg.block_frames, ROPE_FRAMES);
    let mut pictures: HashMap<String, MemoryPicture<B>> = HashMap::new();
    let memory_frames = 4 * ccfg.block_frames - 3;
    let mut emitted = 0usize;
    let mut b = 0usize;
    loop {
        let ctl = shared
            .with(id, |j| {
                let stop = j.stop.clone().or_else(|| {
                    (j.last_seen.elapsed() > IDLE)
                        .then(|| "the page stopped asking for frames".to_string())
                });
                let extend = std::mem::take(&mut j.extend_blocks);
                j.blocks += extend;
                // A cut's first block needs only its prefixed prompt; the
                // plain one (encoded next) is needed a block later.
                let ready = j.pending.front().is_some_and(|sw| {
                    shared.text.ready(&if sw.cut && m.cuts {
                        cut_text(prefix, &sw.prompt)
                    } else {
                        sw.prompt.clone()
                    })
                });
                let changed = (j.shots_rev != rev).then(|| (j.shots.clone(), j.shots_rev));
                // The shot of the block about to run is fixed from here on:
                // `/shots` may replace only shots after it.
                if j.production
                    && let Some(si) = shot_at(&j.shots, b)
                {
                    j.shots_started = j.shots_started.max(si + 1);
                }
                Control {
                    stop,
                    extend,
                    switch: if ready { j.pending.pop_front() } else { None },
                    shots: changed,
                    ended: j.ended,
                }
            })
            .ok_or_else(|| anyhow!("job {id} was dropped"))?;
        if let Some(why) = ctl.stop {
            return Ok(Some(why));
        }
        // A production's shots changed: blocks before `b` belong to shots
        // that started, which `/shots` never changes, so only the rest of
        // the plan is rebuilt.
        if let Some((new_shots, r)) = ctl.shots {
            rev = r;
            let total: usize = new_shots.iter().map(|sh| sh.blocks).sum();
            let fresh = script_of(&new_shots).plan(total, prefix);
            plan.truncate(b);
            plan.extend(fresh.into_iter().skip(b));
            shot_prompts = new_shots.iter().map(|sh| sh.prompt.clone()).collect();
            shot_recall = new_shots.iter().map(|sh| sh.recall).collect();
            shot_memory = new_shots.iter().map(|sh| sh.memory.clone()).collect();
            shot_blocks = new_shots.iter().map(|sh| sh.blocks).collect();
            let planned = plan.len();
            shared.with(id, |j| j.blocks = planned);
        }
        if ctl.extend > 0
            && let Some(last) = plan.last().cloned()
        {
            for _ in 0..ctl.extend {
                plan.push(BlockPlan {
                    text: shot_prompts[last.shot].clone(),
                    shot: last.shot,
                    cut: false,
                    new_shot: false,
                });
            }
        }
        if let Some(sw) = ctl.switch
            && b < plan.len()
        {
            let si = shot_prompts.len();
            shot_prompts.push(sw.prompt.clone());
            shot_recall.push(None);
            shot_memory.push(None);
            shot_blocks.push(plan.len() - b);
            let cut = sw.cut && m.cuts && b > 0;
            for (k, p) in plan[b..].iter_mut().enumerate() {
                *p = BlockPlan {
                    text: if k == 0 && cut {
                        cut_text(prefix, &sw.prompt)
                    } else {
                        sw.prompt.clone()
                    },
                    shot: si,
                    cut: k == 0 && cut,
                    new_shot: k == 0 && b > 0,
                };
            }
        }
        if b >= plan.len() {
            if !production || ctl.ended {
                break;
            }
            // A production waits at the end of its queue for more shots.
            shared.with(id, |j| {
                if !j.waiting {
                    j.waiting = true;
                    j.events
                        .push(json!({"frame": emitted, "block": b, "kind": "waiting"}));
                }
            });
            std::thread::sleep(Duration::from_millis(50));
            continue;
        }
        let p = plan[b].clone();
        let tb = Instant::now();
        prepare(&mut prompts, &p.text)?;
        if b == 0 || p.new_shot {
            let kind = match (b, p.cut) {
                (0, _) => "start",
                (_, true) => "cut",
                _ => "switch",
            };
            let prompt = shot_prompts[p.shot].clone();
            shared.with(id, |j| {
                j.waiting = false;
                j.events.push(
                    json!({"frame": emitted, "block": b, "kind": kind, "shot": p.shot, "prompt": prompt}),
                );
                j.prompt_now = prompt;
            });
        }
        // LongLive 1.0 / Self-Forcing: a new shot recaches the window.
        if p.new_shot && ccfg.switch_recache {
            roll.switch_prompt(be, &prompts[&p.text], None)?;
        }
        // Memory pictures: the shot starts through the release's chain
        // (`G` at frame 0, the Ms after it, this shot's first block at the
        // gap φ, pinned), the cache emptied of the earlier shots' video.
        if (b == 0 || p.new_shot)
            && let Some(mem) = shot_memory.get(p.shot).cloned().flatten()
            && let Some(enc) = encoder
        {
            let t0 = Instant::now();
            for pic in mem.pictures() {
                if pictures.contains_key(&pic.key) {
                    continue;
                }
                let e = shared.text.wait(&pic.text)?;
                let prompt = Arc::new(dit.prepare_prompt(be, &e));
                let latent = enc
                    .memory_block(
                        be,
                        &pic.image,
                        m.geometry.width,
                        m.geometry.height,
                        memory_frames,
                    )
                    .with_context(|| format!("encoding memory picture {}", pic.key))?;
                pictures.insert(
                    pic.key.clone(),
                    MemoryPicture {
                        key: pic.key.clone(),
                        watermark: pic.watermark,
                        latent: latent.into(),
                        prompt,
                    },
                );
            }
            let encode_s = t0.elapsed().as_secs_f64();
            let g = mem.g.as_ref().map(|g| pictures[&g.key].clone());
            let ms: Vec<MemoryPicture<B>> =
                mem.ms.iter().map(|x| pictures[&x.key].clone()).collect();
            let mut note = None;
            let route = match &mem.route {
                PictureRoute::Keep => ShotRoute::Continue,
                PictureRoute::Drop => ShotRoute::NewPlace,
                PictureRoute::Recall(key) => {
                    match chain.bank().iter().position(|x| x.key == *key) {
                        Some(i) => ShotRoute::Recall(i),
                        None => {
                            note = Some(format!(
                                "recall of {key}: not a memory picture of this job; kept the chain"
                            ));
                            ShotRoute::Continue
                        }
                    }
                }
            };
            let frames = MemoryChain::<B>::shot_frames(
                shot_blocks.get(p.shot).copied().unwrap_or(1),
                ccfg.block_frames,
                ccfg.shot_rope_offset,
            );
            let start = chain
                .start_shot(be, &mut roll, route, g.as_ref(), &ms, frames)
                .context("starting the shot from its memory pictures")?;
            let chain_s = t0.elapsed().as_secs_f64() - encode_s;
            let summary = mem.summary();
            shared.with(id, |j| {
                j.events.push(json!({
                    "frame": emitted, "block": b, "kind": "pictures", "shot": p.shot,
                    "g": summary["g"], "m": summary["m"], "route": summary["route"],
                    "restart": start.restart, "written": start.written, "positions": start.positions,
                    "blocks": start.blocks, "video_start": start.video_start,
                    "encode_s": encode_s, "chain_s": chain_s, "note": note,
                }));
            });
        }
        // Anchor memory: a cut that recalls an earlier shot refills the
        // cache with the video's first block and that shot's first block.
        // A plain cut keeps the release's behaviour (no refill): with
        // nothing to match it on, a refill drags the previous scene into
        // the new one.
        if p.cut
            && m.memory
            && let Some(k) = shot_recall[p.shot]
            && let Some(r) = bank.anchors.iter().find(|a| a.shot == k)
        {
            let mut mem: Vec<&Anchor> = Vec::new();
            if let Some(g) = bank.global() {
                mem.push(g);
            }
            if !mem.iter().any(|g| g.shot == r.shot) {
                mem.push(r);
            }
            let blocks: Vec<(&[f32], &Prompt<B>)> = mem
                .iter()
                .map(|a| (a.latent.as_slice(), &prompts[&a.text]))
                .collect();
            roll.prefill(be, &blocks, None)?;
            let shots: Vec<usize> = mem.iter().map(|a| a.shot).collect();
            shared.with(id, |j| {
                j.events
                    .push(json!({"frame": emitted, "block": b, "kind": "memory", "shots": shots}));
            });
        }
        let nf = roll.next_block_frames();
        let x = roll.next_block_with(
            be,
            &BlockInput {
                prompt: &prompts[&p.text],
                negative: None,
                scene_cut: p.cut && !ccfg.switch_recache,
            },
        )?;
        // Keep the video's first block (`G`) and the first block of every
        // shot a later shot recalls.
        // A production keeps every shot's: a shot written later may recall it.
        let keep = b == 0 || production || shot_recall.iter().flatten().any(|&k| k == p.shot);
        if m.memory
            && keep
            && nf == ccfg.block_frames
            && bank.anchors.iter().all(|a| a.shot != p.shot)
        {
            let mut latent = be.download(x);
            latent.truncate(cfg.out_channels * nf * lh * lw);
            bank.remember_first(Anchor {
                shot: p.shot,
                latent,
                text: p.text.clone(),
                entities: Vec::new(),
                location: None,
            });
        }
        let den = tb.elapsed().as_secs_f64();
        let Packed {
            buf: packed,
            frames: n,
            h,
            w,
        } = decoder.block(be, &mut st, x, nf, lh, lw);
        let raw = be.download_rgba8(&packed);
        let rgb = longlive_core::backend::rgba_to_rgb(&raw[..n * h * w * 4]);
        let dec = tb.elapsed().as_secs_f64() - den;
        emitted += n;
        out.send(Out::Frames {
            id,
            width: w,
            height: h,
            rgb,
        })
        .map_err(|_| anyhow!("the JPEG thread is gone"))?;
        let planned = plan.len();
        shared.with(id, |j| {
            j.blocks_done = b + 1;
            j.blocks = planned;
            j.denoise.push(den);
            j.decode.push(dec);
        });
        b += 1;
    }
    Ok(None)
}

fn hdr(k: &str, v: &str) -> tiny_http::Header {
    tiny_http::Header::from_bytes(k, v).expect("valid header")
}

/// Send with the CORS headers for an allowed origin, if this request has one.
fn send<R: std::io::Read>(
    req: tiny_http::Request,
    resp: tiny_http::Response<R>,
    cors: &[tiny_http::Header],
) {
    let mut resp = resp;
    for h in cors {
        resp = resp.with_header(h.clone());
    }
    let _ = req.respond(resp);
}

fn respond_json(req: tiny_http::Request, code: u16, v: &Value, cors: &[tiny_http::Header]) {
    let r = tiny_http::Response::from_string(v.to_string())
        .with_status_code(code)
        .with_header(hdr("Content-Type", "application/json"))
        .with_header(hdr("Cache-Control", "no-store"));
    send(req, r, cors);
}

/// CORS headers when the request's `Origin` is the one allowed origin.
fn cors_for(req: &tiny_http::Request, allow: Option<&str>) -> Vec<tiny_http::Header> {
    let origin = req
        .headers()
        .iter()
        .find(|h| h.field.equiv("Origin"))
        .map(|h| h.value.as_str().to_string());
    match (origin, allow) {
        (Some(o), Some(a)) if o.trim_end_matches('/') == a.trim_end_matches('/') => vec![
            hdr("Access-Control-Allow-Origin", &o),
            hdr("Vary", "Origin"),
            hdr("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
            hdr("Access-Control-Allow-Headers", "Content-Type"),
            // Chrome's Private Network Access: a public https page calling 127.0.0.1.
            hdr("Access-Control-Allow-Private-Network", "true"),
            hdr("Access-Control-Max-Age", "600"),
        ],
        _ => Vec::new(),
    }
}

fn header(req: &tiny_http::Request, k: &str) -> Option<String> {
    req.headers()
        .iter()
        .find(|h| h.field.as_str().as_str().eq_ignore_ascii_case(k))
        .map(|h| h.value.as_str().to_string())
}

/// CSRF guard for every POST: a cross-site form or `text/plain` fetch skips
/// the CORS preflight, so the type and origin are checked here.
fn post_allowed(req: &tiny_http::Request, cors: &[tiny_http::Header]) -> bool {
    let json_body = header(req, "Content-Type").is_some_and(|c| c.starts_with("application/json"));
    let origin_ok = match header(req, "Origin") {
        None => true,
        Some(o) => {
            !cors.is_empty()
                // Same origin, direct (http) or behind a TLS proxy / tunnel.
                || header(req, "Host")
                    .is_some_and(|h| o == format!("http://{h}") || o == format!("https://{h}"))
        }
    };
    json_body && origin_ok
}

fn read_json(req: &mut tiny_http::Request, cap: usize) -> Result<Value, String> {
    let mut body = String::new();
    req.as_reader()
        .take(cap as u64 + 1)
        .read_to_string(&mut body)
        .map_err(|_| "unreadable body".to_string())?;
    if body.len() > cap {
        return Err(format!("the body is over {} KiB", cap / 1024));
    }
    serde_json::from_str(&body).map_err(|e| format!("body is not JSON: {e}"))
}

/// The body cap of `generate` / `shots`: pictures need room.
fn body_cap(m: &Model) -> usize {
    if m.pictures {
        MAX_BODY_PICTURES
    } else {
        MAX_BODY
    }
}

fn check_prompt(p: &str) -> Result<String, String> {
    let p = p.trim();
    if p.is_empty() {
        return Err("Write a prompt first.".into());
    }
    if p.chars().count() > MAX_PROMPT {
        return Err(format!("Prompts are limited to {MAX_PROMPT} characters."));
    }
    Ok(p.to_string())
}

fn seconds_field(v: &Value, k: &str) -> Result<Option<f64>, String> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => match x.as_f64() {
            Some(s) if s > 0.0 && s.is_finite() => Ok(Some(s)),
            _ => Err(format!("`{k}` must be a positive number of seconds")),
        },
    }
}

#[derive(Debug)]
struct NewJob {
    shots: Vec<ShotReq>,
    seed: u64,
    production: bool,
    /// Where the job's frames are also written, lossless.
    y4m: Option<PathBuf>,
}

/// `generate`'s `y4m`: a relative name under `--out-dir` (no `..`, no root).
fn y4m_path(v: &Value, m: &Model) -> Result<Option<PathBuf>, String> {
    let name = match v.get("y4m") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(s)) => s,
        Some(_) => return Err("`y4m` is a file name under the engine's --out-dir.".into()),
    };
    let Some(dir) = &m.out_dir else {
        return Err("`y4m` needs the engine started with --out-dir.".into());
    };
    let p = Path::new(name);
    if name.is_empty()
        || !p
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
    {
        return Err("`y4m` is a relative name under the engine's --out-dir (no `..`).".into());
    }
    Ok(Some(dir.join(p)))
}

/// `generate`'s `frames` for one prompt: `long --frames`' rule, a whole number of blocks
/// from frame 0 (`4·(F·b − 1) + 1` frames for `b` blocks of `F` latent frames).
fn blocks_of_frames(frames: u64, m: &Model) -> Result<usize, String> {
    // `long` starts a variant with an independent first frame on a one-frame block; this
    // engine's jobs are whole blocks, so their frame counts would not be `long`'s.
    if m.ccfg.independent_first_frame {
        return Err(
            "`frames` is not taken by this variant (its first block is one frame); use `seconds`."
                .into(),
        );
    }
    let f = m.ccfg.block_frames as u64;
    let blocks = (frames + 3) / (4 * f);
    if blocks == 0 || 4 * (f * blocks - 1) + 1 != frames {
        return Err(format!(
            "`frames` is {}n − 3 on this engine ({} for one block), got {frames}.",
            4 * f,
            4 * f - 3
        ));
    }
    Ok(blocks as usize)
}

/// Shots `raw[i]` numbered from `first` in their job: `{prompt, seconds?,
/// cut?, recall?, memory?}`. `recall` (LongLive 2.0) names an earlier shot
/// of the job, 0-based, that the shot's cut returns to. `earlier` are the
/// job's kept shots, whose memory pictures a new shot may name by key alone.
fn parse_shots(
    raw: &[Value],
    first: usize,
    default_s: f64,
    m: &Model,
    earlier: &[ShotReq],
) -> Result<Vec<ShotReq>, String> {
    let mut known: HashMap<String, PictureReq> = HashMap::new();
    let mut known_m: HashSet<String> = HashSet::new();
    fn learn(sh: &ShotReq, known: &mut HashMap<String, PictureReq>, known_m: &mut HashSet<String>) {
        for pic in sh.memory.iter().flat_map(ShotMemory::pictures) {
            known.insert(pic.key.clone(), pic.clone());
        }
        for pic in sh.memory.iter().flat_map(|mm| mm.ms.iter()) {
            known_m.insert(pic.key.clone());
        }
    }
    for sh in earlier {
        learn(sh, &mut known, &mut known_m);
    }
    let label = |i: usize| {
        if raw.len() > 1 || first > 0 {
            format!("Shot {}: ", first + i + 1)
        } else {
            String::new()
        }
    };
    let mut shots = Vec::with_capacity(raw.len());
    for (i, s) in raw.iter().enumerate() {
        let n = first + i;
        let prompt = check_prompt(s.get("prompt").and_then(Value::as_str).unwrap_or(""))
            .map_err(|e| format!("{}{e}", label(i)))?;
        let secs = seconds_field(s, "seconds")
            .map_err(|e| format!("{}{e}", label(i)))?
            .unwrap_or(default_s);
        let cut = s.get("cut").and_then(Value::as_bool).unwrap_or(true) && m.cuts && n > 0;
        let recall = match s.get("recall") {
            None | Some(Value::Null) => None,
            Some(r) => {
                let k = r
                    .as_u64()
                    .ok_or_else(|| format!("Shot {}: `recall` is a shot number.", n + 1))?
                    as usize;
                if !m.memory {
                    return Err(format!(
                        "{} has no anchor memory (LongLive 2.0's scene cuts only).",
                        m.variant.label()
                    ));
                }
                if k >= n {
                    return Err(format!("Shot {} can only recall an earlier shot.", n + 1));
                }
                if !cut {
                    return Err(format!(
                        "Shot {} recalls shot {} but does not cut in.",
                        n + 1,
                        k + 1
                    ));
                }
                Some(k)
            }
        };
        let memory = match s.get("memory") {
            None | Some(Value::Null) => None,
            Some(mv) => {
                if !m.pictures {
                    return Err(format!(
                        "{} takes no memory pictures ({}).",
                        m.variant.label(),
                        if !m.memory {
                            "LongLive 2.0's scene cuts only"
                        } else if m.ccfg.kv_quant {
                            "the 4-bit K/V cache holds no memory blocks"
                        } else {
                            "start the engine with --vae, the Wan 2.2 VAE"
                        }
                    ));
                }
                if recall.is_some() {
                    return Err(format!(
                        "Shot {}: `memory` pictures and an anchor `recall` do not go together.",
                        n + 1
                    ));
                }
                if n > 0 && !cut {
                    return Err(format!(
                        "Shot {} starts from memory pictures but does not cut in.",
                        n + 1
                    ));
                }
                Some(
                    parse_memory(mv, n, &known, &known_m)
                        .map_err(|e| format!("Shot {}: {e}", n + 1))?,
                )
            }
        };
        let sh = ShotReq {
            prompt,
            blocks: m.blocks_for(secs),
            cut,
            recall,
            memory,
        };
        learn(&sh, &mut known, &mut known_m);
        shots.push(sh);
    }
    Ok(shots)
}

/// A shot's `memory` field (`{g?, m?, route?, recall?}`); `known` are the
/// pictures the job has by key, `known_m` the Ms a recall may name.
fn parse_memory(
    v: &Value,
    shot: usize,
    known: &HashMap<String, PictureReq>,
    known_m: &HashSet<String>,
) -> Result<ShotMemory, String> {
    if !v.is_object() {
        return Err("`memory` is an object {g?, m?, route?, recall?}.".into());
    }
    let g = match v.get("g") {
        None | Some(Value::Null) => None,
        Some(gv) => Some(parse_picture(gv, known, shot as i64 - 1).map_err(|e| format!("G: {e}"))?),
    };
    let mut ms = Vec::new();
    match v.get("m") {
        None | Some(Value::Null) => {}
        Some(Value::Array(a)) => {
            for (i, mv) in a.iter().enumerate() {
                ms.push(
                    parse_picture(mv, known, shot as i64 - 1)
                        .map_err(|e| format!("M {}: {e}", i + 1))?,
                );
            }
        }
        Some(_) => return Err("`memory.m` is a list of pictures.".into()),
    }
    if g.iter().count() + ms.len() > MAX_PICTURES_PER_SHOT {
        return Err(format!(
            "at most {MAX_PICTURES_PER_SHOT} memory pictures a shot."
        ));
    }
    if g.is_none() && ms.is_empty() && !matches!(v.get("route"), Some(Value::String(_))) {
        return Err("`memory` names no picture.".into());
    }
    let mut seen = HashSet::new();
    for p in g.iter().chain(ms.iter()) {
        if !seen.insert(&p.key) {
            return Err(format!("picture {} is given twice.", p.key));
        }
    }
    let route = match v.get("route").and_then(Value::as_str).unwrap_or("keep") {
        "keep" => PictureRoute::Keep,
        "drop" | "new" => PictureRoute::Drop,
        "recall" => {
            let key = v
                .get("recall")
                .and_then(Value::as_str)
                .ok_or("`route: recall` names the M to return to in `recall`.")?;
            if !known_m.contains(key) && !ms.iter().any(|p| p.key == key) {
                return Err(format!("recall of {key}: no earlier shot gave that M."));
            }
            PictureRoute::Recall(key.to_string())
        }
        other => return Err(format!("`route` is keep, drop or recall, not {other:?}.")),
    };
    Ok(ShotMemory { g, ms, route })
}

/// `{key, image?, mime?, text?, watermark?}`: a new picture needs `image`
/// (base64 PNG / JPEG) and `text`; a known key may give neither.
fn parse_picture(
    v: &Value,
    known: &HashMap<String, PictureReq>,
    default_watermark: i64,
) -> Result<PictureReq, String> {
    let key = v
        .get("key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .ok_or("a picture needs a `key`.")?;
    if key.chars().count() > MAX_PICTURE_KEY
        || !key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.:/".contains(c))
    {
        return Err(format!(
            "a picture key is up to {MAX_PICTURE_KEY} letters, digits and - _ . : /"
        ));
    }
    let text = match v.get("text").and_then(Value::as_str).map(str::trim) {
        Some(t) if !t.is_empty() => Some(check_prompt(t)?),
        _ => None,
    };
    let watermark = match v.get("watermark") {
        None | Some(Value::Null) => None,
        Some(w) => Some(w.as_i64().ok_or("`watermark` is a shot number.")?),
    };
    let image = match v.get("image").and_then(Value::as_str) {
        Some(b64) => Some(decode_picture(b64)?),
        None => None,
    };
    let old = known.get(key);
    let image = match (image, old) {
        (Some(img), _) => Arc::new(img),
        (None, Some(o)) => o.image.clone(),
        (None, None) => return Err(format!("picture {key}: a new picture needs its `image`.")),
    };
    let text = match (text, old) {
        (Some(t), _) => t,
        (None, Some(o)) => o.text.clone(),
        (None, None) => return Err(format!("picture {key}: a new picture needs its `text`.")),
    };
    Ok(PictureReq {
        key: key.to_string(),
        text,
        watermark: watermark
            .or(old.map(|o| o.watermark))
            .unwrap_or(default_watermark),
        image,
    })
}

/// A base64 PNG / JPEG as RGB.
fn decode_picture(b64: &str) -> Result<Rgb8, String> {
    let b64 = b64.trim();
    let b64 = b64.split_once(";base64,").map(|(_, d)| d).unwrap_or(b64);
    if b64.len() > MAX_PICTURE_BYTES / 3 * 4 + 4 {
        return Err(format!(
            "a picture is at most {} MiB.",
            MAX_PICTURE_BYTES >> 20
        ));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("`image` is not base64: {e}"))?;
    let img =
        image::load_from_memory(&bytes).map_err(|e| format!("`image` is not a PNG / JPEG: {e}"))?;
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 || w > MAX_PICTURE_SIDE || h > MAX_PICTURE_SIDE {
        return Err(format!(
            "a picture is at most {MAX_PICTURE_SIDE} pixels a side ({w}x{h})."
        ));
    }
    Ok(Rgb8::new(w as usize, h as usize, img.to_rgb8().into_raw()))
}

/// `{shots: [{prompt, seconds?, cut?, recall?}]}` or `{prompt, seconds?}`,
/// plus `seed?` and `production?` (a job that waits at the end of its shots
/// for more, `POST /api/jobs/<id>/shots`, until `/end`).
fn parse_generate(v: &Value, m: &Model) -> Result<NewJob, String> {
    let production = v
        .get("production")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let raw: Vec<Value> = match (v.get("shots"), v.get("prompt")) {
        (Some(Value::Array(a)), _) => a.clone(),
        (None, Some(p)) => vec![json!({"prompt": p, "seconds": v.get("seconds")})],
        _ => return Err("Send `prompt` or a list of `shots`.".into()),
    };
    if raw.is_empty() {
        return Err("Write a prompt first.".into());
    }
    let (max_shots, max_blocks) = if production {
        (MAX_SHOTS_PER_POST, m.max_production_blocks)
    } else {
        (MAX_SHOTS, m.max_blocks)
    };
    if raw.len() > max_shots {
        return Err(format!("At most {max_shots} shots."));
    }
    // One prompt plays 20 s by default; a story's shots 5 s each.
    let default_s = if raw.len() == 1 && !production {
        20.0
    } else {
        5.0
    };
    let mut shots = parse_shots(&raw, 0, default_s, m, &[])?;
    // One prompt may give its length in frames, as `long --frames` takes it.
    match v.get("frames") {
        None | Some(Value::Null) => {}
        Some(f) => {
            if shots.len() != 1 || production || v.get("seconds").is_some_and(|s| !s.is_null()) {
                return Err("`frames` is for one prompt without `seconds`.".into());
            }
            let n = f.as_u64().ok_or("`frames` is a whole number.")?;
            shots[0].blocks = blocks_of_frames(n, m)?;
        }
    }
    let y4m = y4m_path(v, m)?;
    if y4m.is_some() && production {
        return Err("`y4m` is not for productions.".into());
    }
    let total: usize = shots.iter().map(|s| s.blocks).sum();
    if total > max_blocks {
        return Err(format!(
            "That is {:.0} s of video; this engine stops at {:.0} s.",
            m.seconds_of(total),
            m.seconds_of(max_blocks)
        ));
    }
    let seed = v.get("seed").and_then(Value::as_u64).unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64 % 1_000_000_000)
            .unwrap_or(7)
    });
    Ok(NewJob {
        shots,
        seed,
        production,
        y4m,
    })
}

/// The shot block `b` belongs to, if the shots reach that far.
fn shot_at(shots: &[ShotReq], b: usize) -> Option<usize> {
    let mut end = 0;
    for (i, s) in shots.iter().enumerate() {
        end += s.blocks;
        if b < end {
            return Some(i);
        }
    }
    None
}

fn frames_bundle(j: &Job, from: usize) -> Vec<u8> {
    let first = from.min(j.frames.len());
    let last = (first + FRAMES_PER_FETCH).min(j.frames.len());
    let mut out = Vec::new();
    out.extend_from_slice(&((last - first) as u32).to_le_bytes());
    for f in &j.frames[first..last] {
        out.extend_from_slice(&(f.len() as u32).to_le_bytes());
        out.extend_from_slice(f);
    }
    out
}

/// Serve until killed. `start_engine` builds the backend on the engine thread.
pub fn serve(
    s: Settings,
    start_engine: impl FnOnce(&Settings, Arc<Shared>, mpsc::Receiver<u64>) -> Result<()>
    + Send
    + 'static,
) -> Result<()> {
    let m = Model::new(&s)?;
    let synthetic = matches!(s.weights, Weights::Synthetic);
    let ccfg = &m.ccfg;
    let shared = Arc::new(Shared {
        fps: m.fps(),
        jobs: Mutex::new(Vec::new()),
        info: Mutex::new(json!({
            "ready": false, "error": null, "backend": null, "loading": "starting",
            // A job may ask for a lossless Y4M (`y4m`) and give its length in `frames`.
            "y4m": m.out_dir.is_some(), "frames_per_block": 4 * m.ccfg.block_frames,
            "synthetic": synthetic,
            "decoder": match s.decoder.decoder { DecoderKind::Taehv => "taehv", DecoderKind::Vae => "vae" },
            "variant": format!("{:?}", m.variant), "label": m.variant.label(), "base": m.variant.base(),
            "model": format!("{} · {}{}", m.variant.label(), m.variant.base(),
                if synthetic { " · synthetic tiny model (random weights: the video is noise)" } else { "" }),
            "width": m.geometry.width, "height": m.geometry.height, "fps": m.fps(),
            "block_frames": 4 * ccfg.block_frames,
            "max_seconds": m.seconds_of(m.max_blocks),
            "cuts": m.cuts, "memory": m.memory, "pictures": m.pictures,
            "max_body_bytes": body_cap(&m),
            "switch": if ccfg.switch_recache { "recache" } else { "condition" },
            "kv_compress": ccfg.tri.as_ref().map(|t| json!({
                "budget_tokens": t.cfg.budget_tokens, "every_frames": t.cfg.every_frames,
                "window_tokens": ccfg.cap_frames * m.tokens_per_frame(),
            })),
            "running": null,
        })),
        next: Mutex::new(1),
        text: TextCache::new(),
    });
    let (tx, rx) = mpsc::channel::<u64>();
    let server = tiny_http::Server::http(&s.addr).map_err(|e| anyhow!("bind {}: {e}", s.addr))?;
    eprintln!("LongLive Studio: http://{}/", s.addr);
    let s = Arc::new(s);
    {
        let (shared, s) = (shared.clone(), s.clone());
        std::thread::Builder::new()
            .name("engine".into())
            .spawn(move || {
                // A panic (GPU out of memory, a driver validation error, a
                // failed assertion) must reach the page.
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    start_engine(&s, shared.clone(), rx)
                }));
                let msg = match run {
                    Ok(Ok(())) => return,
                    Ok(Err(e)) => format!("{e:#}"),
                    Err(p) => format!(
                        "engine crashed: {}",
                        p.downcast_ref::<String>()
                            .map(String::as_str)
                            .or_else(|| p.downcast_ref::<&str>().copied())
                            .unwrap_or("panic")
                    ),
                };
                eprintln!("engine failed: {msg}");
                {
                    let mut info = shared.info.lock().unwrap();
                    info["ready"] = json!(false);
                    info["error"] = json!(msg.clone());
                }
                for j in shared.jobs.lock().unwrap().iter_mut() {
                    if !j.stage.finished() {
                        j.stage = Stage::Failed;
                        j.error = Some(msg.clone());
                    }
                }
            })
            .context("spawn engine")?;
    }

    for mut req in server.incoming_requests() {
        let url = req.url().to_string();
        let (path, query) = url.split_once('?').unwrap_or((&url, ""));
        let method = req.method().clone();
        let cors = cors_for(&req, s.allow_origin.as_deref());
        use tiny_http::Method::{Get, Options, Post};
        match (method, path) {
            (Options, _) => {
                let code = if cors.is_empty() { 403 } else { 204 };
                send(req, tiny_http::Response::empty(code), &cors);
            }
            (Get, "/") | (Get, "/index.html") => {
                let r = tiny_http::Response::from_string(PAGE.replacen(
                    r#"<meta name="longlive-served" content="">"#,
                    r#"<meta name="longlive-served" content="engine">"#,
                    1,
                ))
                .with_header(hdr("Content-Type", "text/html; charset=utf-8"));
                send(req, r, &cors);
            }
            (Get, "/api/info") => {
                let mut info = shared.info.lock().unwrap().clone();
                let jobs = shared.jobs.lock().unwrap();
                info["queued"] = json!(jobs.iter().filter(|j| j.stage == Stage::Queued).count());
                drop(jobs);
                respond_json(req, 200, &info, &cors);
            }
            (Post, "/api/generate") => {
                if !post_allowed(&req, &cors) {
                    respond_json(
                        req,
                        403,
                        &json!({"error": "Requests must be JSON and come from this engine's page or its --allow-origin site."}),
                        &cors,
                    );
                    continue;
                }
                let v = match read_json(&mut req, body_cap(&m)) {
                    Ok(v) => v,
                    Err(e) => {
                        respond_json(req, 400, &json!({"error": e}), &cors);
                        continue;
                    }
                };
                let info = shared.info.lock().unwrap().clone();
                if !info["ready"].as_bool().unwrap_or(false) {
                    let msg = info["error"]
                        .as_str()
                        .map(|e| format!("The engine failed to start: {e}"))
                        .unwrap_or_else(|| {
                            "The engine is still loading the model. Try again in a moment.".into()
                        });
                    respond_json(req, 503, &json!({"error": msg}), &cors);
                    continue;
                }
                let nj = match parse_generate(&v, &m) {
                    Ok(nj) => nj,
                    Err(e) => {
                        respond_json(req, 400, &json!({"error": e}), &cors);
                        continue;
                    }
                };
                let mut jobs = shared.jobs.lock().unwrap();
                if jobs.iter().filter(|j| j.stage == Stage::Queued).count() >= MAX_QUEUE {
                    drop(jobs);
                    respond_json(
                        req,
                        429,
                        &json!({"error": "The engine is busy: two videos are already waiting. Try again when one finishes."}),
                        &cors,
                    );
                    continue;
                }
                let id = {
                    let mut n = shared.next.lock().unwrap();
                    *n += 1;
                    *n - 1
                };
                // Start encoding now, while the job waits for the GPU, in the
                // order the blocks need them (a cut's prefixed prompt first).
                for sh in &nj.shots {
                    if sh.cut {
                        shared
                            .text
                            .request(&cut_text(m.variant.cut_prefix(), &sh.prompt));
                    }
                    shared.text.request(&sh.prompt);
                    for pic in sh.memory.iter().flat_map(ShotMemory::pictures) {
                        shared.text.request(&pic.text);
                    }
                }
                let blocks = nj.shots.iter().map(|s| s.blocks).sum();
                jobs.push(Job {
                    id,
                    seed: nj.seed,
                    prompt_now: nj.shots[0].prompt.clone(),
                    shots: nj.shots,
                    stage: Stage::Queued,
                    blocks,
                    blocks_done: 0,
                    denoise: Vec::new(),
                    decode: Vec::new(),
                    encode_s: 0.0,
                    started: None,
                    first_frame_s: None,
                    total_s: 0.0,
                    width: m.geometry.width,
                    height: m.geometry.height,
                    frames: Vec::new(),
                    bytes: 0,
                    events: Vec::new(),
                    pending: VecDeque::new(),
                    extend_blocks: 0,
                    stop: None,
                    last_seen: Instant::now(),
                    error: None,
                    production: nj.production,
                    ended: false,
                    shots_rev: 0,
                    shots_started: 0,
                    waiting: false,
                    y4m: nj.y4m,
                    y4m_out: None,
                    y4m_error: None,
                });
                while jobs.len() > KEEP_JOBS {
                    match jobs.iter().position(|j| j.stage.finished()) {
                        Some(i) => {
                            jobs.remove(i);
                        }
                        None => break,
                    }
                }
                drop(jobs);
                let _ = tx.send(id);
                respond_json(req, 200, &json!({"id": id, "seed": nj.seed}), &cors);
            }
            (method, p) if p.starts_with("/api/jobs/") => {
                let rest = &p["/api/jobs/".len()..];
                let (id_s, action) = rest.split_once('/').unwrap_or((rest, ""));
                let Ok(id) = id_s.parse::<u64>() else {
                    respond_json(req, 404, &json!({"error": "no such job"}), &cors);
                    continue;
                };
                match (method, action) {
                    (Get, "") => {
                        let st = {
                            let jobs = shared.jobs.lock().unwrap();
                            let queued: Vec<u64> = jobs
                                .iter()
                                .filter(|j| j.stage == Stage::Queued)
                                .map(|j| j.id)
                                .collect();
                            drop(jobs);
                            shared.with(id, |j| {
                                j.last_seen = Instant::now();
                                j.status(queued.iter().position(|q| *q == id))
                            })
                        };
                        match st {
                            Some(v) => respond_json(req, 200, &v, &cors),
                            None => respond_json(req, 404, &json!({"error": "no such job"}), &cors),
                        }
                    }
                    (Get, "frames") => {
                        let from = query
                            .split('&')
                            .find_map(|kv| kv.strip_prefix("from="))
                            .and_then(|v| v.parse::<usize>().ok())
                            .unwrap_or(0);
                        match shared.with(id, |j| {
                            j.last_seen = Instant::now();
                            frames_bundle(j, from)
                        }) {
                            Some(b) => send(
                                req,
                                tiny_http::Response::from_data(b)
                                    .with_header(hdr("Content-Type", "application/octet-stream"))
                                    .with_header(hdr("Cache-Control", "no-store")),
                                &cors,
                            ),
                            None => respond_json(req, 404, &json!({"error": "no such job"}), &cors),
                        }
                    }
                    (Post, act @ ("prompt" | "extend" | "stop" | "shots" | "end")) => {
                        if !post_allowed(&req, &cors) {
                            respond_json(
                                req,
                                403,
                                &json!({"error": "Requests must be JSON and come from this engine's page or its --allow-origin site."}),
                                &cors,
                            );
                            continue;
                        }
                        let cap = if act == "shots" {
                            body_cap(&m)
                        } else {
                            MAX_BODY
                        };
                        let v = match read_json(&mut req, cap) {
                            Ok(v) => v,
                            Err(e) => {
                                respond_json(req, 400, &json!({"error": e}), &cors);
                                continue;
                            }
                        };
                        let r = control(&shared, &m, id, act, &v);
                        match r {
                            Ok(v) => respond_json(req, 200, &v, &cors),
                            Err((code, e)) => respond_json(req, code, &json!({"error": e}), &cors),
                        }
                    }
                    _ => respond_json(req, 404, &json!({"error": "not found"}), &cors),
                }
            }
            _ => respond_json(req, 404, &json!({"error": "not found"}), &cors),
        }
    }
    Ok(())
}

/// `prompt` / `extend` / `stop` on a job; `shots` / `end` on a production.
fn control(
    shared: &Shared,
    m: &Model,
    id: u64,
    act: &str,
    v: &Value,
) -> Result<Value, (u16, String)> {
    let switch = if act == "prompt" {
        let prompt = check_prompt(v.get("prompt").and_then(Value::as_str).unwrap_or(""))
            .map_err(|e| (400, e))?;
        let cut = v.get("cut").and_then(Value::as_bool).unwrap_or(false) && m.cuts;
        Some(Switch { prompt, cut })
    } else {
        None
    };
    let extend = if act == "extend" {
        let s = seconds_field(v, "seconds")
            .map_err(|e| (400, e))?
            .unwrap_or(10.0);
        m.blocks_for(s)
    } else {
        0
    };
    if act == "shots" {
        return add_shots(shared, m, id, v);
    }
    shared
        .with(id, |j| {
            if j.stage.finished() {
                return Err((409, format!("This video has already {}.", match j.stage {
                    Stage::Done => "finished",
                    Stage::Stopped => "stopped",
                    _ => "failed",
                })));
            }
            j.last_seen = Instant::now();
            if j.production && matches!(act, "prompt" | "extend") {
                return Err((409, "A production takes its shots from `/shots`.".into()));
            }
            match act {
                "end" => {
                    if !j.production {
                        return Err((409, "Only a production waits for its end.".into()));
                    }
                    j.ended = true;
                    Ok(json!({"ok": true}))
                }
                "stop" => {
                    j.stop = Some("stopped from the page".into());
                    if j.stage == Stage::Queued {
                        j.stage = Stage::Stopped;
                    }
                    Ok(json!({"ok": true}))
                }
                "extend" => {
                    let planned = j.blocks + j.extend_blocks;
                    let add = extend.min(m.max_blocks.saturating_sub(planned));
                    if add == 0 {
                        return Err((400, format!(
                            "This engine stops at {:.0} s of video.",
                            m.seconds_of(m.max_blocks)
                        )));
                    }
                    j.extend_blocks += add;
                    Ok(json!({"ok": true, "blocks": planned + add, "seconds": m.seconds_of(planned + add)}))
                }
                _ => {
                    let sw = switch.clone().expect("parsed above");
                    if j.pending.len() >= MAX_PENDING {
                        return Err((429, "Four switches are already waiting for the next blocks.".into()));
                    }
                    // The cut's prefixed prompt first: its first block needs it.
                    if sw.cut {
                        shared.text.request(&cut_text(m.variant.cut_prefix(), &sw.prompt));
                    }
                    shared.text.request(&sw.prompt);
                    j.pending.push_back(sw);
                    Ok(json!({"ok": true, "pending": j.pending.len()}))
                }
            }
        })
        .unwrap_or_else(|| Err((404, "no such job".into())))
}

/// `POST /api/jobs/<id>/shots` `{shots: [...], from?: k}`: append shots to a
/// production, or replace its shots from `k` on (none of them started).
fn add_shots(shared: &Shared, m: &Model, id: u64, v: &Value) -> Result<Value, (u16, String)> {
    let raw = match v.get("shots") {
        Some(Value::Array(a)) => a.clone(),
        _ => return Err((400, "Send a list of `shots`.".into())),
    };
    if raw.len() > MAX_SHOTS_PER_POST {
        return Err((
            400,
            format!("At most {MAX_SHOTS_PER_POST} shots a request."),
        ));
    }
    let from = match v.get("from") {
        None | Some(Value::Null) => None,
        Some(f) => Some(
            f.as_u64()
                .ok_or_else(|| (400, "`from` is a shot number.".to_string()))? as usize,
        ),
    };
    let prefix = m.variant.cut_prefix();
    shared
        .with(id, |j| {
            if !j.production {
                return Err((409, "Only a production takes shots.".into()));
            }
            if j.stage.finished() {
                return Err((409, "This production has finished.".into()));
            }
            if j.ended {
                return Err((409, "This production has ended.".into()));
            }
            j.last_seen = Instant::now();
            let keep = from.unwrap_or(j.shots.len());
            if keep > j.shots.len() {
                return Err((400, format!("There are only {} shots.", j.shots.len())));
            }
            if keep < j.shots_started {
                return Err((
                    409,
                    format!(
                        "Shot {} has started; only shots from {} on can change.",
                        keep + 1,
                        j.shots_started + 1
                    ),
                ));
            }
            let shots = parse_shots(&raw, keep, 5.0, m, &j.shots[..keep]).map_err(|e| (400, e))?;
            if keep + shots.len() > MAX_PRODUCTION_SHOTS {
                return Err((400, format!("A production holds at most {MAX_PRODUCTION_SHOTS} shots.")));
            }
            let total: usize = j.shots[..keep]
                .iter()
                .chain(shots.iter())
                .map(|s| s.blocks)
                .sum();
            if total > m.max_production_blocks {
                return Err((
                    400,
                    format!(
                        "That makes {:.0} s of video; this engine stops a production at {:.0} s.",
                        m.seconds_of(total),
                        m.seconds_of(m.max_production_blocks)
                    ),
                ));
            }
            for sh in &shots {
                if sh.cut {
                    shared.text.request(&cut_text(prefix, &sh.prompt));
                }
                shared.text.request(&sh.prompt);
                for pic in sh.memory.iter().flat_map(ShotMemory::pictures) {
                    shared.text.request(&pic.text);
                }
            }
            j.shots.truncate(keep);
            j.shots.extend(shots);
            j.shots_rev += 1;
            j.blocks = total.max(j.blocks_done);
            Ok(json!({"ok": true, "first": keep, "shots": j.shots.len(), "seconds": m.seconds_of(total)}))
        })
        .unwrap_or_else(|| Err((404, "no such job".into())))
}

use std::io::Read as _;

#[cfg(test)]
mod tests {
    use super::*;

    fn model(v: Variant) -> Model {
        Model::new(&Settings {
            addr: String::new(),
            variant: v,
            weights: Weights::Synthetic,
            decoder: Default::default(),
            quant: WeightQuant::default(),
            attn8: Default::default(),
            kv_compress: None,
            kv_budget: None,
            width: None,
            height: None,
            max_seconds: 60.0,
            max_production_seconds: 600.0,
            ffn_chunk: usize::MAX,
            gallery: None,
            allow_origin: None,
            out_dir: None,
        })
        .unwrap()
    }

    /// The page decides "served by the engine" from this marker, which the
    /// GET / handler fills in.
    #[test]
    fn page_has_the_served_marker() {
        assert_eq!(
            PAGE.matches(r#"<meta name="longlive-served" content="">"#)
                .count(),
            1
        );
    }

    #[test]
    fn one_prompt_or_a_story() {
        let m = model(Variant::Longlive);
        let j = parse_generate(&json!({"prompt": " a fox ", "seconds": 9, "seed": 3}), &m).unwrap();
        // LongLive 1.0: 12 video frames a block at 16 fps.
        assert_eq!(
            j.shots,
            vec![ShotReq {
                prompt: "a fox".into(),
                blocks: 12,
                cut: false,
                recall: None,
                memory: None,
            }]
        );
        assert_eq!(j.seed, 3);
        // Wan 2.1 variants have no cuts: a story's shots are switches.
        let j = parse_generate(
            &json!({"shots": [{"prompt": "a"}, {"prompt": "b", "seconds": 3}]}),
            &m,
        )
        .unwrap();
        assert_eq!(
            j.shots
                .iter()
                .map(|s| (s.blocks, s.cut))
                .collect::<Vec<_>>(),
            vec![(7, false), (4, false)]
        );
        let m2 = model(Variant::Longlive2);
        let j = parse_generate(
            &json!({"shots": [{"prompt": "a"}, {"prompt": "b"}, {"prompt": "c", "cut": false}, {"prompt": "d", "recall": 0}]}),
            &m2,
        )
        .unwrap();
        assert_eq!(
            j.shots
                .iter()
                .map(|s| (s.cut, s.recall))
                .collect::<Vec<_>>(),
            vec![(false, None), (true, None), (false, None), (true, Some(0))]
        );
    }

    #[test]
    fn refusals() {
        let m = model(Variant::Longlive);
        assert!(parse_generate(&json!({"prompt": "  "}), &m).is_err());
        assert!(
            parse_generate(&json!({"prompt": "a", "seconds": 600}), &m)
                .unwrap_err()
                .contains("stops at")
        );
        assert!(parse_generate(&json!({"prompt": "a", "seconds": -1}), &m).is_err());
        let two = |second: Value| json!({"shots": [{"prompt": "a"}, second]});
        assert!(
            parse_generate(&two(json!({"prompt": "b", "recall": 0})), &m)
                .unwrap_err()
                .contains("memory")
        );
        let m2 = model(Variant::Longlive2);
        assert!(parse_generate(&two(json!({"prompt": "b", "recall": 0})), &m2).is_ok());
        assert!(parse_generate(&two(json!({"prompt": "b", "recall": 1})), &m2).is_err());
        assert!(
            parse_generate(&two(json!({"prompt": "b", "recall": 0, "cut": false})), &m2)
                .unwrap_err()
                .contains("cut")
        );
        assert!(parse_generate(&json!({"shots": []}), &m).is_err());
        assert!(parse_generate(&json!({"prompt": "x".repeat(MAX_PROMPT + 1)}), &m).is_err());
    }

    #[test]
    fn text_cache_waits_for_its_thread() {
        let c = Arc::new(TextCache::new());
        let (tx, rx) = mpsc::channel::<String>();
        *c.tx.lock().unwrap() = Some(tx);
        let c2 = c.clone();
        let h = std::thread::spawn(move || {
            for t in rx {
                c2.put(t.clone(), Ok(Arc::new(vec![t.len() as f32])));
            }
        });
        assert!(!c.ready("abc"));
        assert_eq!(*c.wait("abc").unwrap(), vec![3.0]);
        assert!(c.ready("abc"));
        *c.tx.lock().unwrap() = None;
        h.join().unwrap();
    }

    #[test]
    fn production_shots_number_from_their_place() {
        let m = model(Variant::Longlive2);
        let sh = parse_shots(
            &[
                json!({"prompt": "b", "seconds": 2}),
                json!({"prompt": "c", "recall": 0}),
            ],
            1,
            5.0,
            &m,
            &[],
        )
        .unwrap();
        assert!(sh[0].cut && sh[1].cut);
        assert_eq!(sh[1].recall, Some(0));
        // Shot 3 may recall shots 1 and 2, not itself.
        assert!(parse_shots(&[json!({"prompt": "c", "recall": 2})], 2, 5.0, &m, &[]).is_err());
        let blocks = [sh[0].blocks, sh[1].blocks];
        assert_eq!(shot_at(&sh, 0), Some(0));
        assert_eq!(shot_at(&sh, blocks[0]), Some(1));
        assert_eq!(shot_at(&sh, blocks[0] + blocks[1]), None);
        // A production is not held to `--max-seconds`.
        let v = json!({"production": true, "shots": [{"prompt": "a", "seconds": 300}]});
        assert!(parse_generate(&v, &m).unwrap().production);
        assert!(parse_generate(&json!({"prompt": "a", "seconds": 300}), &m).is_err());
    }

    #[test]
    fn frames_come_in_bounded_bundles() {
        let mut j = Job {
            id: 1,
            seed: 0,
            shots: vec![],
            stage: Stage::Streaming,
            blocks: 1,
            blocks_done: 0,
            denoise: vec![],
            decode: vec![],
            encode_s: 0.0,
            started: None,
            first_frame_s: None,
            total_s: 0.0,
            width: 1,
            height: 1,
            frames: (0..100u8).map(|i| vec![i; i as usize + 1]).collect(),
            bytes: 0,
            events: vec![],
            pending: VecDeque::new(),
            extend_blocks: 0,
            stop: None,
            last_seen: Instant::now(),
            error: None,
            prompt_now: String::new(),
            production: false,
            ended: false,
            shots_rev: 0,
            shots_started: 0,
            waiting: false,
            y4m: None,
            y4m_out: None,
            y4m_error: None,
        };
        let b = frames_bundle(&j, 90);
        assert_eq!(u32::from_le_bytes(b[..4].try_into().unwrap()), 10);
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), 91);
        assert_eq!(
            u32::from_le_bytes(frames_bundle(&j, 0)[..4].try_into().unwrap()),
            FRAMES_PER_FETCH as u32
        );
        j.frames.clear();
        assert_eq!(frames_bundle(&j, 5), 0u32.to_le_bytes());
    }
}
