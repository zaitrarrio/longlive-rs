//! Agentic LongLive's memory at the K/V level (`agentic_longlive/backends/
//! longlive.py`: `_Engine.write_block` / `load_blocks`, `MemoryChain`,
//! `LongLiveBackend._route` / `generate`), for memory pictures given as
//! clean latent blocks with their captions.
//!
//! * `G` is written at frame 0 under its caption and stays the global sink.
//!   Every `M` is written once, one block after the newest `M` of a lower
//!   watermark on a reference clock, attending to `G` and the two newest of
//!   those, so its K/V carry the memory history; at most 4 are kept;
//!   refinements of one watermark replace each other. The chain restarts
//!   (G rewritten, every M forgotten) when `G` changes or when the clock
//!   would pass `max_frames` (the RoPE table, [`ROPE_FRAMES`]).
//! * A shot starts from `[G, M_{i-2}, M_{i-1}]` ([`ShotRoute::Continue`]),
//!   `[G, M_loc]` with `M_loc` rewritten at frame `F` attending to `G` alone
//!   ([`ShotRoute::Recall`]) or `[G]` ([`ShotRoute::NewPlace`]), loaded into
//!   an emptied cache; the video starts one block after the newest memory
//!   block on the clock, its first block at the RoPE gap φ, pinned as the
//!   shot sink ([`CausalRollout::load_blocks`]). Video K/V never cross
//!   shots.
//!
//! Held to a PyTorch transcription (`scripts/reference/
//! make_agentic_memory_fixture.py`, `tests/agentic_memory.rs`). Unlike
//! [`CausalRollout::prefill`] (blocks re-derived at consecutive positions,
//! each attending to all before it), positions and contexts here are the
//! release's.

use crate::{
    causal::{CausalRollout, KvBlock},
    dit::Prompt,
};
use longlive_core::{Backend, Error, Result};
use std::sync::Arc;

/// Rows of the Wan DiT's RoPE table (`rope_params(1024, …)`): the
/// release's `max_frames` for the chain's clock.
pub const ROPE_FRAMES: usize = 1024;

/// Memory blocks the chain keeps (the release's `keep`).
pub const KEEP: usize = 4;

/// The release's `recall_prefill_cap`: `[G, M_loc]` recall writes it keeps
/// prefilled under the current `G` (on a spare GPU, ~2.6 GB each on the
/// 5B). [`MemoryChain::with_recall_cap`]; the default keeps none (a recall
/// is then one forward; the K/V are the same either way).
pub const RECALL_CAP: usize = 8;

/// One memory picture: a clean latent block and its text.
pub struct MemoryPicture<B: Backend> {
    /// Identity: the same key is the same picture (the release keys on the
    /// image path and its mtime).
    pub key: String,
    /// The last revealed prompt index it was drawn from (`G`: unused).
    pub watermark: i64,
    /// `[C, block_frames, h, w]`, normalised (the picture held still and
    /// VAE-encoded into one block).
    pub latent: Arc<[f32]>,
    /// Its caption (`G`) or the revealed prompt it was drawn from (`M`),
    /// encoded.
    pub prompt: Arc<Prompt<B>>,
}

impl<B: Backend> Clone for MemoryPicture<B> {
    fn clone(&self) -> Self {
        Self {
            key: self.key.clone(),
            watermark: self.watermark,
            latent: self.latent.clone(),
            prompt: self.prompt.clone(),
        }
    }
}

/// How a shot starts (`LongLiveBackend._route`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShotRoute {
    /// `[G, M…]`: the chain's blocks for the given Ms (keep).
    Continue,
    /// `[G]` (drop): a place not seen before.
    NewPlace,
    /// `[G, M_loc]`: the `i`-th picture of [`MemoryChain::bank`] rewritten
    /// at frame `F` after `G`.
    Recall(usize),
    /// A new `G`: the chain restarts even if the key did not change, then
    /// as `Continue`.
    NewG,
}

/// What [`MemoryChain::build`] wrote and returns.
pub struct ChainBuild<B: Backend> {
    /// `[G, M…]` for the Ms asked for, in order.
    pub blocks: Vec<Arc<KvBlock<B>>>,
    /// The frame right after the newest M (after G without Ms).
    pub video_start: usize,
    pub restart: bool,
    /// Watermarks of the Ms written by this call.
    pub written: Vec<i64>,
    /// Clock positions of the kept Ms, oldest first.
    pub positions: Vec<usize>,
}

/// How a shot was started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShotStart {
    /// The chain restarted.
    pub restart: bool,
    /// Watermarks of the Ms written for this shot.
    pub written: Vec<i64>,
    /// Clock positions of the kept Ms, oldest first.
    pub positions: Vec<usize>,
    /// Memory blocks loaded.
    pub blocks: usize,
    /// The shot's first latent frame on the clock.
    pub video_start: usize,
}

struct Entry<B: Backend> {
    key: String,
    watermark: i64,
    pos: usize,
    kv: Arc<KvBlock<B>>,
}

/// The release's `MemoryChain`, plus the recall bank of `_route`.
pub struct MemoryChain<B: Backend> {
    frames: usize,
    max_frames: usize,
    keep: usize,
    g_key: Option<String>,
    g_kv: Option<Arc<KvBlock<B>>>,
    entries: Vec<Entry<B>>,
    restarts: usize,
    /// Every M given to [`Self::build`], first seen first.
    bank: Vec<MemoryPicture<B>>,
    /// `[G, M_loc]` writes of recalled Ms under `recall_g`, oldest first.
    recall: Vec<(String, Arc<KvBlock<B>>)>,
    recall_g: Option<String>,
    recall_cap: usize,
}

impl<B: Backend> MemoryChain<B> {
    /// `frames_per_block`: the rollout's `block_frames`; `max_frames`: the
    /// clock's end ([`ROPE_FRAMES`] for the Wan DiT).
    pub fn new(frames_per_block: usize, max_frames: usize) -> Self {
        Self {
            frames: frames_per_block,
            max_frames,
            keep: KEEP,
            g_key: None,
            g_kv: None,
            entries: Vec::new(),
            restarts: 0,
            bank: Vec::new(),
            recall: Vec::new(),
            recall_g: None,
            recall_cap: 0,
        }
    }

    /// Keep up to `cap` recall writes (the newest) under the current `G`
    /// instead of rewriting a recalled M on every recall ([`RECALL_CAP`] is
    /// the release's); each costs a block's K/V of memory.
    pub fn with_recall_cap(mut self, cap: usize) -> Self {
        self.recall_cap = cap;
        let drop = self.recall.len().saturating_sub(cap);
        self.recall.drain(..drop);
        self
    }

    /// The release's `video_frames` for the clock check: a shot of
    /// `blocks_per_shot` blocks and the gap φ (`int(phi)`).
    pub fn shot_frames(blocks_per_shot: usize, block_frames: usize, phi: f32) -> usize {
        blocks_per_shot * block_frames + phi.max(0.0) as usize
    }

    /// Every M picture seen, first seen first ([`ShotRoute::Recall`]'s index).
    pub fn bank(&self) -> &[MemoryPicture<B>] {
        &self.bank
    }

    /// Times the chain (re)started.
    pub fn restarts(&self) -> usize {
        self.restarts
    }

    /// Clock positions of the kept Ms, oldest first.
    pub fn positions(&self) -> Vec<usize> {
        self.entries.iter().map(|e| e.pos).collect()
    }

    /// `MemoryChain.build`: write what is new of `g` and `ms` (oldest first)
    /// with `rollout`'s DiT and return `[G, M…]`. `video_frames` is the
    /// coming shot's length for the clock check
    /// ([`Self::shot_frames`]); `force_restart` restarts as a new `G` does.
    /// Leaves memory scratch in the rollout's cache.
    pub fn build(
        &mut self,
        be: &B,
        rollout: &mut CausalRollout<'_, B>,
        g: Option<&MemoryPicture<B>>,
        ms: &[MemoryPicture<B>],
        video_frames: usize,
        force_restart: bool,
    ) -> Result<ChainBuild<B>> {
        let f = self.frames;
        if rollout.config().block_frames != f {
            return Err(Error::Geometry(format!(
                "a chain of {f}-frame blocks on a rollout of {}-frame blocks",
                rollout.config().block_frames
            )));
        }
        for m in ms {
            if !self.bank.iter().any(|b| b.key == m.key) {
                self.bank.push(m.clone());
            }
        }
        let g_key = g.map(|g| g.key.clone());
        let mut restart =
            force_restart || g_key != self.g_key || (self.g_kv.is_none() && g.is_some());
        let last = self.entries.iter().map(|e| e.pos).max().unwrap_or(0);
        if last + (ms.len() + 1) * f + video_frames > self.max_frames {
            restart = true;
        }
        if restart {
            self.entries.clear();
            self.g_key = g_key;
            self.g_kv = None;
            self.restarts += 1;
            if let Some(g) = g {
                self.g_kv = Some(Arc::new(rollout.write_block(
                    be,
                    &g.latent,
                    &g.prompt,
                    0,
                    &[],
                )?));
            }
        }
        let base: Vec<Arc<KvBlock<B>>> = self.g_kv.iter().cloned().collect();
        let mut blocks = base.clone();
        let mut written = Vec::new();
        let mut newest_pos = None;
        for m in ms {
            let i = match self.entries.iter().position(|e| e.key == m.key) {
                Some(i) => i,
                None => {
                    let kept: Vec<usize> = (0..self.entries.len())
                        .filter(|&i| self.entries[i].watermark < m.watermark)
                        .collect();
                    let pos = match kept.last() {
                        Some(&i) => self.entries[i].pos + f,
                        None if !base.is_empty() => f,
                        None => 0,
                    };
                    let mut context: Vec<&KvBlock<B>> = base.iter().map(|b| &**b).collect();
                    context.extend(
                        kept[kept.len().saturating_sub(2)..]
                            .iter()
                            .map(|&i| &*self.entries[i].kv),
                    );
                    let kv = rollout.write_block(be, &m.latent, &m.prompt, pos, &context)?;
                    let mut entries: Vec<Entry<B>> = std::mem::take(&mut self.entries)
                        .into_iter()
                        .filter(|e| e.watermark < m.watermark)
                        .collect();
                    entries.push(Entry {
                        key: m.key.clone(),
                        watermark: m.watermark,
                        pos,
                        kv: Arc::new(kv),
                    });
                    let drop = entries.len().saturating_sub(self.keep);
                    entries.drain(..drop);
                    self.entries = entries;
                    written.push(m.watermark);
                    self.entries.len() - 1
                }
            };
            blocks.push(self.entries[i].kv.clone());
            newest_pos = Some(self.entries[i].pos);
        }
        let video_start = match newest_pos {
            Some(p) => p + f,
            None if !base.is_empty() => f,
            None => 0,
        };
        Ok(ChainBuild {
            blocks,
            video_start,
            restart,
            written,
            positions: self.positions(),
        })
    }

    /// One shot's start: [`Self::build`] with `g` and the newest `ms`
    /// (writing what is new, whatever the route, so later Ms carry the
    /// history), then the route's blocks loaded into `rollout`
    /// ([`CausalRollout::load_blocks`]). Generate the shot with
    /// [`CausalRollout::next_block_with`]: its first block runs at the gap
    /// φ and is pinned; give it [`crate::script::SCENE_CUT_PREFIX`] + the
    /// prompt from the second shot on. With no `G` and nothing to load the
    /// shot starts fresh at frame 0.
    pub fn start_shot(
        &mut self,
        be: &B,
        rollout: &mut CausalRollout<'_, B>,
        route: ShotRoute,
        g: Option<&MemoryPicture<B>>,
        ms: &[MemoryPicture<B>],
        video_frames: usize,
    ) -> Result<ShotStart> {
        let built = self.build(be, rollout, g, ms, video_frames, route == ShotRoute::NewG)?;
        let f = self.frames;
        let g_kv: Vec<Arc<KvBlock<B>>> = self.g_kv.iter().cloned().collect();
        let (blocks, video_start) = match route {
            ShotRoute::Continue | ShotRoute::NewG => (built.blocks, built.video_start),
            ShotRoute::NewPlace => {
                let start = if g_kv.is_empty() { 0 } else { f };
                (g_kv, start)
            }
            ShotRoute::Recall(i) => {
                let pic = self.bank.get(i).cloned().ok_or_else(|| {
                    Error::Geometry(format!(
                        "recall of memory picture {i}, the bank holds {}",
                        self.bank.len()
                    ))
                })?;
                let kv = self.recalled(be, rollout, &pic, &g_kv)?;
                let start = if g_kv.is_empty() { f } else { 2 * f };
                let mut blocks = g_kv;
                blocks.push(kv);
                (blocks, start)
            }
        };
        let refs: Vec<&KvBlock<B>> = blocks.iter().map(|b| &**b).collect();
        rollout.load_blocks(be, &refs, video_start)?;
        Ok(ShotStart {
            restart: built.restart,
            written: built.written,
            positions: built.positions,
            blocks: blocks.len(),
            video_start,
        })
    }

    /// `M_loc` written at frame `F` after `G` (at 0 without one), reused
    /// while `G` is the same picture.
    fn recalled(
        &mut self,
        be: &B,
        rollout: &mut CausalRollout<'_, B>,
        pic: &MemoryPicture<B>,
        g_kv: &[Arc<KvBlock<B>>],
    ) -> Result<Arc<KvBlock<B>>> {
        if self.recall_g != self.g_key {
            self.recall.clear();
            self.recall_g = self.g_key.clone();
        }
        if let Some((_, kv)) = self.recall.iter().find(|(k, _)| *k == pic.key) {
            return Ok(kv.clone());
        }
        let context: Vec<&KvBlock<B>> = g_kv.iter().map(|b| &**b).collect();
        let pos = if g_kv.is_empty() { 0 } else { self.frames };
        let kv = Arc::new(rollout.write_block(be, &pic.latent, &pic.prompt, pos, &context)?);
        self.recall.push((pic.key.clone(), kv.clone()));
        let drop = self.recall.len().saturating_sub(self.recall_cap);
        self.recall.drain(..drop);
        Ok(kv)
    }
}
