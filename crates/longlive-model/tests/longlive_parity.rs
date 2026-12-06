//! LongLive's cache policies against a transcription of its token buffer
//! (scripts/reference/make_longlive_fixture.py) on the tiny Wan DiT:
//! LongLive 1.0's prompt switch with recache and sink protection, its
//! Infinity-RoPE variant, LongLive 2.0's multi-shot pins with a per-shot
//! RoPE offset and a one-frame first block, and per-frame timesteps (the
//! I2V first frame at t = 0). The Rust side drives the slot ring
//! ([`KvCache`]); the reference rolls a token buffer: the same keys must
//! sit in the cache at every forward.

use longlive_core::{
    Backend,
    config::WanConfig,
    rope::{rope_table, rope_table_at},
    weights::{SafetensorsDir, WeightSource},
};
use longlive_cpu::Cpu;
use longlive_model::{
    WanDit,
    causal::{CausalConfig, KvCache, Memory},
};

const H: usize = 8;
const W: usize = 12;

fn run(scenario: &str, cap: usize, sink: usize, memory: Memory) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/longlive_tiny.safetensors");
    let src = SafetensorsDir::open(&path).unwrap();
    let cfg = WanConfig::tiny();
    let be = Cpu;
    let dit = WanDit::load(&be, cfg.clone(), &src).unwrap();
    let prompts = ["a", "b"].map(|p| {
        let ctx = src.get(&format!("input.context.{p}"), &[8, 16]).unwrap();
        dit.prepare_prompt(&be, &ctx)
    });
    let ccfg = CausalConfig {
        block_frames: 1,
        cap_frames: cap,
        sink_frames: sink,
        timesteps: vec![],
        half_kv: false,
        memory,
        ..CausalConfig::self_forcing()
    };
    let (gh, gw) = (H / cfg.patch, W / cfg.patch);
    let tpf = gh * gw;
    let mut cache = KvCache::new(&be, cfg.layers, cfg.heads, cfg.head_dim, tpf, &ccfg).unwrap();
    if memory == Memory::Relative {
        let t = rope_table(&cfg, (cap, gh, gw), 0);
        cache.set_relative_bank(t.cos, t.sin);
    }
    let mut worst = 0f32;
    let mut forwards = 0;
    for k in 0.. {
        let p = format!("{scenario}.{k}");
        let Ok(meta) = src.get(&format!("{p}.meta"), &[7]) else {
            break;
        };
        let [kind, start, frames, prompt, t0, tf0, trest] = meta[..] else {
            unreachable!()
        };
        let (kind, start, nf) = (kind as u32, start as usize, frames as usize);
        match kind {
            0 => cache.begin_block(&be, start, nf).unwrap(),
            1 => cache.begin_recache(&be, start, nf).unwrap(),
            2 => {
                cache.pin(start, nf);
                continue;
            }
            3 => {
                cache.reset();
                continue;
            }
            _ => unreachable!(),
        }
        let rope = match memory {
            Memory::Relative => rope_table(&cfg, (nf, gh, gw), cache.query_frame(start)),
            _ => rope_table_at(&cfg, (nf, gh, gw), t0 as f64),
        };
        let (cos, sin) = (be.upload_table(&rope.cos), be.upload_table(&rope.sin));
        let mut ts = vec![trest; nf];
        ts[0] = tf0;
        let mods = if tf0 == trest {
            dit.step_mods(&be, tf0)
        } else {
            dit.step_mods_frames(&be, &ts, tpf)
        };
        let x = src.get(&format!("{p}.x"), &[4, nf, H, W]).unwrap();
        let want = src.get(&format!("{p}.v"), &[4, nf, H, W]).unwrap();
        let ws = dit.workspace(
            &be,
            (nf, H, W),
            usize::MAX,
            Some(longlive_model::Attention::Dense),
        );
        let out = be.alloc(want.len());
        dit.forward_causal(
            &be,
            &ws,
            &be.upload(&x),
            &mods,
            &prompts[prompt as usize],
            &out,
            (&cos, &sin),
            &cache,
        );
        let got = be.download(&out);
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = got
            .iter()
            .zip(&want)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
            / scale;
        eprintln!(
            "{p}: kind {kind} frames {start}+{nf} t {tf0}/{trest} cached {:?}: rel {err:e}",
            cache.cached_frames()
        );
        worst = worst.max(err);
        forwards += 1;
    }
    assert!(forwards > 0, "no {scenario} cases in the fixture");
    assert!(
        worst < 1e-4,
        "{scenario} differs from the reference: rel {worst:e}"
    );
}

/// LongLive 1.0 interactive: a switch after block 1 (recache from frame 0,
/// the sink rewritten) and after block 5 (the last 4 frames, sink kept).
#[test]
fn prompt_switch_recache_matches_reference() {
    run("switch", 4, 1, Memory::Window);
}

/// LongLive 1.0's Infinity-RoPE: keys rotated at their rank in the cache.
#[test]
fn infinity_rope_matches_reference() {
    run("infinity", 4, 1, Memory::Relative);
}

/// LongLive 2.0: a one-frame first block, scene cuts pinning a shot sink
/// that floats until it reaches the front, φ = 1.5 per shot.
#[test]
fn multi_shot_pins_match_reference() {
    run("shots", 6, 2, Memory::Window);
}

/// Per-frame timesteps: the first block's frame 0 at t = 0.
#[test]
fn per_frame_timesteps_match_reference() {
    run("i2v", 6, 2, Memory::Window);
}

/// Agentic LongLive's memory: the cache reset, two memory blocks written
/// clean at frames 0 and 2, then a cut shot after them at φ with its first
/// chunk pinned.
#[test]
fn memory_prefill_matches_reference() {
    run("memory", 6, 2, Memory::Window);
}
