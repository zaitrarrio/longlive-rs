//! The CPU backend's 4-bit K/V cache ops (`kv4_store` / `kv4_load`, the
//! reference every GPU kernel is checked against) on one cache block of the
//! release transcription (scripts/reference/make_nvfp4_release_fixture.py):
//! the release quantizes the block as `(tokens · heads, head_dim)` rows with
//! one maximum and decodes `(e2m1 · scale) · (amax · f32(1/1536))` to bf16;
//! the cache's `[heads, rows, head_dim]` layout must give the same values.
//! And the whole cache (`CausalConfig::kv_quant`) against a transcription of
//! the release's quantized token buffer on the tiny Wan DiT
//! (scripts/reference/make_kv4_rollout_fixture.py): shot cuts with pins, the
//! roll, three passes per block.

use longlive_core::{
    Backend,
    config::WanConfig,
    quant::kv4_words,
    rope::rope_table_at,
    weights::{SafetensorsDir, WeightSource},
};
use longlive_cpu::Cpu;
use longlive_model::{
    Attention, WanDit,
    causal::{CausalConfig, KvCache},
};

#[test]
fn cpu_kv4_ops_match_the_release_block() {
    let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../longlive-core/tests/fixtures/nvfp4_release/fixture.safetensors");
    let f = SafetensorsDir::open(&d).unwrap();
    let kv = f.get("kv", &[12, 64]).unwrap();
    let want = f.get("kv.deq", &[768]).unwrap();
    let (tokens, heads, hd) = (3, 4, 64);
    // Release rows are token-major (token · heads + head); the cache is head-major.
    let head_major = |v: &[f32]| -> Vec<f32> {
        let mut out = vec![0f32; v.len()];
        for t in 0..tokens {
            for h in 0..heads {
                out[(h * tokens + t) * hd..][..hd]
                    .copy_from_slice(&v[(t * heads + h) * hd..][..hd]);
            }
        }
        out
    };
    let cpu = Cpu;
    let src = cpu.upload(&head_major(&kv));
    let stride = 5;
    let q = cpu.alloc_words(kv4_words(heads, stride, hd));
    // The block written at cache rows 2..5, in two runs sharing its maximum.
    cpu.kv4_store(&src, tokens, (0, tokens), 0, 1, heads, hd, &q, 2, stride);
    cpu.kv4_store(&src, tokens, (0, tokens), 1, 2, heads, hd, &q, 3, stride);
    let out = cpu.alloc(heads * tokens * hd);
    cpu.kv4_load(&q, heads, hd, stride, 2, tokens, &out, 0, tokens);
    let got = cpu.download(&out);
    let want = head_major(&want);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got), bits(&want));
}

#[test]
fn kv4_cache_matches_the_release_token_buffer() {
    const H: usize = 4;
    const W: usize = 8;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/longlive_kv4_tiny.safetensors");
    let src = SafetensorsDir::open(&path).unwrap();
    let cfg = WanConfig {
        head_dim: 64,
        ..WanConfig::tiny()
    };
    let be = Cpu;
    let dit = WanDit::load(&be, cfg.clone(), &src).unwrap();
    let prompts = ["a", "b"].map(|p| {
        let ctx = src.get(&format!("input.context.{p}"), &[8, 16]).unwrap();
        dit.prepare_prompt(&be, &ctx)
    });
    let ccfg = CausalConfig {
        block_frames: 2,
        cap_frames: 6,
        sink_frames: 2,
        kv_quant: true,
        ..CausalConfig::longlive2()
    };
    let (gh, gw) = (H / cfg.patch, W / cfg.patch);
    let tpf = gh * gw;
    let mut cache = KvCache::new(&be, cfg.layers, cfg.heads, cfg.head_dim, tpf, &ccfg).unwrap();
    let (mut worst, mut forwards) = (0f32, 0);
    for k in 0.. {
        let p = format!("kv4.{k}");
        let Ok(meta) = src.get(&format!("{p}.meta"), &[7]) else {
            break;
        };
        let [kind, start, frames, prompt, t0, t, _] = meta[..] else {
            unreachable!()
        };
        let (start, nf) = (start as usize, frames as usize);
        match kind as u32 {
            0 => cache.begin_block(&be, start, nf).unwrap(),
            2 => {
                cache.pin(start, nf);
                continue;
            }
            _ => unreachable!(),
        }
        let rope = rope_table_at(&cfg, (nf, gh, gw), t0 as f64);
        let (cos, sin) = (be.upload_table(&rope.cos), be.upload_table(&rope.sin));
        let mods = dit.step_mods(&be, t);
        let x = src.get(&format!("{p}.x"), &[4, nf, H, W]).unwrap();
        let want = src.get(&format!("{p}.v"), &[4, nf, H, W]).unwrap();
        let ws = dit.workspace(&be, (nf, H, W), usize::MAX, Some(Attention::Dense));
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
            "{p}: frames {start}+{nf} t {t} cached {:?}: rel {err:e}",
            cache.cached_frames()
        );
        worst = worst.max(err);
        forwards += 1;
    }
    assert_eq!(forwards, 18);
    assert!(
        worst < 1e-4,
        "the 4-bit cache differs from the release's: rel {worst:e}"
    );
}
