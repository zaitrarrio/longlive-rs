//! Agentic LongLive's memory chain at the K/V level against a PyTorch
//! transcription (scripts/reference/make_agentic_memory_fixture.py) on the
//! tiny Wan DiT of longlive_parity.rs: `write_block` alone, then a session
//! of `MemoryChain.build` calls and shots started from `[G, M…]`, a recall
//! `[G, M_loc]`, a new place `[G]`, a new `G` and a clock restart, each shot
//! generated block by block through UniPC from the fixture's noise.

use longlive_core::{
    Backend,
    config::WanConfig,
    rng::Noise,
    weights::{SafetensorsDir, WeightSource},
};
use longlive_cpu::Cpu;
use longlive_model::{
    CausalConfig, CausalRollout, WanDit,
    causal::BlockInput,
    dit::Prompt,
    memory_chain::{MemoryChain, MemoryPicture, RECALL_CAP, ShotRoute},
};
use std::{path::Path, sync::Arc};

const H: usize = 8;
const W: usize = 12;
const C: usize = 4;
const FB: usize = 2;
const PHI: f32 = 2.0;
const BLOCKS_PER_SHOT: usize = 3;
const MAX_FRAMES: usize = 22;

fn fixtures() -> (SafetensorsDir, SafetensorsDir) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    (
        SafetensorsDir::open(&dir.join("longlive_tiny.safetensors")).unwrap(),
        SafetensorsDir::open(&dir.join("agentic_memory_tiny.safetensors")).unwrap(),
    )
}

/// The script's `CTX` and `PICS`.
fn ctx_names() -> Vec<String> {
    let mut v: Vec<String> = ["g1", "g2"].map(String::from).to_vec();
    v.extend((0..10).map(|i| format!("m{i}")));
    v.push("m3r".into());
    v.extend((0..12).map(|s| format!("p{s}")));
    v.extend((0..12).map(|s| format!("cut{s}")));
    v
}

fn pic_names() -> Vec<String> {
    let mut v: Vec<String> = ["G1", "G2"].map(String::from).to_vec();
    v.extend((0..10).map(|i| format!("M{i}")));
    v.push("M3r".into());
    v
}

fn config() -> CausalConfig {
    CausalConfig {
        block_frames: FB,
        cap_frames: 8,
        sink_frames: 2,
        shot_rope_offset: PHI,
        ..CausalConfig::longlive2()
    }
}

fn rel(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        / scale
}

struct Setup {
    dit: WanDit<Cpu>,
    fx: SafetensorsDir,
    prompts: Vec<Arc<Prompt<Cpu>>>,
    pics: Vec<MemoryPicture<Cpu>>,
}

fn setup() -> Setup {
    let (weights, fx) = fixtures();
    let be = Cpu;
    let dit = WanDit::load(&be, WanConfig::tiny(), &weights).unwrap();
    let prompts: Vec<Arc<Prompt<Cpu>>> = ctx_names()
        .iter()
        .map(|n| {
            let ctx = fx.get(&format!("ctx.{n}"), &[8, 16]).unwrap();
            Arc::new(dit.prepare_prompt(&be, &ctx))
        })
        .collect();
    let pics = pic_names()
        .iter()
        .map(|n| {
            let meta = fx.get(&format!("pic.{n}.meta"), &[2]).unwrap();
            MemoryPicture {
                key: n.clone(),
                watermark: meta[0] as i64,
                latent: fx
                    .get(&format!("pic.{n}.latent"), &[C, FB, H, W])
                    .unwrap()
                    .into(),
                prompt: prompts[meta[1] as usize].clone(),
            }
        })
        .collect();
    Setup {
        dit,
        fx,
        prompts,
        pics,
    }
}

/// `write_block` alone: G at frame 0, M at frame F attending to G; their
/// K/V against the reference's.
#[test]
fn write_block_matches_reference() {
    let s = setup();
    let be = Cpu;
    let mut ro = CausalRollout::new(&be, &s.dit, config(), (H, W), usize::MAX, 0).unwrap();
    let g = ro
        .write_block(&be, &s.pics[0].latent, &s.pics[0].prompt, 0, &[])
        .unwrap();
    let m0 = &s.pics[2];
    let m = ro
        .write_block(&be, &m0.latent, &m0.prompt, FB, &[&g])
        .unwrap();
    let cfg = &s.dit.cfg;
    let shape = [cfg.heads, FB * (H / 2) * (W / 2), cfg.head_dim];
    let mut worst = 0f32;
    for (name, blk) in [("g", &g), ("m", &m)] {
        for li in 0..blk.layers() {
            for (kv, buf) in [("k", blk.k(li)), ("v", blk.v(li))] {
                let want =
                    s.fx.get(&format!("direct.{name}.{li}.{kv}"), &shape)
                        .unwrap();
                let err = rel(&be.download(buf), &want);
                eprintln!("{name} layer {li} {kv}: rel {err:e}");
                worst = worst.max(err);
            }
        }
    }
    assert!(worst < 1e-5, "write_block differs: rel {worst:e}");
    // The scratch must be loaded over before a block runs.
    let p = &s.prompts[0];
    assert!(ro.next_block(&be, p).is_err());
}

/// The session: every build's bookkeeping exactly, every generated block
/// against the reference's.
#[test]
fn memory_chain_session_matches_reference() {
    let s = setup();
    let be = Cpu;
    let pic = |i: f32| -> &MemoryPicture<Cpu> { &s.pics[i as usize] };
    // The shots' noise, in order.
    let mut draws = Vec::new();
    for step in 0.. {
        let Ok(meta) = s.fx.get(&format!("step{step}.meta"), &[7]) else {
            break;
        };
        for b in 0..meta[4] as usize {
            draws.push(
                s.fx.get(&format!("step{step}.noise{b}"), &[C, FB, H, W])
                    .unwrap(),
            );
        }
    }
    let mut ro = CausalRollout::new(&be, &s.dit, config(), (H, W), usize::MAX, 0).unwrap();
    ro.set_noise(Noise::Replay { draws, next: 0 });
    let mut chain = MemoryChain::new(FB, MAX_FRAMES).with_recall_cap(RECALL_CAP);
    let video_frames = MemoryChain::<Cpu>::shot_frames(BLOCKS_PER_SHOT, FB, PHI);
    let (mut worst, mut shot, mut steps) = (0f32, 0, 0);
    for step in 0.. {
        let Ok(meta) = s.fx.get(&format!("step{step}.meta"), &[7]) else {
            break;
        };
        let [kind, g, route, recall, nblocks, prompt, cut] = meta[..] else {
            unreachable!()
        };
        let ms_idx = {
            let (_, shape, _) = s.fx.raw(&format!("step{step}.ms")).unwrap();
            s.fx.get(&format!("step{step}.ms"), &shape).unwrap()
        };
        let ms: Vec<MemoryPicture<Cpu>> = ms_idx.iter().map(|&i| pic(i).clone()).collect();
        let info = s.fx.get(&format!("step{step}.info"), &[11]).unwrap();
        let list = |v: &[f32]| -> Vec<i64> {
            v.iter().filter(|&&x| x >= 0.0).map(|&x| x as i64).collect()
        };
        let (want_written, want_pos) = (list(&info[3..7]), list(&info[7..11]));
        let g = Some(pic(g));
        if kind == 1.0 {
            let b = chain
                .build(&be, &mut ro, g, &ms, video_frames, false)
                .unwrap();
            let pos: Vec<i64> = b.positions.iter().map(|&p| p as i64).collect();
            assert_eq!(
                (b.restart, b.video_start, &b.written, &pos),
                (info[0] == 1.0, info[1] as usize, &want_written, &want_pos),
                "build {step}"
            );
            eprintln!("step {step}: build {:?} positions {pos:?}", b.written);
        } else {
            let route = match route as u32 {
                0 => ShotRoute::Continue,
                1 => ShotRoute::NewPlace,
                2 => {
                    let key = &pic(recall).key;
                    ShotRoute::Recall(chain.bank().iter().position(|p| &p.key == key).unwrap())
                }
                3 => ShotRoute::NewG,
                _ => unreachable!(),
            };
            let st = chain
                .start_shot(&be, &mut ro, route, g, &ms, video_frames)
                .unwrap();
            let pos: Vec<i64> = st.positions.iter().map(|&p| p as i64).collect();
            assert_eq!(
                (st.restart, st.video_start, st.blocks, &st.written, &pos),
                (
                    info[0] == 1.0,
                    info[1] as usize,
                    info[2] as usize,
                    &want_written,
                    &want_pos
                ),
                "shot {step}"
            );
            for b in 0..nblocks as usize {
                let p = if b == 0 && shot > 0 { cut } else { prompt };
                let input = BlockInput {
                    prompt: &s.prompts[p as usize],
                    negative: None,
                    scene_cut: false,
                };
                let x = ro.next_block_with(&be, &input).unwrap();
                let got = be.download(x);
                let want =
                    s.fx.get(&format!("step{step}.block{b}"), &[C, FB, H, W])
                        .unwrap();
                let err = rel(&got[..want.len()], &want);
                eprintln!(
                    "step {step}: {route:?} from {} block {b}: cached {:?} rel {err:e}",
                    st.video_start,
                    ro.cache().cached_frames()
                );
                worst = worst.max(err);
            }
            shot += 1;
        }
        steps += 1;
    }
    assert_eq!(steps, 12, "the fixture's steps");
    assert_eq!(ro.noise_remaining(), 0);
    assert_eq!(chain.restarts(), 3);
    assert!(worst < 1e-5, "the session differs: rel {worst:e}");
}
