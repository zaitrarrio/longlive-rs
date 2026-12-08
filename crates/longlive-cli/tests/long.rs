//! `longlive long --synthetic`: the whole CLI path (story, shot plan, anchor
//! memory, streamed Y4M) on the tiny models with the CPU backend.

use std::process::Command;

fn run(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_longlive"))
        .args(["long", "--synthetic", "--backend", "cpu"])
        .args(args)
        .output()
        .expect("run longlive");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "longlive long failed:\n{text}");
    text
}

/// Y4M frames in a file.
fn frames(path: &std::path::Path) -> usize {
    let b = std::fs::read(path).unwrap();
    b.windows(6).filter(|w| w == b"FRAME\n").count()
}

#[test]
fn story_with_anchor_memory() {
    let dir = std::env::temp_dir().join(format!("longlive-long-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let story = dir.join("story.json");
    std::fs::write(
        &story,
        r#"{"characters": {"Anna": "short red hair", "Bo": "grey suit"},
            "locations": {"kitchen": "blue tiles", "street": "rain at night"},
            "shots": [
              {"prompt": "Anna pours coffee", "characters": ["Anna"], "location": "kitchen", "blocks": 3},
              {"prompt": "Bo walks", "characters": ["Bo"], "location": "street", "blocks": 2},
              {"prompt": "Anna sits", "characters": ["Anna"], "location": "kitchen", "blocks": 2},
              {"prompt": "Bo waits", "characters": ["Bo"], "blocks": 1},
              {"prompt": "A tram passes", "blocks": 1}
            ]}"#,
    )
    .unwrap();
    let out = dir.join("mem.y4m");
    let log = run(&[
        "--variant",
        "longlive2",
        "--story",
        story.to_str().unwrap(),
        "--memory",
        "anchors",
        "--out",
        out.to_str().unwrap(),
    ]);
    // 9 blocks of 8 latent frames (T2V `inference.yaml`: no one-frame
    // first block): 72 latent frames, 4 · 71 + 1 video frames.
    assert_eq!(frames(&out), 4 * (9 * 8 - 1) + 1, "{log}");
    assert!(
        log.contains("block 3: memory [shot 0, shot 0] (nothing matches"),
        "{log}"
    );
    assert!(
        log.contains("block 5: memory [shot 0, shot 0] (recalled shot 0, score 3)"),
        "{log}"
    );
    assert!(
        log.contains("block 7: memory [shot 0, shot 1] (recalled shot 1, score 1)"),
        "{log}"
    );
    assert!(
        log.contains("block 8: memory [shot 0, shot 3] (nothing matches"),
        "{log}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn longlive1_switches_and_memory_refusal() {
    let dir = std::env::temp_dir().join(format!("longlive-long1-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("switch.y4m");
    let log = run(&[
        "--variant",
        "longlive",
        "--prompt",
        "a cat",
        "--prompt",
        "~ a dog",
        "--frames",
        "45",
        "--out",
        out.to_str().unwrap(),
    ]);
    // 45 frames = 12 latent frames = 4 blocks of 3.
    assert_eq!(frames(&out), 45, "{log}");
    assert!(log.contains("prompt switch, recache"), "{log}");
    let refused = Command::new(env!("CARGO_BIN_EXE_longlive"))
        .args([
            "long",
            "--synthetic",
            "--backend",
            "cpu",
            "--prompt",
            "a",
            "--memory",
            "anchors",
        ])
        .output()
        .unwrap();
    assert!(!refused.status.success());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `longlive-tri` is LongLive 1.0 with TriAttention's compression on by
/// default: on the tiny model the synthetic stats stand in for the
/// compiled-in calibration (which is the real generator's and would be
/// refused), and `--kv-budget` still sets the budget.
#[test]
fn longlive_tri_compresses_by_default() {
    let dir = std::env::temp_dir().join(format!("longlive-tri-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("tri.y4m");
    let log = run(&[
        "--variant",
        "longlive-tri",
        "--prompt",
        "a cat",
        "--prompt",
        "~ a dog",
        "--frames",
        "45",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(frames(&out), 45, "{log}");
    assert!(log.contains("LongliveTri: 4 blocks"), "{log}");
    assert!(log.contains("TriAttention: budget"), "{log}");
    assert!(log.contains("prompt switch, recache"), "{log}");
    let log = run(&[
        "--variant",
        "longlive-tri",
        "--kv-budget",
        "200",
        "--prompt",
        "a cat",
        "--frames",
        "45",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(log.contains("TriAttention: budget 200 tokens"), "{log}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--noise-replay` hands the rollout recorded draws in its own order: the
/// seed's draws written to a file reproduce the seeded run bit for bit, and
/// `--latents-out` holds every block's clean latent.
#[test]
fn replayed_noise_reproduces_the_seeded_rollout() {
    use longlive_core::export::{f32_bytes, write};
    let dir = std::env::temp_dir().join(format!("longlive-replay-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (seeded, replayed) = (
        dir.join("seeded.safetensors"),
        dir.join("replayed.safetensors"),
    );
    // LongLive 1.0: 3-frame blocks, 4 DMD steps; 3 blocks = 9 latent frames.
    let video = (4 * (3 * 3 - 1) + 1).to_string();
    let common = [
        "--variant",
        "longlive",
        "--prompt",
        "a fox",
        "--frames",
        video.as_str(),
    ];
    run(&[
        &common[..],
        &[
            "--seed",
            "5",
            "--latents-out",
            seeded.to_str().unwrap(),
            "--out",
            dir.join("a.y4m").to_str().unwrap(),
        ],
    ]
    .concat());
    let st = longlive_core::weights::SafetensorsDir::open(&seeded).unwrap();
    let (_, shape, _) = st.raw("latents").unwrap();
    assert_eq!(shape[1], 9, "{shape:?}");
    let a = std::fs::read(&seeded).unwrap();
    // The seed's draws: per block its start, then three re-noise draws.
    let n = shape[0] * 3 * shape[2] * shape[3];
    let mut rng = longlive_core::rng::Rng::new(5);
    let draws: Vec<_> = (0..3 * 4)
        .map(|i| {
            (
                format!("noise.{i:05}"),
                safetensors::Dtype::F32,
                vec![n],
                f32_bytes(&rng.normal(n)),
            )
        })
        .collect();
    let noise = dir.join("noise.safetensors");
    write(&noise, &draws, Default::default()).unwrap();
    let log = run(&[
        &common[..],
        &[
            "--seed",
            "99",
            "--noise-replay",
            noise.to_str().unwrap(),
            "--latents-out",
            replayed.to_str().unwrap(),
            "--out",
            dir.join("b.y4m").to_str().unwrap(),
        ],
    ]
    .concat());
    assert!(log.contains("noise: 12 recorded draws"), "{log}");
    assert!(!log.contains("left unused"), "{log}");
    assert_eq!(
        std::fs::read(&replayed).unwrap(),
        a,
        "replay differs from the seeded run"
    );
    // Too few draws is an error, not a silent fallback to the seed.
    write(&noise, &draws[..5], Default::default()).unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_longlive"))
        .args(["long", "--synthetic", "--backend", "cpu"])
        .args(common)
        .args([
            "--noise-replay",
            noise.to_str().unwrap(),
            "--out",
            dir.join("c.y4m").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("draw 5 asked for, only 5 recorded"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--decoder vae`: the tiny Wan VAE of each layout (Wan 2.1 for LongLive
/// 1.0, Wan 2.2's patched one for 2.0) streams the blocks into the Y4M at
/// the canvas size (96×64; the synthetic TAEHV is ×8 even for the ×16
/// model), `1 + 4 (n − 1)` frames for `n` latent frames.
#[test]
fn wan_vae_decoder_streams_blocks() {
    let dir = std::env::temp_dir().join(format!("longlive-vae-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (variant, video_frames, latent) in [("longlive", "33", 9), ("longlive2", "61", 16)] {
        let out = dir.join(format!("{variant}.y4m"));
        let log = run(&[
            "--variant",
            variant,
            "--frames",
            video_frames,
            "--decoder",
            "vae",
            "--prompt",
            "a fox",
            "--out",
            out.to_str().unwrap(),
        ]);
        assert_eq!(frames(&out), 4 * (latent - 1) + 1, "{variant}: {log}");
        let b = std::fs::read(&out).unwrap();
        let end = b.iter().position(|&c| c == b'\n').unwrap();
        let header = String::from_utf8_lossy(&b[..end]).into_owned();
        assert!(header.contains(" W96 H64 "), "{variant}: {header}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The NVFP4 release variant (2 steps, 4-bit K/V cache) through the binary:
/// a cut, the cache rolling past its 32-frame window; `--kv-quant off` runs
/// the same rollout on the plain cache, a different video.
#[test]
fn nvfp4_release_variant_with_the_4bit_cache() {
    let dir = std::env::temp_dir().join(format!("longlive-nvfp4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (q, plain) = (dir.join("kv4.y4m"), dir.join("plain.y4m"));
    let args = |out: &std::path::Path, kv: &str| {
        run(&[
            "--variant",
            "longlive2-nvfp4-s2",
            "--prompt",
            "3 | a fox in snow\n3 | a cabin at night",
            "--kv-quant",
            kv,
            "--out",
            out.to_str().unwrap(),
        ])
    };
    let log = args(&q, "auto");
    assert_eq!(frames(&q), 4 * (6 * 8 - 1) + 1, "{log}");
    args(&plain, "off");
    assert_ne!(std::fs::read(&q).unwrap(), std::fs::read(&plain).unwrap());
    std::fs::remove_dir_all(&dir).unwrap();
}
