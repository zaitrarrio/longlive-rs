//! Assets for testing the browser engine without the real model:
//! `cargo run --release -p longlive-model --example web_test_assets -- OUT_DIR`
//! writes the synthetic tiny DiT block-ordered as `tiny-f16.safetensors` and
//! `tiny-f4.safetensors` (the formats Prompt Studio streams), the tiny TAEHV,
//! one prompt-embeddings file, and the CPU reference clip for each DiT file
//! (`tiny-<fmt>.ref.rgb`, 8-bit RGB frames) at 128×64×17, seed 7, and the
//! long-video (causal) reference of `tiny-f16` at 480×272×165, seed 7, cache 12
//! with a 3-frame sink (`tiny-f16.long.rgb`, what Prompt Studio's 10 s option
//! makes).
use longlive_core::{
    Geometry,
    config::{TaeConfig, WanConfig},
    export,
    quant::WeightQuant,
    rng::Rng,
    weights::{SafetensorsDir, Synthetic, WeightSource, tae_manifest, wan_manifest},
};
use longlive_cpu::Cpu;
use longlive_model::{Options, Pipeline, TaeHv, WanDit};
use safetensors::Dtype;
use std::path::Path;

fn main() {
    let out = std::env::args()
        .nth(1)
        .expect("usage: web_test_assets OUT_DIR");
    let out = Path::new(&out);
    std::fs::create_dir_all(out).unwrap();
    let (cfg, tcfg) = (WanConfig::tiny_vsa(), TaeConfig::tiny());
    let syn = Synthetic { seed: 3 };
    let f32_tensors = |names: Vec<(String, Vec<usize>)>| -> Vec<export::Tensor> {
        names
            .into_iter()
            .map(|(n, s)| {
                let v = syn.get(&n, &s).unwrap();
                (n, Dtype::F32, s, export::f32_bytes(&v))
            })
            .collect()
    };
    let mut names = wan_manifest(&cfg);
    for l in 0..cfg.layers {
        let k = format!("blocks.{l}.to_gate_compress");
        names.push((format!("{k}.weight"), vec![cfg.dim(), cfg.dim()]));
        names.push((format!("{k}.bias"), vec![cfg.dim()]));
    }
    let src_path = out.join("tiny-src-f32.safetensors");
    export::write(&src_path, &f32_tensors(names), Default::default()).unwrap();
    let src = SafetensorsDir::open(&src_path).unwrap();
    export::write(
        &out.join("tiny-tae.safetensors"),
        &f32_tensors(tae_manifest(&tcfg)),
        Default::default(),
    )
    .unwrap();
    let embeds = Rng::new(5).normal(5 * cfg.text_dim); // 5 real tokens (text_len is 8)
    export::write(
        &out.join("tiny-prompt.safetensors"),
        &[(
            "prompt_embeds".into(),
            Dtype::F16,
            vec![5, cfg.text_dim],
            export::f16_bytes(&embeds),
        )],
        Default::default(),
    )
    .unwrap();
    let mut padded: Vec<f32> = embeds
        .iter()
        .map(|&v| half::f16::from_f32(v).to_f32())
        .collect();
    padded.resize(cfg.text_len * cfg.text_dim, 0.0);

    let g = Geometry {
        width: 128,
        height: 64,
        frames: 17,
    };
    let tsrc = SafetensorsDir::open(&out.join("tiny-tae.safetensors")).unwrap();
    for (tag, quant) in [
        ("f16", WeightQuant::Native),
        ("f4", "int4-hqq-g16".parse::<WeightQuant>().unwrap()),
    ] {
        let path = out.join(format!("tiny-{tag}.safetensors"));
        let t = export::quantize_dit(&src, &cfg, quant).unwrap();
        export::write(&path, &t, export::metadata(quant)).unwrap();
        let file = SafetensorsDir::open(&path).unwrap();
        let cpu = Cpu;
        let pipe = Pipeline {
            dit: WanDit::load_with(&cpu, cfg.clone(), &file, WeightQuant::Native).unwrap(),
            tae: Some(TaeHv::load(&cpu, tcfg.clone(), &tsrc).unwrap()),
            schedule: longlive_core::DmdSchedule::fastwan_1_3b(),
        };
        let opt = Options {
            geometry: g,
            seed: 7,
            ffn_chunk: usize::MAX,
            tae_chunk: 2,
            attention: None,
        };
        let (video, _) = pipe.generate(&cpu, &padded, &opt).unwrap();
        std::fs::write(out.join(format!("tiny-{tag}.ref.rgb")), &video.rgb).unwrap();
        println!(
            "tiny-{tag}: {} bytes, reference {} frames {}x{}",
            std::fs::metadata(&path).unwrap().len(),
            video.frames,
            video.width,
            video.height
        );
    }
    std::fs::remove_file(&src_path).ok();

    // The causal rollout, block by block with the streaming decoder.
    {
        use longlive_core::Backend;
        use longlive_model::causal::{CausalConfig, CausalRollout, frame_major};
        let cpu = Cpu;
        let file = SafetensorsDir::open(&out.join("tiny-f16.safetensors")).unwrap();
        let dit = WanDit::load_with(&cpu, cfg.clone(), &file, WeightQuant::Native).unwrap();
        let tae = TaeHv::load(&cpu, tcfg.clone(), &tsrc).unwrap();
        // Desktop default (480×272, cache 12, f32) and the phone settings
        // (320×192, cache 12, 16-bit cache: CausalConfig::half_kv).
        let long = |w: usize, h: usize, cache: usize, half: bool| {
            let g = Geometry {
                width: w,
                height: h,
                frames: 165,
            };
            let (lt, lh, lw) = g.latent_for(&cfg);
            let mut ccfg = CausalConfig::self_forcing();
            ccfg.cache_frames(cache, 3);
            ccfg.half_kv = half;
            let bf = ccfg.block_frames;
            let prompt = dit.prepare_prompt(&cpu, &padded);
            let mut roll = CausalRollout::new(&cpu, &dit, ccfg, (lh, lw), usize::MAX, 7).unwrap();
            let mut st = tae.state();
            let mut rgb = Vec::new();
            for _ in 0..lt.div_ceil(bf) {
                let latent = cpu.download(roll.next_block(&cpu, &prompt).unwrap());
                let z = frame_major(&latent, tcfg.latent_channels, bf, lh * lw);
                let ck = tae.launch_chunk(&cpu, &mut st, &z, bf, lh, lw);
                let raw = cpu.download_rgba8(&ck.pack(&cpu));
                let (n, h, w) = ck.dims();
                rgb.extend(longlive_core::backend::rgba_to_rgb(&raw[..n * h * w * 4]));
            }
            rgb
        };
        let rgb = long(480, 272, 12, false);
        println!(
            "tiny-f16 long: {} frames 480x272",
            rgb.len() / (480 * 272 * 3)
        );
        std::fs::write(out.join("tiny-f16.long.rgb"), &rgb).unwrap();
        let rgb = long(320, 192, 12, true);
        println!(
            "tiny-f16 long, phone settings: {} frames 320x192",
            rgb.len() / (320 * 192 * 3)
        );
        std::fs::write(out.join("tiny-f16.long320h.rgb"), &rgb).unwrap();
        // Clip mode at Prompt Studio's 5 s length (21 latent frames: VSA).
        let pipe = Pipeline {
            dit,
            tae: Some(tae),
            schedule: longlive_core::DmdSchedule::fastwan_1_3b(),
        };
        let opt = Options {
            geometry: Geometry {
                width: 480,
                height: 272,
                frames: 81,
            },
            seed: 7,
            ffn_chunk: usize::MAX,
            tae_chunk: 2,
            attention: None,
        };
        let (video, _) = pipe.generate(&cpu, &padded, &opt).unwrap();
        std::fs::write(out.join("tiny-f16.clip81.rgb"), &video.rgb).unwrap();
        println!("tiny-f16 clip: {} frames 480x272", video.frames);
    }

    // The tiny ×2 upscaler, and its CPU output on the f16 reference clip.
    use longlive_model::upscale::{UpConfig, Upscaler, up_manifest};
    let ucfg = UpConfig::tiny();
    let up_path = out.join("tiny-up.safetensors");
    export::write(
        &up_path,
        &f32_tensors(up_manifest(&ucfg)),
        Default::default(),
    )
    .unwrap();
    let up = Upscaler::load(&Cpu, ucfg, &SafetensorsDir::open(&up_path).unwrap()).unwrap();
    let clip = std::fs::read(out.join("tiny-f16.ref.rgb")).unwrap();
    let c = up.launch(&Cpu, &clip, g.frames, g.height, g.width);
    use longlive_core::Backend;
    let raw = Cpu.download(&c.out);
    let big = longlive_core::backend::rgba_to_rgb(&c.rgba8(&raw));
    std::fs::write(out.join("tiny-f16.up.rgb"), &big).unwrap();
    println!("tiny-up: x{} reference {} bytes", c.scale, big.len());
}
