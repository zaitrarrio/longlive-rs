//! The Wan 2.2 VAE encoder and its picture preprocessing against diffusers
//! 0.43.0 / torch 2.15 / Pillow 13 on a tiny random-weight model
//! (`scripts/reference/make_wan22_vae_fixture.py`), on the CPU backend.

use longlive_core::weights::{SafetensorsDir, WeightSource};
use longlive_cpu::Cpu;
use longlive_model::{
    WanVaeConfig, WanVaeEncoder,
    resize::{Rgb8, i2v_pixels, pil_fit_lanczos, torch_bilinear_aa},
};

fn fixture() -> SafetensorsDir {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wan22_vae_tiny.safetensors");
    SafetensorsDir::open(&p).expect("fixture")
}

fn get(st: &SafetensorsDir, name: &str) -> (Vec<usize>, Vec<f32>) {
    let (_, shape, _) = st.raw(name).expect(name);
    let v = st.get(name, &shape).expect(name);
    (shape, v)
}

fn rgb(st: &SafetensorsDir, name: &str) -> Rgb8 {
    let (s, v) = get(st, name);
    assert_eq!(s.len(), 3);
    Rgb8::new(s[1], s[0], v.iter().map(|&x| x as u8).collect())
}

/// `max |a − b| / max |b|`.
fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    worst / scale
}

fn encoder(st: &SafetensorsDir) -> WanVaeEncoder<Cpu> {
    let cfg = WanVaeConfig::from_json(&st.metadata("config").expect("config")).expect("config");
    WanVaeEncoder::from_source(&Cpu, st, cfg).expect("load")
}

#[test]
fn posterior_mean_matches_diffusers() {
    let st = fixture();
    let enc = encoder(&st);
    for case in ["video9", "image1"] {
        let (xs, x) = get(&st, &format!("{case}.x"));
        let (_, want) = get(&st, &format!("{case}.mu"));
        let got = enc.encode(&Cpu, &x, xs[1], xs[2], xs[3]).expect("encode");
        let e = rel(&got, &want);
        eprintln!("{case}: rel {e:.2e}");
        assert!(e < 1e-5, "{case}: rel {e}");
    }
}

#[test]
fn missing_tensor_is_an_error() {
    struct Without<'a>(&'a SafetensorsDir);
    impl WeightSource for Without<'_> {
        fn get(&self, name: &str, shape: &[usize]) -> longlive_core::Result<Vec<f32>> {
            self.0.get(name, shape)
        }
        fn contains(&self, name: &str) -> bool {
            name != "encoder.down_blocks.1.downsampler.time_conv.weight" && self.0.contains(name)
        }
    }
    let st = fixture();
    let cfg = WanVaeConfig::from_json(&st.metadata("config").unwrap()).unwrap();
    let e = WanVaeEncoder::from_source(&Cpu, &Without(&st), cfg)
        .err()
        .expect("a missing key must fail");
    assert!(e.to_string().contains("time_conv"), "{e}");
}

#[test]
fn image_latent_matches_encode_image_wan22() {
    let st = fixture();
    let enc = encoder(&st);
    let img = rgb(&st, "i2v.rgb");
    let (ps, want_px) = get(&st, "i2v.pixels");
    let (h, w) = (ps[2], ps[3]);
    let px = i2v_pixels(&img, w, h);
    let e = rel(&px, &want_px);
    eprintln!("i2v pixels: rel {e:.2e}");
    assert!(e < 1e-6, "pixels rel {e}");
    let (_, want) = get(&st, "i2v.latent");
    let got = enc.image_latent(&Cpu, &img, w, h).expect("latent");
    let e = rel(&got, &want);
    eprintln!("i2v latent: rel {e:.2e}");
    assert!(e < 1e-5, "latent rel {e}");
}

#[test]
fn memory_block_matches_agentic_longlive() {
    let st = fixture();
    let enc = encoder(&st);
    let img = rgb(&st, "mem.rgb");
    let fit = rgb(&st, "mem.fit");
    assert_eq!(pil_fit_lanczos(&img, fit.width, fit.height), fit, "PIL fit");
    let (_, want) = get(&st, "mem.latent");
    let got = enc
        .memory_block(&Cpu, &img, fit.width, fit.height, 29)
        .expect("memory block");
    assert_eq!(got.len(), want.len());
    let e = rel(&got, &want);
    eprintln!("memory block (29 frames → 8): rel {e:.2e}");
    assert!(e < 1e-5, "memory rel {e}");
}

#[test]
fn resamplers_match_pillow_and_torch() {
    let st = fixture();
    for k in 0..4 {
        let src = rgb(&st, &format!("resize.src{k}"));
        let pil = rgb(&st, &format!("resize.pil{k}"));
        assert_eq!(
            pil_fit_lanczos(&src, pil.width, pil.height),
            pil,
            "PIL fit case {k}"
        );
        let (ts, want) = get(&st, &format!("resize.torch{k}"));
        let (h, w) = (src.height, src.width);
        let mut planar = vec![0f32; 3 * h * w];
        for (i, px) in src.data.chunks_exact(3).enumerate() {
            for c in 0..3 {
                planar[c * h * w + i] = px[c] as f32 / 255.0;
            }
        }
        let got = torch_bilinear_aa(&planar, 3, h, w, ts[1], ts[2]);
        let e = rel(&got, &want);
        eprintln!("torch bilinear aa case {k}: rel {e:.2e}");
        assert!(e < 1e-6, "torch case {k}: rel {e}");
    }
}
