//! The Wan VAE decoder, both diffusers layouts (Wan 2.2's residual / patched
//! one and Wan 2.1's), against diffusers 0.43.0 / torch 2.15 on tiny
//! random-weight models (`scripts/reference/make_wan_vae_decoder_fixture.py`),
//! on the CPU backend; the streamed decode against the one-shot one; the
//! loader's key list against diffusers' module tree at full size.

use longlive_core::weights::{SafetensorsDir, WeightSource};
use longlive_cpu::Cpu;
use longlive_model::{
    WanVaeConfig, WanVaeDecoder, WanVaeEncoder, wan_vae_decoder::decoder_manifest,
};
use std::collections::BTreeMap;

fn fixture() -> SafetensorsDir {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wan_vae_decoder_tiny.safetensors");
    SafetensorsDir::open(&p).expect("fixture")
}

/// One layout's tensors (`{layout}.{name}` in the fixture).
struct Layout<'a>(&'a SafetensorsDir, &'static str);

impl WeightSource for Layout<'_> {
    fn get(&self, name: &str, shape: &[usize]) -> longlive_core::Result<Vec<f32>> {
        self.0.get(&format!("{}.{name}", self.1), shape)
    }
    fn contains(&self, name: &str) -> bool {
        self.0.contains(&format!("{}.{name}", self.1))
    }
}

fn get(st: &SafetensorsDir, name: &str) -> (Vec<usize>, Vec<f32>) {
    let (_, shape, _) = st.raw(name).expect(name);
    let v = st.get(name, &shape).expect(name);
    (shape, v)
}

fn config(st: &SafetensorsDir, layout: &str) -> WanVaeConfig {
    WanVaeConfig::from_json(&st.metadata(&format!("{layout}.config")).expect("config"))
        .expect("config")
}

fn decoder(st: &SafetensorsDir, layout: &'static str) -> WanVaeDecoder<Cpu> {
    WanVaeDecoder::from_source(&Cpu, &Layout(st, layout), config(st, layout)).expect("load")
}

/// `max |a − b| / max |b|`.
fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    worst / scale
}

/// Latent frames `f0..f1` of a channel-major `[z, frames, h, w]`.
fn frames_of(z: &[f32], shape: &[usize], f0: usize, f1: usize) -> Vec<f32> {
    let (c, f, plane) = (shape[0], shape[1], shape[2] * shape[3]);
    let mut out = Vec::with_capacity(c * (f1 - f0) * plane);
    for ch in 0..c {
        out.extend_from_slice(&z[(ch * f + f0) * plane..(ch * f + f1) * plane]);
    }
    out
}

/// Pixel frames concatenated along time: `[3, Σ t, H, W]` from `[3, t, H, W]`s.
fn cat_time(parts: &[Vec<f32>], plane: usize) -> Vec<f32> {
    let ts: Vec<usize> = parts.iter().map(|p| p.len() / (3 * plane)).collect();
    let total: usize = ts.iter().sum();
    let mut out = vec![0f32; 3 * total * plane];
    let mut t0 = 0;
    for (p, &t) in parts.iter().zip(&ts) {
        for c in 0..3 {
            out[(c * total + t0) * plane..][..t * plane]
                .copy_from_slice(&p[c * t * plane..][..t * plane]);
        }
        t0 += t;
    }
    out
}

#[test]
fn decode_matches_diffusers() {
    let st = fixture();
    for layout in ["wan22", "wan21"] {
        let dec = decoder(&st, layout);
        for k in 0..3 {
            let (zs, zn) = get(&st, &format!("{layout}.zn{k}"));
            let (ps, want) = get(&st, &format!("{layout}.px{k}"));
            let got = dec.decode(&Cpu, &zn, zs[1], zs[2], zs[3]).expect("decode");
            assert_eq!(dec.cfg.pixel_frames(zs[1]), ps[1]);
            let e = rel(&got, &want);
            eprintln!(
                "{layout} case {k} ({} latent frames → {}): rel {e:.2e}",
                zs[1], ps[1]
            );
            assert!(e < 1e-5, "{layout} case {k}: rel {e}");
        }
    }
}

#[test]
fn streamed_decode_equals_one_shot() {
    let st = fixture();
    for layout in ["wan22", "wan21"] {
        let dec = decoder(&st, layout);
        let (zs, zn) = get(&st, &format!("{layout}.zn2"));
        let whole = dec.decode(&Cpu, &zn, zs[1], zs[2], zs[3]).expect("decode");
        let sf = dec.cfg.spatial_factor();
        let plane = zs[2] * sf * zs[3] * sf;
        // LongLive 2.0's whole blocks, LongLive 1.0's 3-frame blocks, and a
        // one-frame first block (`independent_first_frame`).
        for splits in [&[3usize, 3][..], &[1, 2, 3], &[2, 4], &[1, 1, 1, 1, 1, 1]] {
            let mut s = dec.stream();
            let mut parts = Vec::new();
            let mut f0 = 0;
            for &n in splits {
                let block = frames_of(&zn, &zs, f0, f0 + n);
                let fr = dec
                    .push_host(&Cpu, &mut s, &block, n, zs[2], zs[3])
                    .expect("push");
                assert_eq!(fr.frames, if f0 == 0 { 4 * n - 3 } else { 4 * n });
                parts.push(fr.pixels(&Cpu));
                f0 += n;
            }
            assert_eq!(s.frames_out(), dec.cfg.pixel_frames(zs[1]));
            assert!(
                cat_time(&parts, plane) == whole,
                "{layout}: streamed in {splits:?} differs from the one-shot decode"
            );
        }
    }
}

#[test]
fn packed_frames_are_the_decode_in_8_bits() {
    let st = fixture();
    let dec = decoder(&st, "wan22");
    let (zs, zn) = get(&st, "wan22.zn1");
    let mut s = dec.stream();
    let fr = dec
        .push_host(&Cpu, &mut s, &zn, zs[1], zs[2], zs[3])
        .expect("push");
    let px = fr.pixels(&Cpu);
    let (f, h, w) = fr.dims();
    let rgba = longlive_core::Backend::download_rgba8(&Cpu, &fr.pack(&Cpu));
    assert_eq!(rgba.len(), f * h * w * 4);
    let plane = h * w;
    for fi in 0..f {
        for i in 0..plane {
            for c in 0..3 {
                let v = (px[(c * f + fi) * plane + i] + 1.0) / 2.0;
                let want = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as i32;
                let got = rgba[(fi * plane + i) * 4 + c] as i32;
                assert!(
                    (got - want).abs() <= 1,
                    "frame {fi} pixel {i} c{c}: {got} vs {want}"
                );
            }
        }
    }
}

/// The loader's tensors are diffusers' `decoder.*` / `post_quant_conv.*`,
/// with their shapes, for the tiny fixtures and the released structures
/// (Wan2.2-TI2V-5B, Wan2.1), the latter built on diffusers' meta device.
#[test]
fn manifest_is_diffusers_module_tree() {
    let st = fixture();
    for name in ["wan22", "wan21", "real_wan22", "real_wan21"] {
        let cfg = config(&st, name);
        let want: BTreeMap<String, Vec<usize>> =
            serde_json::from_str(&st.metadata(&format!("{name}.manifest")).unwrap()).unwrap();
        let got: BTreeMap<String, Vec<usize>> = decoder_manifest(&cfg).into_iter().collect();
        let extra: Vec<_> = got.keys().filter(|k| !want.contains_key(*k)).collect();
        let lacking: Vec<_> = want.keys().filter(|k| !got.contains_key(*k)).collect();
        assert!(
            extra.is_empty() && lacking.is_empty(),
            "{name}: extra {extra:?}, missing {lacking:?}"
        );
        for (k, s) in &want {
            assert_eq!(&got[k], s, "{name}: {k}");
        }
        eprintln!("{name}: {} tensors", want.len());
    }
}

#[test]
fn configs_take_diffusers_defaults() {
    let st = fixture();
    let c21 = config(&st, "wan21");
    assert!(!c21.is_residual);
    assert_eq!(
        (c21.patch_size, c21.out_channels, c21.decoder_base_dim),
        (1, 3, c21.base_dim)
    );
    assert_eq!((c21.spatial_factor(), c21.temporal_factor()), (8, 4));
    let r22 = config(&st, "real_wan22");
    assert_eq!((r22.spatial_factor(), r22.decoder_base_dim), (16, 256));
    // Only the Wan 2.2 encoder is implemented.
    let e = WanVaeEncoder::from_source(&Cpu, &Layout(&st, "wan21"), c21)
        .err()
        .expect("the Wan 2.1 encoder is refused");
    assert!(e.to_string().contains("is_residual"), "{e}");
}

#[test]
fn missing_tensor_is_an_error() {
    struct Without<'a>(Layout<'a>);
    impl WeightSource for Without<'_> {
        fn get(&self, name: &str, shape: &[usize]) -> longlive_core::Result<Vec<f32>> {
            self.0.get(name, shape)
        }
        fn contains(&self, name: &str) -> bool {
            name != "decoder.up_blocks.1.upsampler.time_conv.weight" && self.0.contains(name)
        }
    }
    let st = fixture();
    let e = WanVaeDecoder::from_source(&Cpu, &Without(Layout(&st, "wan22")), config(&st, "wan22"))
        .err()
        .expect("a missing key must fail");
    assert!(e.to_string().contains("time_conv"), "{e}");
}
