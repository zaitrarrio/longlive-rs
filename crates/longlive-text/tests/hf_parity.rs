//! The Rust UMT5 encoder against transformers' `UMT5EncoderModel` (tiny random
//! weights, scripts/reference/make_fixtures.py). The reference ran on the
//! padded, masked prompt as WanPipeline does; we encode only the real tokens.

use longlive_core::weights::{SafetensorsDir, WeightSource};
use longlive_text::{Umt5, Umt5Config};

#[test]
fn umt5_matches_transformers() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/umt5_tiny.safetensors");
    let src = SafetensorsDir::open(&path).unwrap();
    let ids: Vec<u32> = src
        .get("input.ids", &[13])
        .unwrap()
        .iter()
        .map(|&v| v as u32)
        .collect();
    let want = src.get("expected.hidden", &[13, 32]).unwrap();
    let cfg = Umt5Config {
        vocab: 64,
        d_model: 32,
        d_kv: 8,
        heads: 4,
        d_ff: 48,
        layers: 2,
        buckets: 32,
        max_distance: 128,
        eps: 1e-6,
    };
    let got = Umt5::new(SafetensorsDir::open(&path).unwrap(), cfg)
        .unwrap()
        .encode(&ids)
        .unwrap();
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let err = got
        .iter()
        .zip(&want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        / scale;
    eprintln!("UMT5 vs transformers: rel {err:e}");
    assert!(err < 1e-5, "UMT5 differs from transformers: rel {err:e}");
}

fn tiny() -> (Vec<u32>, Umt5Config, std::path::PathBuf) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/umt5_tiny.safetensors");
    let src = SafetensorsDir::open(&path).unwrap();
    let ids: Vec<u32> = src
        .get("input.ids", &[13])
        .unwrap()
        .iter()
        .map(|&v| v as u32)
        .collect();
    let cfg = Umt5Config {
        vocab: 64,
        d_model: 32,
        d_kv: 8,
        heads: 4,
        d_ff: 48,
        layers: 2,
        buckets: 32,
        max_distance: 128,
        eps: 1e-6,
    };
    (ids, cfg, path)
}

fn device_vs_host<B>(be: B, tol: f32)
where
    B: longlive_core::Backend,
{
    let (ids, cfg, path) = tiny();
    let host = Umt5::new(SafetensorsDir::open(&path).unwrap(), cfg.clone()).unwrap();
    let want = host.encode(&ids).unwrap();
    let dev = longlive_text::DeviceUmt5::load(
        Umt5::new(SafetensorsDir::open(&path).unwrap(), cfg).unwrap(),
        be,
    )
    .unwrap();
    let got = dev.encode(&ids).unwrap();
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let err = got
        .iter()
        .zip(&want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        / scale;
    eprintln!("device UMT5 on {} vs host: rel {err:e}", dev.backend_name());
    assert!(err < tol, "device UMT5 differs from the host: rel {err:e}");
}

/// The device path (projections through `Backend::linear`) on the CPU
/// backend is the host encoder up to f32 summation order.
#[test]
fn device_umt5_matches_host() {
    device_vs_host(longlive_cpu::Cpu, 1e-5);
}

/// The same on WebGPU (lavapipe in CI; skipped without an adapter). Its
/// weights are f16: the fixture's f32 random weights round on upload, 6e-3
/// over the two layers on lavapipe.
#[test]
fn device_umt5_on_wgpu_matches_host() {
    match longlive_wgpu::Wgpu::new() {
        Ok(be) => device_vs_host(be, 1e-2),
        Err(e) => eprintln!("skipping: {e}"),
    }
}
