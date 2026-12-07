//! `longlive encode-image` on the tiny Wan 2.2 VAE fixture (a Diffusers-style
//! `vae/` directory made from it): the file it writes holds exactly what the
//! library computes, I2V latent and memory block, in the shape `long
//! --image-latent` reads.

use longlive_core::weights::{SafetensorsDir, WeightSource};
use longlive_cpu::Cpu;
use longlive_model::{WanVaeEncoder, resize::Rgb8};
use std::path::{Path, PathBuf};
use std::process::Command;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../longlive-model/tests/fixtures/wan22_vae_tiny.safetensors")
}

/// A `vae/` directory: the fixture's tensors and its config as `config.json`.
fn vae_dir(dir: &Path) -> PathBuf {
    let vae = dir.join("vae");
    std::fs::create_dir_all(&vae).unwrap();
    std::fs::copy(fixture(), vae.join("diffusion_pytorch_model.safetensors")).unwrap();
    let st = SafetensorsDir::open(&fixture()).unwrap();
    std::fs::write(vae.join("config.json"), st.metadata("config").unwrap()).unwrap();
    vae
}

/// The fixture's picture as a PNG (and as the decoded pixels).
fn picture(dir: &Path) -> (PathBuf, Rgb8) {
    let st = SafetensorsDir::open(&fixture()).unwrap();
    let (_, shape, _) = st.raw("i2v.rgb").unwrap();
    let px: Vec<u8> = st
        .get("i2v.rgb", &shape)
        .unwrap()
        .iter()
        .map(|&v| v as u8)
        .collect();
    let (h, w) = (shape[0], shape[1]);
    let path = dir.join("picture.png");
    image::RgbImage::from_raw(w as u32, h as u32, px.clone())
        .unwrap()
        .save(&path)
        .unwrap();
    (path, Rgb8::new(w, h, px))
}

fn latent(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let st = SafetensorsDir::open(path).unwrap();
    let (_, shape, _) = st.raw("latent").unwrap();
    let v = st.get("latent", &shape).unwrap();
    (shape, v)
}

fn run(args: &[&str]) {
    let out = Command::new(env!("CARGO_BIN_EXE_longlive"))
        .arg("encode-image")
        .args(args)
        .output()
        .expect("run longlive");
    assert!(
        out.status.success(),
        "longlive encode-image failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn writes_the_i2v_latent_and_the_memory_block() {
    let dir = std::env::temp_dir().join(format!("longlive-encode-image-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let vae = vae_dir(&dir);
    let (png, img) = picture(&dir);
    let enc = WanVaeEncoder::load(&Cpu, &vae).unwrap();
    let (w, h) = (64, 32);
    let common = [
        png.to_str().unwrap(),
        "--vae",
        vae.to_str().unwrap(),
        "--width",
        "64",
        "--height",
        "32",
        "--backend",
        "cpu",
    ];

    let i2v = dir.join("i2v.safetensors");
    let mut args = common.to_vec();
    args.extend(["--out", i2v.to_str().unwrap()]);
    run(&args);
    let (shape, got) = latent(&i2v);
    assert_eq!(shape, vec![8, 1, 2, 4]);
    assert_eq!(got, enc.image_latent(&Cpu, &img, w, h).unwrap());

    let mem = dir.join("memory.safetensors");
    let mut args = common.to_vec();
    args.extend(["--out", mem.to_str().unwrap(), "--memory-block"]);
    run(&args);
    let (shape, got) = latent(&mem);
    assert_eq!(shape, vec![8, 8, 2, 4]);
    assert_eq!(got, enc.memory_block(&Cpu, &img, w, h, 29).unwrap());

    // Off the 32-pixel grid: refused before loading anything.
    let out = Command::new(env!("CARGO_BIN_EXE_longlive"))
        .args(["encode-image", png.to_str().unwrap(), "--vae"])
        .args([
            vae.to_str().unwrap(),
            "--out",
            "x.safetensors",
            "--width",
            "48",
        ])
        .args(["--backend", "cpu"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    std::fs::remove_dir_all(&dir).ok();
}
