//! `longlive encode-image`: a picture as a Wan 2.2 VAE latent, on the device,
//! without Python. The I2V conditioning latent (`--image-latent` of `long
//! --variant longlive2`, what `scripts/encode_image_wan22.py` wrote) or an
//! Agentic LongLive memory block (`--memory-block`).

use anyhow::{Context, Result, bail};
use clap::Args;
use longlive_core::Backend;
use longlive_model::{WanVaeEncoder, resize::Rgb8};
use std::path::PathBuf;

#[derive(Args)]
pub struct EncodeImageArgs {
    /// A PNG or JPEG.
    pub image: PathBuf,
    /// The Wan 2.2 VAE in Diffusers layout (`vae/`: `config.json` and the
    /// safetensors).
    #[arg(long)]
    pub vae: PathBuf,
    /// The safetensors to write: tensor `latent`, f32.
    #[arg(long)]
    pub out: PathBuf,
    /// Canvas width (a multiple of 32: the 16× VAE and the DiT's 2×2 patch).
    #[arg(long, default_value_t = 1280)]
    pub width: usize,
    #[arg(long, default_value_t = 704)]
    pub height: usize,
    /// An Agentic LongLive memory block instead of the I2V latent: the picture
    /// fitted to the canvas (PIL `ImageOps.fit`, LANCZOS), held still for 29
    /// frames, `[48, 8, h / 16, w / 16]`.
    #[arg(long, default_value_t = false)]
    pub memory_block: bool,
    #[arg(long, value_enum, default_value_t = crate::BackendKind::Auto)]
    pub backend: crate::BackendKind,
}

/// Pixel frames of one memory block: 8 latents, `1 + 7 · 4`.
const MEMORY_FRAMES: usize = 29;

pub fn run<B: Backend>(be: &B, a: &EncodeImageArgs) -> Result<()> {
    if a.width == 0 || a.height == 0 || !a.width.is_multiple_of(32) || !a.height.is_multiple_of(32)
    {
        bail!(
            "--width / --height must be non-zero multiples of 32 (16x VAE, patch 2), got {}x{}",
            a.width,
            a.height
        );
    }
    let img = image::open(&a.image)
        .with_context(|| format!("reading {}", a.image.display()))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    let img = Rgb8::new(w as usize, h as usize, img.into_raw());
    let t0 = std::time::Instant::now();
    let vae = WanVaeEncoder::load(be, &a.vae)
        .with_context(|| format!("loading the VAE encoder from {}", a.vae.display()))?;
    let z = vae.cfg.z_dim;
    println!(
        "{}: VAE encoder loaded in {:.1}s (z_dim {z})",
        be.name(),
        t0.elapsed().as_secs_f64()
    );
    let t1 = std::time::Instant::now();
    let (latent, frames) = if a.memory_block {
        (
            vae.memory_block(be, &img, a.width, a.height, MEMORY_FRAMES)?,
            vae.cfg.latent_frames(MEMORY_FRAMES),
        )
    } else {
        (vae.image_latent(be, &img, a.width, a.height)?, 1)
    };
    let sf = vae.cfg.spatial_factor();
    let shape = vec![z, frames, a.height / sf, a.width / sf];
    println!("encoded in {:.2}s", t1.elapsed().as_secs_f64());
    longlive_core::export::write(
        &a.out,
        &[(
            "latent".into(),
            safetensors::Dtype::F32,
            shape.clone(),
            longlive_core::export::f32_bytes(&latent),
        )],
        Default::default(),
    )?;
    println!("wrote {} ({shape:?})", a.out.display());
    Ok(())
}
