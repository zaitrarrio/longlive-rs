//! The video decoder of `long`, `plug` and `serve`: TAEHV (the default, a
//! few ms a frame) or the release's own Wan VAE decoder (`--decoder vae
//! --vae DIR`, a Diffusers `vae/` tree). Both stream: a causal block decodes
//! as it comes out of the rollout, carrying the decoder's caches, and both
//! give `1 + 4 (n − 1)` frames for `n` latent frames.

use anyhow::{Result, bail};
use longlive_core::{
    Backend,
    config::{TaeConfig, WanConfig},
    weights::{SafetensorsDir, Synthetic, missing, tae_manifest},
};
use longlive_model::{
    Video,
    taehv::{DecodeState, TaeHv},
    wan_vae::WanVaeConfig,
    wan_vae_decoder::{VaeStream, WanVaeDecoder},
};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum DecoderKind {
    /// TAEHV, the tiny distilled decoder (`--tae`).
    #[default]
    Taehv,
    /// The Wan VAE decoder the model was trained with (`--vae`).
    Vae,
}

#[derive(clap::Args, Clone, Debug, Default)]
pub struct DecoderArgs {
    /// Which decoder turns latents into frames.
    #[arg(long, value_enum, default_value_t = DecoderKind::Taehv)]
    pub decoder: DecoderKind,
    /// TAEHV (`--decoder taehv`): `taew2_1.safetensors` for Wan 2.1 models,
    /// `taew2_2.safetensors` for Wan 2.2.
    #[arg(long)]
    pub tae: Option<PathBuf>,
    /// The Wan VAE (`--decoder vae`): the checkpoint's Diffusers `vae/`
    /// directory (`config.json` + safetensors; Wan 2.1's for 1.3B / 14B
    /// models, Wan 2.2's for TI2V-5B).
    #[arg(long)]
    pub vae: Option<PathBuf>,
}

pub enum Decoder<B: Backend> {
    Tae(TaeHv<B>),
    Vae(Box<WanVaeDecoder<B>>),
}

/// A video's decoder caches, carried from block to block.
pub enum Stream<B: Backend> {
    Tae(DecodeState<B>),
    Vae(VaeStream<B>),
}

/// One block's frames on the device as packed RGBA words
/// (`Backend::download_rgba8`, `upscale::frames`).
pub struct Packed<B: Backend> {
    pub buf: B::Buf,
    pub frames: usize,
    pub h: usize,
    pub w: usize,
}

impl<B: Backend> Decoder<B> {
    /// The decoder `a` names, for latents of the DiT `cfg` (its
    /// `out_channels` and VAE strides). `synthetic`: a tiny one with random
    /// weights (TAEHV's tiny config, or the tiny Wan VAE of `cfg`'s layout).
    pub fn load(
        be: &B,
        a: &DecoderArgs,
        cfg: &WanConfig,
        synthetic: bool,
        default_tae: TaeConfig,
    ) -> Result<Self> {
        match a.decoder {
            DecoderKind::Taehv => {
                let tcfg = match &a.tae {
                    _ if synthetic => TaeConfig {
                        latent_channels: cfg.out_channels,
                        ..TaeConfig::tiny()
                    },
                    Some(t) => {
                        TaeConfig::from_file_name(&t.to_string_lossy()).unwrap_or(default_tae)
                    }
                    None => bail!("--tae is required with --decoder taehv"),
                };
                if tcfg.latent_channels != cfg.out_channels {
                    bail!(
                        "the TAE decodes {}-channel latents; the model makes {} (taew2_1 for Wan 2.1, taew2_2 for 2.2)",
                        tcfg.latent_channels,
                        cfg.out_channels
                    );
                }
                if synthetic {
                    return Ok(Decoder::Tae(TaeHv::load(be, tcfg, &Synthetic { seed: 2 })?));
                }
                let tae = a.tae.as_ref().expect("checked above");
                let src = SafetensorsDir::open(tae)?;
                let miss = missing(&src, &tae_manifest(&tcfg));
                if !miss.is_empty() {
                    bail!(
                        "{} TAEHV tensors missing from {}, e.g. {:?}",
                        miss.len(),
                        tae.display(),
                        &miss[..miss.len().min(3)]
                    );
                }
                Ok(Decoder::Tae(TaeHv::load(be, tcfg, &src)?))
            }
            DecoderKind::Vae => {
                let dec = if synthetic {
                    let vcfg = if cfg.vae_spatial == 16 {
                        WanVaeConfig::tiny(8, cfg.out_channels)
                    } else {
                        WanVaeConfig::tiny_wan21(8, cfg.out_channels)
                    };
                    WanVaeDecoder::from_source(be, &Synthetic { seed: 5 }, vcfg)?
                } else {
                    let Some(dir) = &a.vae else {
                        bail!(
                            "--vae DIR (a Diffusers vae/ directory) is required with --decoder vae"
                        );
                    };
                    WanVaeDecoder::load(be, dir)?
                };
                let v = &dec.cfg;
                if v.z_dim != cfg.out_channels
                    || v.spatial_factor() != cfg.vae_spatial
                    || v.temporal_factor() != cfg.vae_temporal
                {
                    bail!(
                        "the VAE decodes {}-channel latents at ×{} / ×{}; the model makes {}-channel ones at ×{} / ×{} (Wan 2.1's VAE for 1.3B / 14B, Wan 2.2's for TI2V-5B)",
                        v.z_dim,
                        v.spatial_factor(),
                        v.temporal_factor(),
                        cfg.out_channels,
                        cfg.vae_spatial,
                        cfg.vae_temporal
                    );
                }
                Ok(Decoder::Vae(Box::new(dec)))
            }
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Decoder::Tae(_) => "TAEHV",
            Decoder::Vae(_) => "Wan VAE",
        }
    }

    pub fn stream(&self) -> Stream<B> {
        match self {
            Decoder::Tae(t) => Stream::Tae(t.state()),
            Decoder::Vae(v) => Stream::Vae(v.stream()),
        }
    }

    /// Queue the decode of the video's next `nf` latent frames, on the
    /// device channel-major `[C, nf, h, w]` (a causal block), and their
    /// packing to 8-bit RGBA; nothing waits for the device.
    pub fn block(
        &self,
        be: &B,
        st: &mut Stream<B>,
        latent: &B::Buf,
        nf: usize,
        h: usize,
        w: usize,
    ) -> Packed<B> {
        let (buf, (frames, h, w)) = match (self, st) {
            (Decoder::Tae(t), Stream::Tae(s)) => {
                let c = t.launch_chunk_dev(be, s, latent, nf, h, w);
                (c.pack(be), c.dims())
            }
            (Decoder::Vae(v), Stream::Vae(s)) => {
                let f = v.push(be, s, latent, nf, h, w);
                (f.pack(be), f.dims())
            }
            _ => panic!("a decoder stream from another decoder"),
        };
        Packed { buf, frames, h, w }
    }

    /// The `[C, T, h, w]` host latent of a whole clip, `chunk` latent
    /// frames at a time (chunk i + 1 queued before chunk i is downloaded),
    /// as RGB bytes.
    pub fn decode_clip(
        &self,
        be: &B,
        latent: &[f32],
        (lt, lh, lw): (usize, usize, usize),
        chunk: usize,
    ) -> Video {
        let c = latent.len() / (lt * lh * lw);
        let plane = lh * lw;
        let chunk = chunk.max(1);
        let mut st = self.stream();
        let mut launch = |f0: usize| {
            let n = chunk.min(lt - f0);
            let mut z = Vec::with_capacity(c * n * plane);
            for ch in 0..c {
                z.extend_from_slice(&latent[(ch * lt + f0) * plane..][..n * plane]);
            }
            self.block(be, &mut st, &be.upload(&z), n, lh, lw)
        };
        let mut v = Video {
            frames: 0,
            width: 0,
            height: 0,
            rgb: Vec::new(),
        };
        let mut cur = launch(0);
        let mut f0 = chunk;
        loop {
            let next = (f0 < lt).then(|| launch(f0));
            f0 += chunk;
            let raw = be.download_rgba8(&cur.buf);
            v.rgb.extend(longlive_core::backend::rgba_to_rgb(
                &raw[..cur.frames * cur.h * cur.w * 4],
            ));
            (v.frames, v.width, v.height) = (v.frames + cur.frames, cur.w, cur.h);
            match next {
                Some(n) => cur = n,
                None => return v,
            }
        }
    }
}
