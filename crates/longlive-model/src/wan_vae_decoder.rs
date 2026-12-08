//! The Wan VAE **decoder** (diffusers 0.43.0 `AutoencoderKLWan`), both
//! layouts, config-driven ([`WanVaeConfig`]):
//!
//! * Wan 2.2 (Wan2.2-TI2V-5B, LongLive 2.0): `is_residual`, `z_dim` 48,
//!   `decoder_base_dim` 256, residual up blocks with `DupUp3D` shortcuts,
//!   12 output channels unpatchified 2×2 to RGB (×4 in time, ×16 in space);
//! * Wan 2.1 (Wan2.1-T2V-1.3B, LongLive 1.0 / Self-Forcing): `z_dim` 16,
//!   plain up blocks whose resample convs halve the width, RGB out (×4, ×8).
//!
//! ```text
//! z = zn / (1 / std) + mean            (the release's / WanPipeline's de-normalisation)
//! post_quant_conv (1³) → conv_in (causal 3³) → mid: resnet → attention → resnet
//! up blocks: y = resnets(x) [→ time conv c→2c (causal 3×1×1), frames interleaved]
//!                           [→ nearest ×2, conv 3×3] [+ DupUp3D(x)]
//! RMS norm, SiLU → conv_out (causal 3³) → unpatchify → clamp(-1, 1)
//! ```
//!
//! diffusers' `_decode` runs one latent frame at a time through `feat_cache`:
//! every causal conv carries its last two input frames; a time upsample
//! passes the first frame through (`"Rep"`) and convolves from the second
//! on, so the first latent frame gives one pixel frame and every later one
//! four. That chunking is the whole state, so a [`VaeStream`] fed the
//! rollout's blocks as they come ([`WanVaeDecoder::push`]) gives exactly the
//! one-shot decode, frame for frame.
//!
//! Two exact-in-real-arithmetic folds at load: the de-normalisation goes into
//! `post_quant_conv` (`W·diag(std)`, `b + W·mean`), and `conv_out`'s rows are
//! permuted from diffusers' unpatchify order (`c·p² + pw·p + ph`) into
//! [`Backend::pack_rgba8`]'s pixel-shuffle order (`c·p² + ph·p + pw`) and
//! scaled to `(x + 1) / 2`, so a decoded chunk packs to 8-bit RGBA on the
//! device like TAEHV's (`pack_rgba8` clamps to `[0, 1]`, which is
//! `clamp(-1, 1)` before the map). [`VaeFrames::pixels`] undoes the map for
//! diffusers' `[-1, 1]` output.

use crate::wan_vae::{
    Attn, Caches, Conv, Loader, Manifest, NORM_EPS, ResBlock, Slot, WanVaeConfig, attention,
    causal, causal_with, pointwise, push_conv, push_mid, push_res, resnet,
};
use longlive_core::{
    Error, Result,
    backend::{Backend, ConvEpilogue, ConvShape, PackShape},
    weights::{SafetensorsDir, WeightSource, missing},
};
use std::path::Path;

/// One decoder up block's shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UpShape {
    cin: usize,
    cout: usize,
    /// Spatial ×2 (every block but the last).
    up: bool,
    /// Temporal factor (2 with a time upsample).
    ft: usize,
    /// The resample conv's output channels (`cout`, or `cout / 2` in the
    /// Wan 2.1 layout).
    rout: usize,
    /// `DupUp3D`'s channel repeats (Wan 2.2's residual up blocks).
    dup: Option<usize>,
}

/// The decoder's widths: `decoder_base_dim · [dim_mult[-1]] + dim_mult[::-1]`.
fn dec_dims(cfg: &WanVaeConfig) -> Vec<usize> {
    let n = cfg.dim_mult.len();
    std::iter::once(cfg.dim_mult[n - 1])
        .chain(cfg.dim_mult.iter().rev().copied())
        .map(|m| m * cfg.decoder_base_dim)
        .collect()
}

/// diffusers' `WanDecoder3d` block list.
fn up_blocks(cfg: &WanVaeConfig) -> Vec<UpShape> {
    let dims = dec_dims(cfg);
    let n = cfg.dim_mult.len();
    // `temperal_upsample = temperal_downsample[::-1]`.
    let tup: Vec<bool> = cfg.temperal_downsample.iter().rev().copied().collect();
    (0..n)
        .map(|i| {
            let mut cin = dims[i];
            if i > 0 && !cfg.is_residual {
                cin /= 2;
            }
            let cout = dims[i + 1];
            let up = i != n - 1;
            let ft = if up && tup[i] { 2 } else { 1 };
            UpShape {
                cin,
                cout,
                up,
                ft,
                rout: if cfg.is_residual { cout } else { cout / 2 },
                dup: (cfg.is_residual && up).then(|| cout * ft * 4 / cin),
            }
        })
        .collect()
}

fn validate(cfg: &WanVaeConfig) -> Result<()> {
    cfg.validate()?;
    let bad = |m: String| Err(Error::Weights(format!("vae config (decoder): {m}")));
    let blocks = up_blocks(cfg);
    let tf: usize = blocks.iter().map(|b| b.ft).product();
    if tf != cfg.temporal_factor() {
        return bad(format!(
            "the up blocks' temporal factor {tf} is not the encoder's {}",
            cfg.temporal_factor()
        ));
    }
    for (i, b) in blocks.iter().enumerate() {
        if b.up && b.rout == 0 {
            return bad(format!("up block {i}: a zero-width resample"));
        }
        if b.dup.is_some() && (b.cout * b.ft * 4) % b.cin != 0 {
            return bad(format!("up block {i}: DupUp3D does not divide"));
        }
    }
    Ok(())
}

/// Every tensor the decoder reads (and `post_quant_conv`), with its
/// Diffusers shape.
pub fn decoder_manifest(cfg: &WanVaeConfig) -> Vec<(String, Vec<usize>)> {
    let mut v = Manifest::new();
    let z = cfg.z_dim;
    push_conv(&mut v, "post_quant_conv", z, z, &[1, 1, 1]);
    let dims = dec_dims(cfg);
    push_conv(&mut v, "decoder.conv_in", dims[0], z, &[3, 3, 3]);
    push_mid(&mut v, "decoder.mid_block", dims[0]);
    for (i, b) in up_blocks(cfg).iter().enumerate() {
        let mut cin = b.cin;
        for r in 0..=cfg.num_res_blocks {
            push_res(
                &mut v,
                &format!("decoder.up_blocks.{i}.resnets.{r}"),
                cin,
                b.cout,
            );
            cin = b.cout;
        }
        if b.up {
            let p = upsampler_prefix(cfg, i);
            push_conv(&mut v, &format!("{p}.resample.1"), b.rout, b.cout, &[3, 3]);
            if b.ft == 2 {
                push_conv(
                    &mut v,
                    &format!("{p}.time_conv"),
                    2 * b.cout,
                    b.cout,
                    &[3, 1, 1],
                );
            }
        }
    }
    let last = *dims.last().expect("dims");
    v.push(("decoder.norm_out.gamma".into(), vec![last, 1, 1, 1]));
    push_conv(
        &mut v,
        "decoder.conv_out",
        cfg.out_channels,
        last,
        &[3, 3, 3],
    );
    v
}

/// `WanResidualUpBlock.upsampler` / `WanUpBlock.upsamplers.0`.
fn upsampler_prefix(cfg: &WanVaeConfig, i: usize) -> String {
    if cfg.is_residual {
        format!("decoder.up_blocks.{i}.upsampler")
    } else {
        format!("decoder.up_blocks.{i}.upsamplers.0")
    }
}

struct UpBlock<B: Backend> {
    shape: UpShape,
    resnets: Vec<ResBlock<B>>,
    /// `c → 2c`, kernel 3×1×1, causal.
    time: Option<Conv<B>>,
    /// The 3×3 conv after the nearest ×2 upsample.
    spatial: Option<Conv<B>>,
}

pub struct WanVaeDecoder<B: Backend> {
    pub cfg: WanVaeConfig,
    /// `post_quant_conv` with the de-normalisation folded in.
    post: Conv<B>,
    conv_in: Conv<B>,
    mid: [ResBlock<B>; 2],
    attn: Attn<B>,
    ups: Vec<UpBlock<B>>,
    norm_out: B::Buf,
    /// `(conv_out + 1) / 2`, rows in pixel-shuffle order.
    conv_out: Conv<B>,
}

/// The decoder's state across [`WanVaeDecoder::push`] calls: every causal
/// conv's cached frames, and whether the first latent frame was decoded.
pub struct VaeStream<B: Backend> {
    caches: Caches<B>,
    started: bool,
    /// The latent `(h, w)` the caches were made for.
    hw: Option<(usize, usize)>,
    frames_out: usize,
}

impl<B: Backend> VaeStream<B> {
    /// Pixel frames decoded so far.
    pub fn frames_out(&self) -> usize {
        self.frames_out
    }
}

/// Decoded frames on the device: `buf` is `[frames, 3·p², h, w]` holding
/// `(x + 1) / 2` in pixel-shuffle order (see the module notes).
pub struct VaeFrames<B: Backend> {
    pub buf: B::Buf,
    pub frames: usize,
    pub h: usize,
    pub w: usize,
    pub p: usize,
}

impl<B: Backend> VaeFrames<B> {
    /// `(frames, H, W)` of the pictures.
    pub fn dims(&self) -> (usize, usize, usize) {
        (self.frames, self.h * self.p, self.w * self.p)
    }

    /// Pack to 8-bit RGBA on the device ([`Backend::pack_rgba8`]); read it
    /// with [`Backend::download_rgba8`], or hand it to the upscaler.
    pub fn pack(&self, be: &B) -> B::Buf {
        let s = PackShape {
            frames: self.frames,
            skip: 0,
            h: self.h,
            w: self.w,
            p: self.p,
            down: 1,
        };
        let out = be.alloc_words(s.pixels());
        if self.frames > 0 {
            be.pack_rgba8(&self.buf, None, &s, &out);
        }
        out
    }

    /// diffusers' output: `[3, frames, H, W]`, unpatchified, in `[-1, 1]`.
    pub fn pixels(&self, be: &B) -> Vec<f32> {
        let (f, oh, ow) = self.dims();
        let p = self.p;
        let raw = be.download(&self.buf);
        let mut out = vec![0f32; 3 * f * oh * ow];
        for c in 0..3 {
            for fi in 0..f {
                for y in 0..oh {
                    for x in 0..ow {
                        let k = c * p * p + (y % p) * p + x % p;
                        let v = raw[((fi * 3 * p * p + k) * self.h + y / p) * self.w + x / p];
                        out[((c * f + fi) * oh + y) * ow + x] = (2.0 * v - 1.0).clamp(-1.0, 1.0);
                    }
                }
            }
        }
        out
    }
}

impl<B: Backend> WanVaeDecoder<B> {
    /// A Diffusers `vae/` directory: `config.json` and the safetensors.
    pub fn load(be: &B, dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| Error::Weights(format!("{}: {e}", cfg_path.display())))?;
        let cfg = WanVaeConfig::from_json(&text)?;
        let src = SafetensorsDir::open(dir)?;
        Self::from_source(be, &src, cfg)
    }

    /// Every tensor of [`decoder_manifest`] must be in `src` (a missing key
    /// is an error, never a default).
    pub fn from_source(be: &B, src: &dyn WeightSource, cfg: WanVaeConfig) -> Result<Self> {
        validate(&cfg)?;
        let gone = missing(src, &decoder_manifest(&cfg));
        if !gone.is_empty() {
            return Err(Error::Weights(format!(
                "the Wan VAE decoder lacks {} tensors, e.g. {:?}",
                gone.len(),
                &gone[..gone.len().min(4)]
            )));
        }
        let l = Loader { be, src };
        let z = cfg.z_dim;
        // post_quant_conv(z · std + mean) = (W · diag(std)) z + (b + W · mean).
        let pw = src.get("post_quant_conv.weight", &[z, z, 1, 1, 1])?;
        let pb = src.get("post_quant_conv.bias", &[z])?;
        let mut w = vec![0f32; z * z];
        let mut b = vec![0f32; z];
        for i in 0..z {
            let mut acc = pb[i] as f64;
            for j in 0..z {
                let wij = pw[i * z + j] as f64;
                w[i * z + j] = (wij * cfg.latents_std[j] as f64) as f32;
                acc += wij * cfg.latents_mean[j] as f64;
            }
            b[i] = acc as f32;
        }
        let post = l.conv_from(&w, &b, z, &[1, 1, 1]);
        let dims = dec_dims(&cfg);
        let conv_in = l.conv("decoder.conv_in", dims[0], z, &[3, 3, 3])?;
        let (mid, attn) = l.mid("decoder.mid_block", dims[0])?;
        let mut ups = Vec::new();
        for (i, s) in up_blocks(&cfg).into_iter().enumerate() {
            let mut resnets = Vec::new();
            let mut cin = s.cin;
            for r in 0..=cfg.num_res_blocks {
                resnets.push(l.res(&format!("decoder.up_blocks.{i}.resnets.{r}"), cin, s.cout)?);
                cin = s.cout;
            }
            let p = upsampler_prefix(&cfg, i);
            let spatial = if s.up {
                Some(l.conv(&format!("{p}.resample.1"), s.rout, s.cout, &[3, 3])?)
            } else {
                None
            };
            let time = if s.ft == 2 {
                Some(l.conv(&format!("{p}.time_conv"), 2 * s.cout, s.cout, &[3, 1, 1])?)
            } else {
                None
            };
            ups.push(UpBlock {
                shape: s,
                resnets,
                time,
                spatial,
            });
        }
        let last = *dims.last().expect("dims");
        // conv_out: rows (c, pw, ph) → (c, ph, pw), then (x + 1) / 2.
        let oc = cfg.out_channels;
        let ow = src.get("decoder.conv_out.weight", &[oc, last, 3, 3, 3])?;
        let ob = src.get("decoder.conv_out.bias", &[oc])?;
        let p = cfg.patch_size;
        let kl = last * 27;
        let mut w = vec![0f32; oc * kl];
        let mut b = vec![0f32; oc];
        for c in 0..oc / (p * p) {
            for ph in 0..p {
                for pwi in 0..p {
                    let dst = (c * p + ph) * p + pwi;
                    let src_row = (c * p + pwi) * p + ph;
                    for (d, s) in w[dst * kl..][..kl]
                        .iter_mut()
                        .zip(&ow[src_row * kl..][..kl])
                    {
                        *d = 0.5 * s;
                    }
                    b[dst] = 0.5 * ob[src_row] + 0.5;
                }
            }
        }
        let conv_out = l.conv_from(&w, &b, last, &[3, 3, 3]);
        Ok(Self {
            norm_out: l.gamma("decoder.norm_out.gamma", last)?,
            post,
            conv_in,
            mid,
            attn,
            ups,
            conv_out,
            cfg,
        })
    }

    /// A fresh decode: the next [`WanVaeDecoder::push`] starts a video.
    pub fn stream(&self) -> VaeStream<B> {
        VaeStream {
            caches: Caches::new(),
            started: false,
            hw: None,
            frames_out: 0,
        }
    }

    /// Decode the next `frames` latent frames of `st`'s video, given on the
    /// device channel-major `[z, frames, h, w]` in the DiT's (normalised)
    /// space, as a causal rollout block comes out: `1 + 4 (frames − 1)`
    /// pixel frames for the video's first block, `4 · frames` after it. A
    /// video streamed in any split decodes to the same frames.
    pub fn push(
        &self,
        be: &B,
        st: &mut VaeStream<B>,
        latent: &B::Buf,
        frames: usize,
        h: usize,
        w: usize,
    ) -> VaeFrames<B> {
        assert!(frames > 0 && h > 0 && w > 0, "Wan VAE decode: empty block");
        assert!(
            st.hw.is_none_or(|hw| hw == (h, w)),
            "Wan VAE decode: a {h}x{w} block in a {:?} stream",
            st.hw
        );
        st.hw = Some((h, w));
        let z = self.cfg.z_dim;
        let plane = h * w;
        // [z, frames, h, w] → frame-major [frames, z, h, w], then the
        // (de-normalising) post_quant_conv on every frame at once.
        let x0 = be.alloc(frames * z * plane);
        for f in 0..frames {
            for c in 0..z {
                be.copy(
                    latent,
                    (c * frames + f) * plane,
                    &x0,
                    (f * z + c) * plane,
                    plane,
                );
            }
        }
        let post = pointwise(be, &self.post, &x0, frames, h, w);
        drop(x0);
        let tf = self.cfg.temporal_factor();
        let out_frames = frames * tf - if st.started { 0 } else { tf - 1 };
        let up = 1 << (self.cfg.dim_mult.len() - 1);
        let (oh, ow) = (h * up, w * up);
        let oc = self.cfg.out_channels;
        let out = be.alloc(out_frames * oc * oh * ow);
        let one = be.alloc(z * plane);
        let mut done = 0;
        for f in 0..frames {
            be.copy(&post, f * z * plane, &one, 0, z * plane);
            let first = !st.started;
            st.started = true;
            st.caches.rewind();
            let (y, t) = self.frame(be, &mut st.caches, &one, first, h, w);
            assert_eq!(t, if first { 1 } else { tf }, "pixel frames per latent");
            be.copy(&y, 0, &out, done * oc * oh * ow, t * oc * oh * ow);
            done += t;
        }
        assert_eq!(done, out_frames, "pixel frames");
        st.frames_out += out_frames;
        VaeFrames {
            buf: out,
            frames: out_frames,
            h: oh,
            w: ow,
            p: self.cfg.patch_size,
        }
    }

    /// [`WanVaeDecoder::push`] from host latents `[z, frames, h, w]`.
    pub fn push_host(
        &self,
        be: &B,
        st: &mut VaeStream<B>,
        latent: &[f32],
        frames: usize,
        h: usize,
        w: usize,
    ) -> Result<VaeFrames<B>> {
        let n = self.cfg.z_dim * frames * h * w;
        if latent.len() != n || n == 0 {
            return Err(Error::Geometry(format!(
                "latent has {} values, [{}, {frames}, {h}, {w}] needs {n}",
                latent.len(),
                self.cfg.z_dim
            )));
        }
        Ok(self.push(be, st, &be.upload(latent), frames, h, w))
    }

    /// The whole video at once (diffusers' `vae.decode` after the
    /// de-normalisation): `[3, 1 + 4 (frames − 1), h·f, w·f]` in `[-1, 1]`.
    pub fn decode(
        &self,
        be: &B,
        latent: &[f32],
        frames: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>> {
        let mut st = self.stream();
        Ok(self
            .push_host(be, &mut st, latent, frames, h, w)?
            .pixels(be))
    }

    /// One latent frame `[1, z, h, w]` (after `post_quant_conv`) through the
    /// decoder: `([t, out_channels, h·f/p, w·f/p], t)`, `t` 1 on the video's
    /// first frame (`first_chunk`), else the temporal factor.
    fn frame(
        &self,
        be: &B,
        caches: &mut Caches<B>,
        x: &B::Buf,
        first: bool,
        h: usize,
        w: usize,
    ) -> (B::Buf, usize) {
        let d = self.conv_in.cout;
        let x = causal(be, caches, &self.conv_in, x, 1, h, w, None);
        let x = resnet(be, caches, &self.mid[0], &x, 1, h, w);
        let x = attention(be, &self.attn, &x, 1, d, h, w);
        let mut x = resnet(be, caches, &self.mid[1], &x, 1, h, w);
        let (mut t, mut h, mut w) = (1, h, w);
        for u in &self.ups {
            let s = u.shape;
            let mut y = None::<B::Buf>;
            for r in &u.resnets {
                let prev = y.take();
                y = Some(resnet(be, caches, r, prev.as_ref().unwrap_or(&x), t, h, w));
            }
            let mut y = y.expect("an up block has resnets");
            let mut yt = t;
            if let Some(tc) = &u.time {
                (y, yt) = Self::time_up(be, caches, tc, y, t, h, w);
            }
            let (mut yh, mut yw) = (h, w);
            if let Some(sp) = &u.spatial {
                let shape = ConvShape {
                    frames: yt,
                    cin_a: s.cout,
                    cin_b: 0,
                    cout: s.rout,
                    h,
                    w,
                    upsample: true,
                    k: 3,
                };
                let o = be.alloc(shape.out_len());
                be.conv2d(&y, None, &shape, &sp.w, Some(&sp.b), ConvEpilogue::None, &o);
                (y, yh, yw) = (o, 2 * h, 2 * w);
            }
            if let Some(repeats) = s.dup {
                // y += DupUp3D(x): on the video's first chunk its first
                // `ft − 1` frames are dropped, as the time upsample passed
                // the frame through.
                let drop = if first { s.ft - 1 } else { 0 };
                assert_eq!(t * s.ft - drop, yt, "DupUp3D frames");
                let o = be.alloc(yt * s.cout * yh * yw);
                be.dup_up3d(
                    &x,
                    s.cin,
                    t,
                    h,
                    w,
                    (s.ft, 2, 2),
                    repeats,
                    drop,
                    Some(&y),
                    &o,
                );
                y = o;
            }
            (x, t, h, w) = (y, yt, yh, yw);
        }
        let c = self.norm_out_dim();
        let n = be.alloc(t * c * h * w);
        be.channel_norm(&x, t, c, h * w, Some(&self.norm_out), NORM_EPS, true, &n);
        drop(x);
        (causal(be, caches, &self.conv_out, &n, t, h, w, None), t)
    }

    fn norm_out_dim(&self) -> usize {
        self.conv_out.cin
    }

    /// The time half of `WanResample("upsample3d")`: on its first visit the
    /// frames pass through (`"Rep"`); afterwards the causal `c → 2c` conv,
    /// whose two halves are the even and odd output frames — on a
    /// frame-major `[t, 2c, h, w]` that interleave is the layout itself,
    /// `[2t, c, h, w]`.
    fn time_up(
        be: &B,
        caches: &mut Caches<B>,
        c: &Conv<B>,
        x: B::Buf,
        t: usize,
        h: usize,
        w: usize,
    ) -> (B::Buf, usize) {
        let (slot, cache) = caches.take();
        if let Slot::Empty = cache {
            caches.put(slot, Slot::Mark);
            return (x, t);
        }
        let (o, nc) = causal_with(be, cache, c, &x, t, h, w, None);
        caches.put(slot, nc);
        (o, 2 * t)
    }
}
