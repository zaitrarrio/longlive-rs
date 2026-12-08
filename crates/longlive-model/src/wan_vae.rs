//! The Wan 2.2 VAE **encoder** (diffusers 0.43.0 `AutoencoderKLWan` with the
//! Wan2.2-TI2V-5B config: `is_residual`, `patch_size` 2, `z_dim` 48, ×4 in
//! time, ×16 in space), so pictures become LongLive 2.0 latents on the device:
//!
//! * [`WanVaeEncoder::image_latent`]: the I2V conditioning latent exactly as
//!   `scripts/encode_image_wan22.py` makes it (torch bilinear antialias to the
//!   canvas, [-1, 1], posterior mean, `(μ − mean) / std`), `[48, 1, h, w]`;
//! * [`WanVaeEncoder::memory_block`]: Agentic LongLive's memory picture
//!   (`backends/longlive.py` `encode_image`: PIL `ImageOps.fit` with LANCZOS,
//!   held still for 29 pixel frames, `(μ − mean) · (1 / std)`), one block of
//!   8 latent frames `[48, 8, h, w]`.
//!
//! ```text
//! patchify 2×2 (channel c·4 + pw·2 + ph) → conv_in (causal 3³)
//! 4 down blocks: x' = resnets(x) [→ spatial conv /2 → time conv /2] + AvgDown3D(x)
//! mid: resnet → attention (one head, per frame) → resnet
//! RMS norm, SiLU → conv_out (causal 3³) → quant_conv (1³) → μ = first z_dim channels
//! resnet(x) = conv2(silu(norm2(conv1(silu(norm1(x)))))) + shortcut(x)
//! ```
//!
//! The clip is encoded as diffusers does it: the first frame, then chunks of
//! four, every causal conv carrying its last two input frames to the next
//! chunk (`feat_cache`) and every time downsample its last frame (on the
//! first chunk it passes the frame through unconvolved). Activations are
//! stored frame-major (`[t, c, h, w]`), so a cache is one contiguous copy and
//! device memory is bounded by a chunk whatever the clip length.
//!
//! The config ([`WanVaeConfig`]), the causal-conv caches and the resnet /
//! attention blocks are shared with the decoder ([`crate::wan_vae_decoder`]),
//! which also takes the Wan 2.1 layout.

use crate::resize::{Rgb8, i2v_pixels, memory_pixels};
use longlive_core::{
    Error, Result,
    backend::{Act, Backend, Conv3dShape, ConvEpilogue, avg_down_pad},
    weights::{SafetensorsDir, WeightSource, missing},
};
use std::path::Path;

/// diffusers' `AutoencoderKLWan` config (`vae/config.json`), both layouts:
/// Wan 2.1 (`z_dim` 16, plain resnets, no patch) and Wan 2.2 (`is_residual`,
/// `patch_size` 2, `z_dim` 48, a wider decoder). Keys a config leaves out
/// take diffusers' defaults (the Wan 2.1 `config.json` has no `is_residual`,
/// `in_channels`, `out_channels`, `patch_size` or `decoder_base_dim`).
#[derive(Debug, Clone, PartialEq)]
pub struct WanVaeConfig {
    pub base_dim: usize,
    /// The decoder's base width (`decoder_base_dim`, default `base_dim`).
    pub decoder_base_dim: usize,
    pub z_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    /// One flag per down block but the last (the decoder's are reversed).
    pub temperal_downsample: Vec<bool>,
    /// Wan 2.2: residual down / up blocks with `AvgDown3D` / `DupUp3D`
    /// shortcuts.
    pub is_residual: bool,
    /// Channels after the patchify: `3 · patch_size²`.
    pub in_channels: usize,
    /// The decoder's output channels before the unpatchify: `3 · patch_size²`.
    pub out_channels: usize,
    /// 1 when the config has none.
    pub patch_size: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl WanVaeConfig {
    /// diffusers' `config.json`; a structure this module does not implement
    /// (attention in the down / up blocks, another temporal factor) is an
    /// error.
    pub fn from_json(text: &str) -> Result<Self> {
        let bad = |m: String| Error::Weights(format!("vae config.json: {m}"));
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| bad(format!("not JSON: {e}")))?;
        let num = |k: &str| -> Result<usize> {
            v.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| bad(format!("`{k}` missing or not an integer")))
        };
        // An optional integer: absent or null takes diffusers' default.
        let opt = |k: &str| -> Result<Option<usize>> {
            match v.get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(x) => x
                    .as_u64()
                    .map(|u| Some(u as usize))
                    .ok_or_else(|| bad(format!("`{k}` is not an integer"))),
            }
        };
        let floats = |k: &str| -> Result<Vec<f32>> {
            v.get(k)
                .and_then(|x| x.as_array())
                .and_then(|a| a.iter().map(|x| x.as_f64().map(|f| f as f32)).collect())
                .ok_or_else(|| bad(format!("`{k}` missing or not a list of numbers")))
        };
        if v.get("attn_scales")
            .and_then(|x| x.as_array())
            .is_some_and(|a| !a.is_empty())
        {
            return Err(bad("`attn_scales` is not empty: unsupported".into()));
        }
        let is_residual = match v.get("is_residual") {
            None | Some(serde_json::Value::Null) => false,
            Some(x) => x
                .as_bool()
                .ok_or_else(|| bad("`is_residual` is not a boolean".into()))?,
        };
        let dim_mult: Vec<usize> = v
            .get("dim_mult")
            .and_then(|x| x.as_array())
            .and_then(|a| a.iter().map(|x| x.as_u64().map(|u| u as usize)).collect())
            .ok_or_else(|| bad("`dim_mult` missing".into()))?;
        let temperal_downsample: Vec<bool> = v
            .get("temperal_downsample")
            .and_then(|x| x.as_array())
            .and_then(|a| a.iter().map(|x| x.as_bool()).collect())
            .ok_or_else(|| bad("`temperal_downsample` missing".into()))?;
        let base_dim = num("base_dim")?;
        let cfg = Self {
            base_dim,
            decoder_base_dim: opt("decoder_base_dim")?.unwrap_or(base_dim),
            z_dim: num("z_dim")?,
            num_res_blocks: num("num_res_blocks")?,
            is_residual,
            in_channels: opt("in_channels")?.unwrap_or(3),
            out_channels: opt("out_channels")?.unwrap_or(3),
            patch_size: opt("patch_size")?.unwrap_or(1),
            latents_mean: floats("latents_mean")?,
            latents_std: floats("latents_std")?,
            dim_mult,
            temperal_downsample,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// A small random-weight Wan 2.2-layout model for the checker: `base_dim`
    /// 8 gives a 32-wide mid block, 40 a 160-wide one (the wide attention
    /// heads). The decoder has the encoder's width.
    pub fn tiny(base_dim: usize, z_dim: usize) -> Self {
        Self {
            base_dim,
            decoder_base_dim: base_dim,
            z_dim,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temperal_downsample: vec![false, true, true],
            is_residual: true,
            in_channels: 12,
            out_channels: 12,
            patch_size: 2,
            latents_mean: (0..z_dim).map(|i| 0.1 * i as f32 - 0.2).collect(),
            latents_std: (0..z_dim).map(|i| 0.5 + 0.1 * i as f32).collect(),
        }
    }

    /// [`WanVaeConfig::tiny`] in the Wan 2.1 layout (plain resnets, no patch,
    /// ×8 in space).
    pub fn tiny_wan21(base_dim: usize, z_dim: usize) -> Self {
        Self {
            is_residual: false,
            in_channels: 3,
            out_channels: 3,
            patch_size: 1,
            ..Self::tiny(base_dim, z_dim)
        }
    }

    /// What both halves need.
    pub(crate) fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::Weights(format!("vae config: {m}")));
        let n = self.dim_mult.len();
        if n < 1 || self.temperal_downsample.len() + 1 < n {
            return bad(format!(
                "{} down blocks but {} temporal flags",
                n,
                self.temperal_downsample.len()
            ));
        }
        let pp = 3 * self.patch_size * self.patch_size;
        if self.patch_size == 0 || self.in_channels != pp || self.out_channels != pp {
            return bad(format!(
                "in_channels {} / out_channels {} are not 3 · patch_size² (patch {})",
                self.in_channels, self.out_channels, self.patch_size
            ));
        }
        if self.latents_mean.len() != self.z_dim || self.latents_std.len() != self.z_dim {
            return bad(format!(
                "latents_mean / latents_std have {} / {} entries, z_dim {}",
                self.latents_mean.len(),
                self.latents_std.len(),
                self.z_dim
            ));
        }
        if self.temporal_factor() != 4 {
            return bad(format!(
                "temporal factor {} (diffusers runs 1 + 4k frames in chunks of 4)",
                self.temporal_factor()
            ));
        }
        if self.base_dim == 0 || self.decoder_base_dim == 0 || self.num_res_blocks == 0 {
            return bad("a zero width, or no resnets".into());
        }
        Ok(())
    }

    /// The encoder's extra conditions: only the Wan 2.2 (residual) encoder
    /// is implemented.
    fn validate_encoder(&self) -> Result<()> {
        self.validate()?;
        let bad = |m: String| Err(Error::Weights(format!("vae config: {m}")));
        if !self.is_residual {
            return bad(
                "`is_residual` is not true: only the Wan 2.2 VAE (TI2V-5B) encoder is implemented"
                    .into(),
            );
        }
        for (i, b) in self.blocks().iter().enumerate() {
            if (b.cin * b.ft * b.fs * b.fs) % b.cout != 0 {
                return bad(format!("down block {i}: AvgDown3D does not divide"));
            }
        }
        Ok(())
    }

    /// `[base · 1] + base · dim_mult`.
    fn dims(&self) -> Vec<usize> {
        std::iter::once(self.base_dim)
            .chain(self.dim_mult.iter().map(|m| m * self.base_dim))
            .collect()
    }

    fn blocks(&self) -> Vec<BlockShape> {
        let dims = self.dims();
        let n = self.dim_mult.len();
        (0..n)
            .map(|i| {
                let down = i != n - 1;
                BlockShape {
                    cin: dims[i],
                    cout: dims[i + 1],
                    fs: if down { 2 } else { 1 },
                    ft: if down && self.temperal_downsample[i] {
                        2
                    } else {
                        1
                    },
                }
            })
            .collect()
    }

    /// Pixels per latent along each spatial axis (16 for Wan 2.2, 8 for 2.1).
    pub fn spatial_factor(&self) -> usize {
        self.patch_size << (self.dim_mult.len() - 1)
    }

    pub fn temporal_factor(&self) -> usize {
        self.blocks().iter().map(|b| b.ft).product()
    }

    /// Latent frames for `t` pixel frames (`1 + (t − 1) / 4`; diffusers drops
    /// the frames past the last whole chunk).
    pub fn latent_frames(&self, t: usize) -> usize {
        1 + (t.max(1) - 1) / self.temporal_factor()
    }

    /// Pixel frames decoded from `n ≥ 1` latent frames (`1 + 4 (n − 1)`).
    pub fn pixel_frames(&self, n: usize) -> usize {
        1 + self.temporal_factor() * n.max(1).saturating_sub(1)
    }

    fn mid_dim(&self) -> usize {
        *self.dims().last().expect("dims")
    }
}

#[derive(Debug, Clone, Copy)]
struct BlockShape {
    cin: usize,
    cout: usize,
    /// Temporal / spatial downsampling factors (1 or 2).
    ft: usize,
    fs: usize,
}

/// A manifest under construction: `(name, Diffusers shape)`.
pub(crate) type Manifest = Vec<(String, Vec<usize>)>;

/// `{name}.weight` `[cout, cin, k…]` and `{name}.bias` `[cout]`.
pub(crate) fn push_conv(v: &mut Manifest, name: &str, cout: usize, cin: usize, k: &[usize]) {
    let mut s = vec![cout, cin];
    s.extend_from_slice(k);
    v.push((format!("{name}.weight"), s));
    v.push((format!("{name}.bias"), vec![cout]));
}

/// A `WanResidualBlock`'s tensors.
pub(crate) fn push_res(v: &mut Manifest, p: &str, cin: usize, cout: usize) {
    v.push((format!("{p}.norm1.gamma"), vec![cin, 1, 1, 1]));
    push_conv(v, &format!("{p}.conv1"), cout, cin, &[3, 3, 3]);
    v.push((format!("{p}.norm2.gamma"), vec![cout, 1, 1, 1]));
    push_conv(v, &format!("{p}.conv2"), cout, cout, &[3, 3, 3]);
    if cin != cout {
        push_conv(v, &format!("{p}.conv_shortcut"), cout, cin, &[1, 1, 1]);
    }
}

/// A `WanMidBlock` (`p` = `encoder.mid_block` / `decoder.mid_block`).
pub(crate) fn push_mid(v: &mut Manifest, p: &str, d: usize) {
    push_res(v, &format!("{p}.resnets.0"), d, d);
    v.push((format!("{p}.attentions.0.norm.gamma"), vec![d, 1, 1]));
    push_conv(v, &format!("{p}.attentions.0.to_qkv"), 3 * d, d, &[1, 1]);
    push_conv(v, &format!("{p}.attentions.0.proj"), d, d, &[1, 1]);
    push_res(v, &format!("{p}.resnets.1"), d, d);
}

/// Every tensor the encoder reads, with its Diffusers shape.
pub fn encoder_manifest(cfg: &WanVaeConfig) -> Vec<(String, Vec<usize>)> {
    let mut v = Manifest::new();
    let dims = cfg.dims();
    push_conv(
        &mut v,
        "encoder.conv_in",
        dims[0],
        cfg.in_channels,
        &[3, 3, 3],
    );
    for (i, b) in cfg.blocks().iter().enumerate() {
        let mut cin = b.cin;
        for r in 0..cfg.num_res_blocks {
            push_res(
                &mut v,
                &format!("encoder.down_blocks.{i}.resnets.{r}"),
                cin,
                b.cout,
            );
            cin = b.cout;
        }
        if b.fs == 2 {
            let p = format!("encoder.down_blocks.{i}.downsampler");
            push_conv(&mut v, &format!("{p}.resample.1"), b.cout, b.cout, &[3, 3]);
            if b.ft == 2 {
                push_conv(
                    &mut v,
                    &format!("{p}.time_conv"),
                    b.cout,
                    b.cout,
                    &[3, 1, 1],
                );
            }
        }
    }
    let d = cfg.mid_dim();
    push_mid(&mut v, "encoder.mid_block", d);
    v.push(("encoder.norm_out.gamma".into(), vec![d, 1, 1, 1]));
    push_conv(&mut v, "encoder.conv_out", 2 * cfg.z_dim, d, &[3, 3, 3]);
    push_conv(
        &mut v,
        "quant_conv",
        2 * cfg.z_dim,
        2 * cfg.z_dim,
        &[1, 1, 1],
    );
    v
}

/// `WanRMS_norm`'s `F.normalize` floors the norm at 1e-12; as an `eps` on
/// the mean square that is 1e-24 · c, far below any real activation.
pub(crate) const NORM_EPS: f32 = 1e-24;

/// A conv's weight `[cout, cin·k…]` and bias.
pub(crate) struct Conv<B: Backend> {
    pub w: B::Weight,
    pub b: B::Buf,
    pub cin: usize,
    pub cout: usize,
    /// `(kt, kh, kw)` (a 2-D conv's `kt` is 1).
    pub k: (usize, usize, usize),
}

pub(crate) struct ResBlock<B: Backend> {
    norm1: B::Buf,
    conv1: Conv<B>,
    norm2: B::Buf,
    conv2: Conv<B>,
    shortcut: Option<Conv<B>>,
}

pub(crate) struct Attn<B: Backend> {
    norm: B::Buf,
    q: B::Weight,
    k: B::Weight,
    v: B::Weight,
    qb: B::Buf,
    kb: B::Buf,
    vb: B::Buf,
    proj: B::Weight,
    proj_b: B::Buf,
}

/// Loads the shared pieces from a [`WeightSource`] onto a backend.
pub(crate) struct Loader<'a, B: Backend> {
    pub be: &'a B,
    pub src: &'a dyn WeightSource,
}

impl<B: Backend> Loader<'_, B> {
    pub fn conv(&self, name: &str, cout: usize, cin: usize, k: &[usize]) -> Result<Conv<B>> {
        let mut s = vec![cout, cin];
        s.extend_from_slice(k);
        let w = self.src.get(&format!("{name}.weight"), &s)?;
        let b = self.src.get(&format!("{name}.bias"), &[cout])?;
        Ok(self.conv_from(&w, &b, cin, k))
    }

    /// A conv from host weights `[cout, cin·k…]` and bias `[cout]` (`k` is
    /// `[kt, kh, kw]`, `[kh, kw]` or `[k]` for a pointwise conv).
    pub fn conv_from(&self, w: &[f32], b: &[f32], cin: usize, k: &[usize]) -> Conv<B> {
        let cout = b.len();
        let k = match *k {
            [kt, kh, kw] => (kt, kh, kw),
            [kh, kw] => (1, kh, kw),
            _ => (1, 1, 1),
        };
        Conv {
            w: self.be.weight(w, cout, w.len() / cout),
            b: self.be.upload(b),
            cin,
            cout,
            k,
        }
    }

    pub fn gamma(&self, name: &str, c: usize) -> Result<B::Buf> {
        Ok(self.be.upload(&self.src.get(name, &[c])?))
    }

    pub fn res(&self, p: &str, cin: usize, cout: usize) -> Result<ResBlock<B>> {
        Ok(ResBlock {
            norm1: self.gamma(&format!("{p}.norm1.gamma"), cin)?,
            conv1: self.conv(&format!("{p}.conv1"), cout, cin, &[3, 3, 3])?,
            norm2: self.gamma(&format!("{p}.norm2.gamma"), cout)?,
            conv2: self.conv(&format!("{p}.conv2"), cout, cout, &[3, 3, 3])?,
            shortcut: if cin != cout {
                Some(self.conv(&format!("{p}.conv_shortcut"), cout, cin, &[1, 1, 1])?)
            } else {
                None
            },
        })
    }

    /// A mid block (`p` = `encoder.mid_block` / `decoder.mid_block`): its two
    /// resnets and the attention between them.
    pub fn mid(&self, p: &str, d: usize) -> Result<([ResBlock<B>; 2], Attn<B>)> {
        let a = format!("{p}.attentions.0");
        let qkv = self.src.get(&format!("{a}.to_qkv.weight"), &[3 * d, d])?;
        let qkv_b = self.src.get(&format!("{a}.to_qkv.bias"), &[3 * d])?;
        let be = self.be;
        let part = |i: usize| be.weight(&qkv[i * d * d..][..d * d], d, d);
        let part_b = |i: usize| be.upload(&qkv_b[i * d..][..d]);
        let attn = Attn {
            norm: self.gamma(&format!("{a}.norm.gamma"), d)?,
            q: part(0),
            k: part(1),
            v: part(2),
            qb: part_b(0),
            kb: part_b(1),
            vb: part_b(2),
            proj: be.weight(&self.src.get(&format!("{a}.proj.weight"), &[d, d])?, d, d),
            proj_b: be.upload(&self.src.get(&format!("{a}.proj.bias"), &[d])?),
        };
        let res = [
            self.res(&format!("{p}.resnets.0"), d, d)?,
            self.res(&format!("{p}.resnets.1"), d, d)?,
        ];
        Ok((res, attn))
    }
}

/// One causal conv's time cache (diffusers' `feat_cache[idx]`).
pub(crate) enum Slot<B: Backend> {
    /// Not visited yet (`None`).
    Empty,
    /// Visited once and passed through (the decoder's time upsample on the
    /// first chunk, diffusers' `"Rep"`): the next visit convolves with zeros
    /// in front, like an empty cache.
    Mark,
    /// The last input frames, frame-major, and how many.
    Frames(B::Buf, usize),
}

/// The per-conv time caches of one encode or decode (`_enc_feat_map` /
/// `_feat_map`), visited in the same order on every chunk.
pub(crate) struct Caches<B: Backend> {
    slots: Vec<Slot<B>>,
    next: usize,
}

impl<B: Backend> Caches<B> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            next: 0,
        }
    }

    /// The start of a chunk: slots are visited from the first again.
    pub fn rewind(&mut self) {
        self.next = 0;
    }

    pub fn take(&mut self) -> (usize, Slot<B>) {
        let i = self.next;
        self.next += 1;
        if self.slots.len() <= i {
            self.slots.resize_with(i + 1, || Slot::Empty);
        }
        (i, std::mem::replace(&mut self.slots[i], Slot::Empty))
    }

    pub fn put(&mut self, i: usize, s: Slot<B>) {
        self.slots[i] = s;
    }
}

/// A causal conv over `x` `[t, cin, h, w]` (kernel `(kt, kh, kw)`, stride
/// 1, `kh / 2`, `kw / 2` zeros on the spatial sides) with `cache`'s frames
/// in front (zeros up to `kt − 1` frames where there are fewer); returns the
/// output and the new cache, the last two frames of `cat[cache, x]`
/// (diffusers' `CACHE_T`: its `cat[last cached frame, x]` when `x` has one
/// frame is the same thing).
#[allow(clippy::too_many_arguments)]
pub(crate) fn causal_with<B: Backend>(
    be: &B,
    cache: Slot<B>,
    c: &Conv<B>,
    x: &B::Buf,
    t: usize,
    h: usize,
    w: usize,
    ep: Option<&B::Buf>,
) -> (B::Buf, Slot<B>) {
    let plane = c.cin * h * w;
    let (joined, pf) = match cache {
        Slot::Frames(cb, pf) => {
            let j = be.alloc((pf + t) * plane);
            be.copy(&cb, 0, &j, 0, pf * plane);
            be.copy(x, 0, &j, pf * plane, t * plane);
            (Some(j), pf)
        }
        Slot::Empty | Slot::Mark => (None, 0),
    };
    let input = joined.as_ref().unwrap_or(x);
    let tt = pf + t;
    let keep = tt.min(2);
    let nc = be.alloc(keep * plane);
    be.copy(input, (tt - keep) * plane, &nc, 0, keep * plane);
    let (kt, kh, kw) = c.k;
    let s = Conv3dShape {
        cin: c.cin,
        cout: c.cout,
        t: tt,
        h,
        w,
        k: c.k,
        stride: (1, 1, 1),
        pad_t: (kt - 1 - pf, 0),
        pad_h: (kh / 2, kh / 2),
        pad_w: (kw / 2, kw / 2),
    };
    let out = be.alloc(s.out_len());
    let epi = match ep {
        Some(r) => ConvEpilogue::Add(r),
        None => ConvEpilogue::None,
    };
    be.conv3d(input, &s, &c.w, Some(&c.b), epi, &out);
    (out, Slot::Frames(nc, keep))
}

/// [`causal_with`] on the next slot of `caches`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn causal<B: Backend>(
    be: &B,
    caches: &mut Caches<B>,
    c: &Conv<B>,
    x: &B::Buf,
    t: usize,
    h: usize,
    w: usize,
    ep: Option<&B::Buf>,
) -> B::Buf {
    let (slot, cache) = caches.take();
    let (out, nc) = causal_with(be, cache, c, x, t, h, w, ep);
    caches.put(slot, nc);
    out
}

/// A 1×1×1 conv over `t` frames (it needs no cache).
pub(crate) fn pointwise<B: Backend>(
    be: &B,
    c: &Conv<B>,
    x: &B::Buf,
    t: usize,
    h: usize,
    w: usize,
) -> B::Buf {
    let s = Conv3dShape {
        k: (1, 1, 1),
        pad_t: (0, 0),
        pad_h: (0, 0),
        pad_w: (0, 0),
        ..Conv3dShape::causal(c.cin, c.cout, t, h, w, 1)
    };
    let o = be.alloc(s.out_len());
    be.conv3d(x, &s, &c.w, Some(&c.b), ConvEpilogue::None, &o);
    o
}

/// `WanResidualBlock`: `conv2(silu(norm2(conv1(silu(norm1(x)))))) +
/// shortcut(x)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resnet<B: Backend>(
    be: &B,
    caches: &mut Caches<B>,
    r: &ResBlock<B>,
    x: &B::Buf,
    t: usize,
    h: usize,
    w: usize,
) -> B::Buf {
    let (cin, cout) = (r.conv1.cin, r.conv1.cout);
    let hw = h * w;
    let skip = r.shortcut.as_ref().map(|sc| pointwise(be, sc, x, t, h, w));
    let a = be.alloc(t * cin * hw);
    be.channel_norm(x, t, cin, hw, Some(&r.norm1), NORM_EPS, true, &a);
    let a = causal(be, caches, &r.conv1, &a, t, h, w, None);
    let b = be.alloc(t * cout * hw);
    be.channel_norm(&a, t, cout, hw, Some(&r.norm2), NORM_EPS, true, &b);
    drop(a);
    causal(
        be,
        caches,
        &r.conv2,
        &b,
        t,
        h,
        w,
        Some(skip.as_ref().unwrap_or(x)),
    )
}

/// `WanAttentionBlock`: per frame, RMS norm, one-head softmax attention
/// over the frame's `h·w` positions (`d`-wide), `proj`, plus the input.
pub(crate) fn attention<B: Backend>(
    be: &B,
    a: &Attn<B>,
    x: &B::Buf,
    t: usize,
    d: usize,
    h: usize,
    w: usize,
) -> B::Buf {
    let hw = h * w;
    let n = be.alloc(t * d * hw);
    be.channel_norm(x, t, d, hw, Some(&a.norm), NORM_EPS, false, &n);
    let out = be.alloc(t * d * hw);
    let frame = be.alloc(d * hw);
    let tok = be.alloc(hw * d);
    let (q, k, v, o, pr, y) = (
        be.alloc(hw * d),
        be.alloc(hw * d),
        be.alloc(hw * d),
        be.alloc(hw * d),
        be.alloc(hw * d),
        be.alloc(d * hw),
    );
    let res = be.alloc(d * hw);
    for f in 0..t {
        // [d, hw] → tokens [hw, d] (patchify with p = 1 is a transpose).
        be.copy(&n, f * d * hw, &frame, 0, d * hw);
        be.patchify(&frame, d, 1, h, w, 1, &tok);
        be.linear(&tok, 0, hw, &a.q, Some(&a.qb), Act::None, &q, 0);
        be.linear(&tok, 0, hw, &a.k, Some(&a.kb), Act::None, &k, 0);
        be.linear(&tok, 0, hw, &a.v, Some(&a.vb), Act::None, &v, 0);
        be.attention(&q, &k, &v, 1, hw, hw, d, &o);
        be.linear(&o, 0, hw, &a.proj, Some(&a.proj_b), Act::None, &pr, 0);
        be.unpatchify(&pr, d, 1, h, w, 1, &y);
        be.copy(x, f * d * hw, &res, 0, d * hw);
        be.lincomb(&frame, &[(1.0, &y), (1.0, &res)], d * hw);
        be.copy(&frame, 0, &out, f * d * hw, d * hw);
    }
    out
}

struct DownBlock<B: Backend> {
    shape: BlockShape,
    resnets: Vec<ResBlock<B>>,
    /// The 3×3 stride-2 spatial conv (after `ZeroPad2d((0, 1, 0, 1))`).
    spatial: Option<Conv<B>>,
    /// The 3×1×1 stride-2 time conv.
    time: Option<Conv<B>>,
}

pub struct WanVaeEncoder<B: Backend> {
    pub cfg: WanVaeConfig,
    conv_in: Conv<B>,
    downs: Vec<DownBlock<B>>,
    mid: [ResBlock<B>; 2],
    attn: Attn<B>,
    norm_out: B::Buf,
    conv_out: Conv<B>,
    /// The first `z_dim` rows of `quant_conv`: the posterior mean only.
    quant: Conv<B>,
}

impl<B: Backend> WanVaeEncoder<B> {
    /// A Diffusers `vae/` directory: `config.json` and the safetensors.
    pub fn load(be: &B, dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| Error::Weights(format!("{}: {e}", cfg_path.display())))?;
        let cfg = WanVaeConfig::from_json(&text)?;
        let src = SafetensorsDir::open(dir)?;
        Self::from_source(be, &src, cfg)
    }

    /// Every tensor of [`encoder_manifest`] must be in `src` (a missing key
    /// is an error, never a default).
    pub fn from_source(be: &B, src: &dyn WeightSource, cfg: WanVaeConfig) -> Result<Self> {
        cfg.validate_encoder()?;
        let manifest = encoder_manifest(&cfg);
        let gone = missing(src, &manifest);
        if !gone.is_empty() {
            return Err(Error::Weights(format!(
                "the Wan VAE encoder lacks {} tensors, e.g. {:?}",
                gone.len(),
                &gone[..gone.len().min(4)]
            )));
        }
        let l = Loader { be, src };
        let dims = cfg.dims();
        let conv_in = l.conv("encoder.conv_in", dims[0], cfg.in_channels, &[3, 3, 3])?;
        let mut downs = Vec::new();
        for (i, b) in cfg.blocks().into_iter().enumerate() {
            let mut resnets = Vec::new();
            let mut cin = b.cin;
            for r in 0..cfg.num_res_blocks {
                resnets.push(l.res(
                    &format!("encoder.down_blocks.{i}.resnets.{r}"),
                    cin,
                    b.cout,
                )?);
                cin = b.cout;
            }
            let p = format!("encoder.down_blocks.{i}.downsampler");
            let spatial = if b.fs == 2 {
                Some(l.conv(&format!("{p}.resample.1"), b.cout, b.cout, &[3, 3])?)
            } else {
                None
            };
            let time = if b.ft == 2 {
                Some(l.conv(&format!("{p}.time_conv"), b.cout, b.cout, &[3, 1, 1])?)
            } else {
                None
            };
            downs.push(DownBlock {
                shape: b,
                resnets,
                spatial,
                time,
            });
        }
        let d = cfg.mid_dim();
        let (mid, attn) = l.mid("encoder.mid_block", d)?;
        let z2 = 2 * cfg.z_dim;
        let qw = src.get("quant_conv.weight", &[z2, z2, 1, 1, 1])?;
        let qb = src.get("quant_conv.bias", &[z2])?;
        let z = cfg.z_dim;
        let quant = l.conv_from(&qw[..z * z2], &qb[..z], z2, &[1, 1, 1]);
        Ok(Self {
            norm_out: l.gamma("encoder.norm_out.gamma", d)?,
            conv_out: l.conv("encoder.conv_out", z2, d, &[3, 3, 3])?,
            conv_in,
            downs,
            mid,
            attn,
            quant,
            cfg,
        })
    }

    /// The posterior mean of a video `[3, t, height, width]` in [-1, 1]:
    /// `[z_dim, 1 + (t − 1) / 4, height / 16, width / 16]` (frames past the
    /// last whole chunk of 4 are dropped, as diffusers does).
    pub fn encode(
        &self,
        be: &B,
        video: &[f32],
        t: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        if video.len() != 3 * t * height * width {
            return Err(Error::Geometry(format!(
                "video has {} values, [3, {t}, {height}, {width}] needs {}",
                video.len(),
                3 * t * height * width
            )));
        }
        let plane = height * width;
        self.encode_with(be, t, height, width, |f, dst| {
            for c in 0..3 {
                dst[c * plane..][..plane].copy_from_slice(&video[(c * t + f) * plane..][..plane]);
            }
        })
    }

    /// [`WanVaeEncoder::encode`] with the frames produced on demand:
    /// `frame(i, dst)` writes pixel frame `i` as `[3, height, width]`.
    pub fn encode_with(
        &self,
        be: &B,
        t: usize,
        height: usize,
        width: usize,
        mut frame: impl FnMut(usize, &mut [f32]),
    ) -> Result<Vec<f32>> {
        let sf = self.cfg.spatial_factor();
        if t == 0
            || height == 0
            || width == 0
            || !height.is_multiple_of(sf)
            || !width.is_multiple_of(sf)
        {
            return Err(Error::Geometry(format!(
                "Wan VAE input {width}x{height}x{t}: sides must be non-zero multiples of {sf}"
            )));
        }
        let p = self.cfg.patch_size;
        let (h, w) = (height / p, width / p);
        let (lh, lw) = (height / sf, width / sf);
        let z = self.cfg.z_dim;
        let lt = self.cfg.latent_frames(t);
        let cin = self.cfg.in_channels;
        let mut out = vec![0f32; z * lt * lh * lw];
        let mut caches = Caches::<B>::new();
        let mut px = vec![0f32; 3 * height * width];
        let mut done = 0;
        for i in 0..lt {
            let (f0, tc) = if i == 0 { (0, 1) } else { (1 + 4 * (i - 1), 4) };
            // Patchify on the host: channel c·p² + pw·p + ph (diffusers'
            // `patchify` permutes (c, pw, ph)), frame-major.
            let mut x = vec![0f32; tc * cin * h * w];
            for f in 0..tc {
                frame(f0 + f, &mut px);
                let dst = &mut x[f * cin * h * w..][..cin * h * w];
                for c in 0..3 {
                    for ph in 0..p {
                        for pw in 0..p {
                            let ch = (c * p + pw) * p + ph;
                            for y in 0..h {
                                for xx in 0..w {
                                    dst[(ch * h + y) * w + xx] =
                                        px[(c * height + y * p + ph) * width + xx * p + pw];
                                }
                            }
                        }
                    }
                }
            }
            caches.rewind();
            let (mu, mt) = self.chunk(be, &mut caches, be.upload(&x), tc, h, w);
            let mu = be.download(&mu);
            // Frame-major chunk → channel-major output.
            for f in 0..mt {
                for c in 0..z {
                    out[(c * lt + done + f) * lh * lw..][..lh * lw]
                        .copy_from_slice(&mu[(f * z + c) * lh * lw..][..lh * lw]);
                }
            }
            done += mt;
        }
        assert_eq!(done, lt, "latent frames");
        Ok(out)
    }

    /// One chunk `[t, cin, h, w]` through the encoder and `quant_conv`:
    /// `([t', z, h / 8, w / 8], t')`.
    fn chunk(
        &self,
        be: &B,
        caches: &mut Caches<B>,
        x: B::Buf,
        t: usize,
        h: usize,
        w: usize,
    ) -> (B::Buf, usize) {
        let mut x = causal(be, caches, &self.conv_in, &x, t, h, w, None);
        let (mut t, mut h, mut w) = (t, h, w);
        for d in &self.downs {
            let s = d.shape;
            let mut y = None::<B::Buf>;
            for r in &d.resnets {
                let prev = y.take();
                y = Some(resnet(be, caches, r, prev.as_ref().unwrap_or(&x), t, h, w));
            }
            let mut y = y.expect("a down block has resnets");
            let (mut yt, mut yh, mut yw) = (t, h, w);
            if let Some(sp) = &d.spatial {
                let shape = Conv3dShape {
                    cin: s.cout,
                    cout: s.cout,
                    t,
                    h,
                    w,
                    k: (1, 3, 3),
                    stride: (1, 2, 2),
                    pad_t: (0, 0),
                    pad_h: (0, 1),
                    pad_w: (0, 1),
                };
                let o = be.alloc(shape.out_len());
                be.conv3d(&y, &shape, &sp.w, Some(&sp.b), ConvEpilogue::None, &o);
                (yh, yw) = (h / 2, w / 2);
                y = o;
            }
            if let Some(tc) = &d.time {
                (y, yt) = Self::time_down(be, caches, tc, y, yt, s.cout, yh, yw);
            }
            // x' = main + AvgDown3D(x): the shortcut's frames match the main
            // path's (one front zero frame on an odd chunk, as diffusers pads
            // each chunk).
            let group = s.cin * s.ft * s.fs * s.fs / s.cout;
            let ot = (t + avg_down_pad(t, s.ft)) / s.ft;
            assert_eq!(ot, yt, "AvgDown3D frames");
            let o = be.alloc(yt * s.cout * yh * yw);
            be.avg_down3d(&x, s.cin, t, h, w, (s.ft, s.fs, s.fs), group, Some(&y), &o);
            (x, t, h, w) = (o, yt, yh, yw);
        }
        let d = self.cfg.mid_dim();
        let x = resnet(be, caches, &self.mid[0], &x, t, h, w);
        let x = attention(be, &self.attn, &x, t, d, h, w);
        let x = resnet(be, caches, &self.mid[1], &x, t, h, w);
        let n = be.alloc(t * d * h * w);
        be.channel_norm(&x, t, d, h * w, Some(&self.norm_out), NORM_EPS, true, &n);
        let x = causal(be, caches, &self.conv_out, &n, t, h, w, None);
        (pointwise(be, &self.quant, &x, t, h, w), t)
    }

    /// The time half of `WanResample("downsample3d")`: the first chunk
    /// passes through and is cached; later chunks run the 3×1×1 stride-2
    /// conv over `cat[cached last frame, x]` and cache their last frame.
    #[allow(clippy::too_many_arguments)]
    fn time_down(
        be: &B,
        caches: &mut Caches<B>,
        c: &Conv<B>,
        x: B::Buf,
        t: usize,
        ch: usize,
        h: usize,
        w: usize,
    ) -> (B::Buf, usize) {
        let plane = ch * h * w;
        let (slot, cache) = caches.take();
        let last = be.alloc(plane);
        be.copy(&x, (t - 1) * plane, &last, 0, plane);
        caches.put(slot, Slot::Frames(last, 1));
        let Slot::Frames(prev, _) = cache else {
            return (x, t);
        };
        let j = be.alloc((1 + t) * plane);
        be.copy(&prev, 0, &j, 0, plane);
        be.copy(&x, 0, &j, plane, t * plane);
        let s = Conv3dShape {
            cin: ch,
            cout: ch,
            t: 1 + t,
            h,
            w,
            k: (3, 1, 1),
            stride: (2, 1, 1),
            pad_t: (0, 0),
            pad_h: (0, 0),
            pad_w: (0, 0),
        };
        let (ot, _, _) = s.out_dims();
        let o = be.alloc(s.out_len());
        be.conv3d(&j, &s, &c.w, Some(&c.b), ConvEpilogue::None, &o);
        (o, ot)
    }

    /// The I2V conditioning latent of a picture on a `width × height` canvas
    /// (multiples of 16 — of 32 for LongLive 2.0's 2×2 DiT patch), exactly
    /// `scripts/encode_image_wan22.py`: `[z, 1, height / 16, width / 16]`,
    /// `(μ − latents_mean) / latents_std`.
    pub fn image_latent(
        &self,
        be: &B,
        img: &Rgb8,
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>> {
        let x = i2v_pixels(img, width, height);
        let mut mu = self.encode(be, &x, 1, height, width)?;
        self.normalize(&mut mu, false);
        Ok(mu)
    }

    /// Agentic LongLive's memory picture on a `width × height` canvas:
    /// [`crate::resize::pil_fit_lanczos`], `v / 127.5 − 1`, held still for
    /// `frames` pixel frames (29: one 8-latent block), encoded, `(μ − mean) ·
    /// (1 / std)`: `[z, 1 + (frames − 1) / 4, height / 16, width / 16]`.
    pub fn memory_block(
        &self,
        be: &B,
        img: &Rgb8,
        width: usize,
        height: usize,
        frames: usize,
    ) -> Result<Vec<f32>> {
        let x = memory_pixels(img, width, height);
        let mut mu = self.encode_with(be, frames, height, width, |_, dst| {
            dst.copy_from_slice(&x);
        })?;
        self.normalize(&mut mu, true);
        Ok(mu)
    }

    /// `(μ − mean) / std` per channel of a channel-major latent, or
    /// `(μ − mean) · (1 / std)` (the release's `scale = [mean, 1 / std]`).
    fn normalize(&self, mu: &mut [f32], reciprocal: bool) {
        let z = self.cfg.z_dim;
        let per = mu.len() / z;
        for (c, chunk) in mu.chunks_mut(per).enumerate() {
            let (m, s) = (self.cfg.latents_mean[c], self.cfg.latents_std[c]);
            let inv = 1.0 / s;
            for v in chunk {
                *v = if reciprocal {
                    (*v - m) * inv
                } else {
                    (*v - m) / s
                };
            }
        }
    }
}
