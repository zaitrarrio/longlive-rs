//! The op vocabulary every backend implements.
//!
//! It is deliberately *fused* and deliberately small: each op is one kernel on
//! a GPU, and the set is exactly what a FastWan DMD step plus a TAEHV decode
//! needs — nothing a general tensor library would add. Shapes are passed as
//! integers, never stored; buffers are flat and contiguous.
//!
//! Activation precision is the backend's business (`f32` on CPU and WebGPU,
//! `bf16` on CUDA): [`Backend::upload`] / [`Backend::download`] convert at the
//! boundary and nothing above this trait sees a dtype.
//!
//! Aliasing rule: an output buffer never aliases an input, except the
//! arguments documented as *in place*.

/// A point in a backend's queue ([`Backend::mark`]).
pub trait Mark: Send + Sync {
    /// Whether everything queued before the mark has finished (never blocks).
    fn done(&self) -> bool;
    /// Block until [`Mark::done`].
    fn wait(&self);
    /// Device seconds from `earlier` to this mark, both done; `None` when
    /// `earlier` is not this backend's.
    fn secs_since(&self, earlier: &dyn Mark) -> Option<f64>;
    fn as_any(&self) -> &dyn std::any::Any;
}

/// Epilogue activation of [`Backend::linear`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    None,
    /// `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))` (PyTorch `gelu(approximate="tanh")`).
    GeluTanh,
}

/// The norm half of a fused residual + LayerNorm.
#[derive(Debug, Clone, Copy)]
pub enum NormKind<'a, T> {
    /// `LN(x) · w + b` (Wan `norm2`, the cross-attention norm).
    Affine { w: &'a T, b: &'a T },
    /// `LN(x) · (1 + mods[scale]) + mods[shift]` (AdaLN, no affine).
    Mod { scale: usize, shift: usize },
}

/// How a modulation table is laid out: `[tables, slots, dim]`, row `r` of the
/// activation reading table `r / period`. [`ModLayout::ONE`] is the usual
/// single `[slots, dim]` table for every row; a per-frame table (LongLive
/// 2.0's I2V block, whose clean first frame runs at timestep 0 while the
/// rest denoise) has `period = tokens per frame`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModLayout {
    /// Rows per table; 0 = one table.
    pub period: usize,
    /// Rows of one table (6 for a block, 2 for the head).
    pub slots: usize,
}

impl ModLayout {
    pub const ONE: Self = Self {
        period: 0,
        slots: 0,
    };

    pub fn per_frame(tokens_per_frame: usize, slots: usize) -> Self {
        Self {
            period: tokens_per_frame,
            slots,
        }
    }

    /// Element offset of row `row`'s table.
    #[inline]
    pub fn table_offset(&self, row: usize, dim: usize) -> usize {
        if self.period == 0 {
            0
        } else {
            (row / self.period) * self.slots * dim
        }
    }
}

/// Epilogue of [`Backend::conv2d`], after the bias.
#[derive(Debug, Clone, Copy)]
pub enum ConvEpilogue<'a, T> {
    None,
    Relu,
    /// `relu(y + r)` with `r` shaped like the output (TAEHV MemBlock skip).
    AddRelu(&'a T),
    /// PReLU: `y ≥ 0 ? y : y · slope[c]`, one slope per output channel
    /// (Real-ESRGAN's compact upscaler). [`Backend::conv2d`] only.
    Prelu(&'a T),
    /// `y + r` with `r` shaped like the output (a ResNet skip: the Wan VAE's
    /// residual blocks). [`Backend::conv3d`] only.
    Add(&'a T),
}

/// [`Backend::pack_rgba8`]: `src` is `[skip + frames, 3·p², h, w]` (a
/// pixel-shuffled RGB map, as TAEHV and the upscaler end); the output is
/// `frames` images of `h·p/down × w·p/down` packed pixels. `down` (1, or a
/// divisor of `p`) averages each `down × down` block of the shuffled image
/// after the residual and clamp, before rounding: the ×2 upscale is the ×4
/// network followed by a 2×2 box filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackShape {
    /// Frames written (the first `skip` source frames are dropped).
    pub frames: usize,
    pub skip: usize,
    pub h: usize,
    pub w: usize,
    pub p: usize,
    pub down: usize,
}

impl PackShape {
    /// Output image height and width.
    pub fn out_hw(&self) -> (usize, usize) {
        assert!(
            self.down >= 1 && self.p % self.down == 0,
            "pack down {} must divide p {}",
            self.down,
            self.p
        );
        (self.h * self.p / self.down, self.w * self.p / self.down)
    }
    pub fn pixels(&self) -> usize {
        let (oh, ow) = self.out_hw();
        self.frames * oh * ow
    }
}

/// One packed pixel as [`Backend::pack_rgba8`] writes it: `R | G<<8 | B<<16
/// | 255<<24` from values in `[0, 1]`, the same rounding as the host paths it
/// replaced (`(clamp(v) · 255 + 0.5) as u8`).
pub fn pack_pixel(r: f32, g: f32, b: f32) -> u32 {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    q(r) | q(g) << 8 | q(b) << 16 | 0xff00_0000
}

/// The bytes of a downloaded [`Backend::alloc_words`] buffer: each f32's bit
/// pattern is one packed pixel, so this is RGBA, 4 bytes per pixel. On a
/// little-endian target (every one this runs on) that is a plain copy.
pub fn rgba8_bytes(words: &[f32]) -> Vec<u8> {
    if cfg!(target_endian = "little") {
        let mut out = vec![0u8; words.len() * 4];
        // SAFETY: `out` holds exactly `words.len() * 4` bytes, the regions do
        // not overlap, and any bit pattern is a valid u8.
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, out.as_mut_ptr(), out.len())
        };
        out
    } else {
        words
            .iter()
            .flat_map(|w| w.to_bits().to_le_bytes())
            .collect()
    }
}

/// RGBA → RGB (drops alpha); large frames are split across the cores.
pub fn rgba_to_rgb(rgba: &[u8]) -> Vec<u8> {
    let px = rgba.len() / 4;
    let mut out = vec![0u8; px * 3];
    let conv = |src: &[u8], dst: &mut [u8]| {
        for (d, s) in dst.chunks_exact_mut(3).zip(src.chunks_exact(4)) {
            d.copy_from_slice(&s[..3]);
        }
    };
    let threads = if cfg!(target_arch = "wasm32") {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16)
    };
    if threads <= 1 || px < 1 << 16 {
        conv(rgba, &mut out);
    } else {
        let per = px.div_ceil(threads);
        std::thread::scope(|sc| {
            for (s, d) in rgba.chunks(per * 4).zip(out.chunks_mut(per * 3)) {
                sc.spawn(move || conv(s, d));
            }
        });
    }
    out
}

/// A 2-D convolution over `frames` independent images, NCHW, stride 1,
/// "same" padding (`k / 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvShape {
    pub frames: usize,
    /// Channels read from the first input.
    pub cin_a: usize,
    /// Channels read from the optional second input, concatenated after the
    /// first (`cat([a, b], dim=1)` without materialising it).
    pub cin_b: usize,
    pub cout: usize,
    /// Input height / width as stored.
    pub h: usize,
    pub w: usize,
    /// Read the inputs through a nearest ×2 upsample (output is `2h × 2w`),
    /// without materialising the upsampled tensor.
    pub upsample: bool,
    /// 1 or 3.
    pub k: usize,
}

impl ConvShape {
    pub fn cin(&self) -> usize {
        self.cin_a + self.cin_b
    }
    pub fn out_hw(&self) -> (usize, usize) {
        let s = if self.upsample { 2 } else { 1 };
        (self.h * s, self.w * s)
    }
    pub fn out_len(&self) -> usize {
        let (h, w) = self.out_hw();
        self.frames * self.cout * h * w
    }
    /// Reduction length of the implicit GEMM (`cin · k²`).
    pub fn k_len(&self) -> usize {
        self.cin() * self.k * self.k
    }
}

/// A 3-D convolution over one volume stored **frame-major**, `[t, cin, h,
/// w]` (so a run of frames is one contiguous range: the Wan VAE's causal time
/// cache is a plain copy): weight `[cout, cin·kt·kh·kw]` (the PyTorch Conv3d
/// weight flattened, `(ci, dt, dy, dx)` order), zero padding given per side,
/// strides per axis. The Wan VAE's causal convs pad the time axis in front
/// only ([`Conv3dShape::causal`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv3dShape {
    pub cin: usize,
    pub cout: usize,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    /// `(kt, kh, kw)`.
    pub k: (usize, usize, usize),
    /// `(st, sh, sw)`.
    pub stride: (usize, usize, usize),
    /// `(front, back)` zero frames.
    pub pad_t: (usize, usize),
    /// `(top, bottom)` zero rows.
    pub pad_h: (usize, usize),
    /// `(left, right)` zero columns.
    pub pad_w: (usize, usize),
}

impl Conv3dShape {
    /// `WanCausalConv3d(cin, cout, k, padding=k / 2)` without a cache: `k − 1`
    /// zero frames in front, `k / 2` zeros on every spatial side, stride 1.
    pub fn causal(cin: usize, cout: usize, t: usize, h: usize, w: usize, k: usize) -> Self {
        Self {
            cin,
            cout,
            t,
            h,
            w,
            k: (k, k, k),
            stride: (1, 1, 1),
            pad_t: (k - 1, 0),
            pad_h: (k / 2, k / 2),
            pad_w: (k / 2, k / 2),
        }
    }
    /// Reduction length (`cin · kt · kh · kw`), the weight's columns.
    pub fn k_len(&self) -> usize {
        self.cin * self.k.0 * self.k.1 * self.k.2
    }
    /// Output `(t, h, w)`.
    pub fn out_dims(&self) -> (usize, usize, usize) {
        let o = |n: usize, k: usize, s: usize, p: (usize, usize)| {
            assert!(n + p.0 + p.1 >= k, "conv3d: kernel {k} over {n} + {p:?}");
            (n + p.0 + p.1 - k) / s + 1
        };
        (
            o(self.t, self.k.0, self.stride.0, self.pad_t),
            o(self.h, self.k.1, self.stride.1, self.pad_h),
            o(self.w, self.k.2, self.stride.2, self.pad_w),
        )
    }
    pub fn in_len(&self) -> usize {
        self.cin * self.t * self.h * self.w
    }
    pub fn out_len(&self) -> usize {
        let (t, h, w) = self.out_dims();
        self.cout * t * h * w
    }
}

/// The front zero frames [`Backend::avg_down3d`] adds so `t` divides by the
/// temporal factor (diffusers `AvgDown3D`: `(f − t % f) % f`).
pub fn avg_down_pad(t: usize, ft: usize) -> usize {
    (ft - t % ft) % ft
}

/// [`Backend::dup_up3d`]'s output `(channels, frames, h, w)` for an input
/// `[t, c, h, w]`; panics on a shape the op does not take (the repeated
/// channels must split into `st·sh·sw` groups, and some frame must remain).
pub fn dup_up_dims(
    c: usize,
    t: usize,
    h: usize,
    w: usize,
    stride: (usize, usize, usize),
    repeats: usize,
    drop_front: usize,
) -> (usize, usize, usize, usize) {
    let (st, sh, sw) = stride;
    let f = st * sh * sw;
    assert!(
        f > 0 && repeats > 0 && (c * repeats).is_multiple_of(f),
        "dup_up3d: {c} channels × {repeats} do not split by {stride:?}"
    );
    assert!(
        t > 0 && drop_front < t * st,
        "dup_up3d: dropping {drop_front} of {} frames",
        t * st
    );
    (c * repeats / f, t * st - drop_front, h * sh, w * sw)
}

pub trait Backend {
    /// A flat device buffer of activations.
    type Buf;
    /// Device state of [`Backend::vsa_attention`] for one token grid: tile
    /// tables and the coarse-stage scratch.
    type Vsa;
    /// A `[rows, cols]` row-major matrix (`nn.Linear` layout: `[out, in]`) in
    /// the backend's storage precision.
    type Weight;

    fn name(&self) -> String;

    // ---- memory ----------------------------------------------------------
    /// Zero-filled.
    fn alloc(&self, len: usize) -> Self::Buf;
    fn upload(&self, data: &[f32]) -> Self::Buf;
    /// A lookup table the kernels read in full precision even on a backend
    /// whose activations are narrower (the RoPE cos/sin: bf16 has 8 bits of
    /// mantissa, too few for rotation angles). Only [`Backend::head_split`]
    /// reads these.
    fn upload_table(&self, data: &[f32]) -> Self::Buf {
        self.upload(data)
    }
    /// Overwrite the first `data.len()` elements.
    fn write(&self, buf: &Self::Buf, data: &[f32]);
    /// Blocking read of the whole buffer (native targets).
    fn download(&self, buf: &Self::Buf) -> Vec<f32>;
    fn buf_len(&self, buf: &Self::Buf) -> usize;
    /// `dst[dst_off..][..len] = src[src_off..][..len]`.
    fn copy(&self, src: &Self::Buf, src_off: usize, dst: &Self::Buf, dst_off: usize, len: usize);
    fn weight(&self, data: &[f32], rows: usize, cols: usize) -> Self::Weight;
    /// An int8 weight-only matrix for [`Backend::linear`]. The result must
    /// equal `linear` with `weight(&q.dequantize())` up to the backend's own
    /// activation rounding.
    fn weight_q8(&self, q: &crate::quant::Q8) -> Self::Weight;
    /// A 4-bit weight-only matrix: the same contract as [`Backend::weight_q8`]
    /// with `weight(&q.dequantize())`.
    fn weight_q4(&self, q: &crate::quant::Q4) -> Self::Weight;
    /// MXFP8 W8A8 ([`crate::quant::Mxfp8`]): [`Backend::linear`] with this
    /// weight must equal the f32 GEMM of `q.dequantize()` against
    /// [`crate::quant::Mxfp8::round_rows`] of the call's activations (the
    /// CPU reference does exactly that; CUDA runs the FP8 tensor cores on
    /// sm_100+ and the same rounding in bf16 below; WebGPU emulates).
    fn weight_mxfp8(&self, q: &crate::quant::Mxfp8) -> Self::Weight;
    /// NVFP4 ([`crate::quant::Nvfp4`]): `linear` must equal the f32 GEMM of
    /// `q.dequantize()` against the activations, rounded first by
    /// [`crate::quant::Nvfp4::round_rows`] over the whole call when
    /// `q.act4` (W4A4), as they are otherwise (W4A16).
    fn weight_nvfp4(&self, q: &crate::quant::Nvfp4) -> Self::Weight;
    /// Wait for queued work (timing only; downloads synchronise themselves).
    fn sync(&self);
    /// A marker after the work queued so far, for timing steps without a
    /// [`Backend::sync`] per step (fastvideo-rs's lazy step events). `None`
    /// (the default): the caller syncs and times on the host.
    fn mark(&self) -> Option<Box<dyn Mark>> {
        None
    }

    /// Per-kernel GPU time since the last [`Backend::profile_reset`], when the
    /// backend was built with profiling on (`LONGLIVE_PROFILE=1` on WebGPU).
    fn profile_report(&self) -> Option<String> {
        None
    }
    fn profile_reset(&self) {}
    /// Time what follows under `phase`, reported as a table of its own (CUDA;
    /// elsewhere a no-op, one table). Diagnostics only: changes no output.
    fn profile_phase(&self, _phase: &str) {}

    // ---- transformer -----------------------------------------------------
    /// `y[y_row + i, :] = act(x[x_row + i, :] · Wᵀ + b)` for `i < rows`.
    /// Row offsets let the FFN run in token chunks.
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        x: &Self::Buf,
        x_row: usize,
        rows: usize,
        w: &Self::Weight,
        bias: Option<&Self::Buf>,
        act: Act,
        y: &Self::Buf,
        y_row: usize,
    );

    /// `out = norm(x)` over rows of width `dim`. `mods` is the modulation
    /// table ([`NormKind::Mod`] reads it) laid out as `layout` says.
    #[allow(clippy::too_many_arguments)]
    fn layer_norm(
        &self,
        x: &Self::Buf,
        rows: usize,
        dim: usize,
        norm: NormKind<'_, Self::Buf>,
        mods: &Self::Buf,
        layout: ModLayout,
        eps: f32,
        out: &Self::Buf,
    );

    /// In place on `h`: `h += a · mods[gate]` (or `h += a` without a gate),
    /// then `normed = norm(h)`. The norm reads the unrounded sum.
    #[allow(clippy::too_many_arguments)]
    fn residual_norm(
        &self,
        h: &Self::Buf,
        a: &Self::Buf,
        rows: usize,
        dim: usize,
        mods: &Self::Buf,
        layout: ModLayout,
        gate: Option<usize>,
        norm: NormKind<'_, Self::Buf>,
        eps: f32,
        normed: &Self::Buf,
    );

    /// In place on `h`: `h += a · mods[gate]`.
    #[allow(clippy::too_many_arguments)]
    fn gate_residual(
        &self,
        h: &Self::Buf,
        a: &Self::Buf,
        rows: usize,
        dim: usize,
        mods: &Self::Buf,
        layout: ModLayout,
        gate: usize,
    );

    /// `out[i] = Σ cₖ · termₖ[i]` over `n` elements, one to four terms (the
    /// UniPC predictor / corrector and classifier-free guidance are linear
    /// combinations of a few buffers). `out` is none of the terms.
    fn lincomb(&self, out: &Self::Buf, terms: &[(f32, &Self::Buf)], n: usize);

    /// Columns `[col_off, col_off + heads·head_dim)` of `src` (`rows` rows of
    /// width `src_stride`) → `out` as `[heads, rows, head_dim]`, optionally
    /// RMS-normalised across all heads (`x · rsqrt(mean(x²) + eps) · w`) and
    /// rotated by RoPE (`cos`/`sin` are `[rows, head_dim / 2]`, interleaved
    /// pairs).
    #[allow(clippy::too_many_arguments)]
    fn head_split(
        &self,
        src: &Self::Buf,
        rows: usize,
        src_stride: usize,
        col_off: usize,
        heads: usize,
        head_dim: usize,
        rms_w: Option<&Self::Buf>,
        rope: Option<(&Self::Buf, &Self::Buf)>,
        eps: f32,
        out: &Self::Buf,
    );

    /// Softmax attention, scale `1/√head_dim`, no mask. `q` is
    /// `[heads, sq, d]`, `k`/`v` `[heads, sk, d]`; `out` is written with heads
    /// merged, `[sq, heads·d]`, ready for `to_out`. Head dims up to 128, or
    /// wide heads `128 < d ≤ 1024` with `d % 4 == 0` (the Wan VAE's
    /// single-head mid-block attention, `d` = 4 × the base width).
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        heads: usize,
        sq: usize,
        sk: usize,
        head_dim: usize,
        out: &Self::Buf,
    );

    /// K/V cache support at this head dim: `(strided, half)`. `strided`: the
    /// backend's [`Backend::attention_kv`] reads a cache in place (rows of each
    /// head `stride` apart, only the first `sk` valid), so a filling cache
    /// needs no packing. `half`: [`Backend::alloc_kv`] can store 16-bit
    /// values (half the memory). The defaults are neither.
    fn kv_caps(&self, _head_dim: usize) -> (bool, bool) {
        (false, false)
    }
    /// A K/V cache buffer of `n` values, 16-bit when `half` and the backend
    /// says so in [`Backend::kv_caps`]; otherwise f32 like [`Backend::alloc`].
    fn alloc_kv(&self, n: usize, half: bool) -> Self::Buf {
        let _ = half;
        self.alloc(n)
    }
    /// Rows `from .. from + len` of every head of `src` (`[heads, n, d]`)
    /// into the cache `dst` at row `dst_row` of each head, heads `stride`
    /// rows apart, in `dst`'s storage (`half` as passed to `alloc_kv`). One
    /// call per run of consecutive slots, all heads at once.
    #[allow(clippy::too_many_arguments)]
    fn kv_store(
        &self,
        src: &Self::Buf,
        n: usize,
        from: usize,
        len: usize,
        heads: usize,
        d: usize,
        dst: &Self::Buf,
        dst_row: usize,
        stride: usize,
        half: bool,
    ) {
        let _ = half;
        for h in 0..heads {
            self.copy(
                src,
                (h * n + from) * d,
                dst,
                (h * stride + dst_row) * d,
                len * d,
            );
        }
    }
    /// [`Backend::attention`] over a cache: `k`/`v` are `[heads, stride, d]`
    /// of which the first `sk` rows per head are valid. Only called when
    /// [`Backend::kv_caps`] says strided (or when `stride == sk`).
    #[allow(clippy::too_many_arguments)]
    fn attention_kv(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        heads: usize,
        sq: usize,
        sk: usize,
        stride: usize,
        head_dim: usize,
        half: bool,
        out: &Self::Buf,
    ) {
        assert!(
            stride == sk && !half,
            "attention_kv: this backend reads only full f32 caches (kv_caps)"
        );
        self.attention(q, k, v, heads, sq, sk, head_dim, out);
    }

    // ---- 4-bit K/V cache (the LongLive 2.0 NVFP4 release's `kv_quant`) ----
    /// Quantize rows `from .. from + len` of every head of `src` (`[heads,
    /// n, d]`) into the 4-bit cache `dst` (an [`Backend::alloc_words`]
    /// buffer of [`crate::quant::kv4_words`]`(heads, stride, d)` words, laid
    /// out as [`crate::quant::Kv4Layout`]) at row `dst_row` of each head,
    /// FourOverSix with one maximum over rows `blk.0 .. blk.0 + blk.1` of
    /// every head (the cache block's), the values rounded to bf16 first:
    /// [`crate::quant::kv4_quantize`] bit for bit. Each written row's slot
    /// in the maxima gets that maximum. `d % 64 == 0`.
    #[allow(clippy::too_many_arguments)]
    fn kv4_store(
        &self,
        src: &Self::Buf,
        n: usize,
        blk: (usize, usize),
        from: usize,
        len: usize,
        heads: usize,
        d: usize,
        dst: &Self::Buf,
        dst_row: usize,
        stride: usize,
    );
    /// Rows `row .. row + len` of every head of the 4-bit cache `src`
    /// (`stride` rows per head) decoded as [`crate::quant::kv4_value`] into
    /// `dst` (`[heads, dst_stride, d]`, the backend's activations) at row
    /// `dst_row` of each head.
    #[allow(clippy::too_many_arguments)]
    fn kv4_load(
        &self,
        src: &Self::Buf,
        heads: usize,
        d: usize,
        stride: usize,
        row: usize,
        len: usize,
        dst: &Self::Buf,
        dst_row: usize,
        dst_stride: usize,
    );
    // ---- end 4-bit K/V cache

    // ---- TriAttention KV compression ([`crate::triattn`]) ----
    /// TriAttention's key scores for one layer: rows `row0 .. row0 + rows`
    /// of every head of the cache `k` (`[heads, stride, d]` in `alloc_kv`'s
    /// storage, `half` as allocated) scored as [`crate::triattn::scores_reference`]
    /// with the layer's `[3, heads, d / 2]` stats at `stats_off` of
    /// [`crate::triattn::TriStats::table`] and [`crate::triattn::omega`]'s
    /// table, into `out` (an [`Backend::alloc_words`] buffer that receives
    /// f32 values) at `out_off`, `[heads, rows]`.
    #[allow(clippy::too_many_arguments)]
    fn kv_tri_scores(
        &self,
        k: &Self::Buf,
        heads: usize,
        stride: usize,
        d: usize,
        half: bool,
        row0: usize,
        rows: usize,
        stats: &Self::Buf,
        stats_off: usize,
        omega: &Self::Buf,
        g: &crate::triattn::TriScore,
        out: &Self::Buf,
        out_off: usize,
    );
    /// Compact a cache: `dst[h, j] = src[h, keep[keep_off + h · n + j]]` for
    /// `j < n` over `[heads, stride, d]` rows of `alloc_kv` storage (`half`
    /// as allocated; `src` and `dst` the same storage, distinct buffers);
    /// `keep` is an [`Backend::upload_words`] buffer of slot indices. Rows
    /// past `n` of `dst` are left as they are.
    #[allow(clippy::too_many_arguments)]
    fn kv_gather(
        &self,
        src: &Self::Buf,
        heads: usize,
        stride: usize,
        d: usize,
        half: bool,
        keep: &Self::Buf,
        keep_off: usize,
        n: usize,
        dst: &Self::Buf,
    );
    // ---- end TriAttention

    /// [`Backend::attention`] with INT8 Q·Kᵀ ([`crate::attn8`]): equal to
    /// `attention` of [`crate::attn8::attn_qk8_round`]'s copies of Q and K
    /// up to the backend's rounding (CUDA runs int8 tensor cores on the same
    /// codes; the CPU and WebGPU round and run the exact kernel). With `pv8`
    /// the P·V half runs in FP8 too and the oracle is
    /// [`crate::attn8::attention_pv8_reference`] (where
    /// [`Backend::pv8_native`] is false the backend runs bf16 P·V instead).
    #[allow(clippy::too_many_arguments)]
    fn attention_qk8(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        heads: usize,
        sq: usize,
        sk: usize,
        head_dim: usize,
        pv8: bool,
        out: &Self::Buf,
    );
    /// [`Backend::attention_kv`] with the 8-bit recipes of
    /// [`Backend::attention_qk8`]: means and scales over the `sk` valid rows
    /// of each head. Called under the same rule as `attention_kv`.
    #[allow(clippy::too_many_arguments)]
    fn attention_kv_qk8(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        heads: usize,
        sq: usize,
        sk: usize,
        stride: usize,
        head_dim: usize,
        half: bool,
        pv8: bool,
        out: &Self::Buf,
    ) {
        assert!(
            stride == sk && !half,
            "attention_kv_qk8: this backend reads only full f32 caches (kv_caps)"
        );
        self.attention_qk8(q, k, v, heads, sq, sk, head_dim, pv8, out);
    }
    /// Whether `pv8` runs FP8 P·V at this head dim (CUDA before sm_89 has no
    /// FP8 tensor cores: it warns and runs INT8 Q·Kᵀ with bf16 P·V).
    fn pv8_native(&self, _head_dim: usize) -> bool {
        true
    }

    /// Whether [`Backend::vsa_attention`] can run at this head dim on this
    /// device (WebGPU needs its flash kernel: head_dim % 16 == 0, ≤ 128, and
    /// enough workgroup memory).
    fn vsa_supported(&self, _head_dim: usize) -> bool {
        true
    }

    /// Build the VSA state for one token grid ([`crate::vsa::VsaSpec`]).
    fn vsa_prepare(&self, spec: &crate::vsa::VsaSpec) -> Self::Vsa;

    /// Video sparse attention ([`crate::vsa`]). `q`, `k`, `v`, `gate` are
    /// `[heads, seq, d]`; `out` is `[seq, heads·d]`, as from
    /// [`Backend::attention`].
    #[allow(clippy::too_many_arguments)]
    fn vsa_attention(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        gate: &Self::Buf,
        vsa: &Self::Vsa,
        out: &Self::Buf,
    );

    /// Latent `[c, t, h, w]` → tokens `[t·(h/p)·(w/p), c·p²]`, feature index
    /// `c·p² + kh·p + kw` (the Conv3d `(1, p, p)` weight flattened).
    #[allow(clippy::too_many_arguments)]
    fn patchify(
        &self,
        latent: &Self::Buf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        p: usize,
        out: &Self::Buf,
    );

    /// Tokens `[t·(h/p)·(w/p), p²·c]` (feature `(kh·p + kw)·c + c'`, Diffusers
    /// unpatchify) → latent `[c, t, h, w]`.
    #[allow(clippy::too_many_arguments)]
    fn unpatchify(
        &self,
        x: &Self::Buf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        p: usize,
        out: &Self::Buf,
    );

    /// In place on `x` (`n` elements): `x0 = x − σ_t·v`, then
    /// `x = (1 − σ_n)·x0 + σ_n·noise` when `noise` is given.
    fn dmd_step(
        &self,
        x: &Self::Buf,
        v: &Self::Buf,
        noise: Option<&Self::Buf>,
        sigma_t: f32,
        sigma_next: f32,
        n: usize,
    );

    /// RoPE over head-major rows (MemRoPE's cached keys, rotated at their
    /// slot position on every forward): for each head `h < heads` and row
    /// `r < rows`, `dst[dst_off + h·dst_stride + r·head_dim ..]` is
    /// `src[src_off + h·src_stride + r·head_dim ..]` rotated by row `r` of
    /// `cos`/`sin` (`[rows, head_dim / 2]`, interleaved pairs, as
    /// [`Backend::head_split`]). `src` and `dst` must be distinct buffers.
    #[allow(clippy::too_many_arguments)]
    fn rope_heads(
        &self,
        src: &Self::Buf,
        src_off: usize,
        src_stride: usize,
        dst: &Self::Buf,
        dst_off: usize,
        dst_stride: usize,
        heads: usize,
        rows: usize,
        head_dim: usize,
        rope: (&Self::Buf, &Self::Buf),
    );

    /// MemRoPE's EMA memory, in place on one head-major cache buffer
    /// (`[heads, ·, head_dim]`, heads `head_stride` elements apart): per head
    /// and channel, `m` = the mean of rows `[src_row, src_row + src_rows)`;
    /// then for `i` in 0..2 every row of `[dst_row + i·frame_rows,
    /// dst_row + (i + 1)·frame_rows)` becomes `alphas[i]·m + (1 − alphas[i])·x`
    /// (`alphas = [1, 1]` initialises both memory frames to the mean). The
    /// source and destination rows must not overlap.
    #[allow(clippy::too_many_arguments)]
    fn kv_ema(
        &self,
        buf: &Self::Buf,
        heads: usize,
        head_stride: usize,
        head_dim: usize,
        src_row: usize,
        src_rows: usize,
        dst_row: usize,
        frame_rows: usize,
        alphas: [f32; 2],
    );

    // ---- decoder ---------------------------------------------------------
    /// `out = epilogue(conv(cat([a, b]), W) + bias)`; `W` is `[cout, cin·k²]`.
    #[allow(clippy::too_many_arguments)]
    fn conv2d(
        &self,
        a: &Self::Buf,
        b: Option<&Self::Buf>,
        shape: &ConvShape,
        w: &Self::Weight,
        bias: Option<&Self::Buf>,
        epilogue: ConvEpilogue<'_, Self::Buf>,
        out: &Self::Buf,
    );

    /// `out = epilogue(conv3d(x, W) + bias)` over one frame-major `[t, cin,
    /// h, w]` volume ([`Conv3dShape`]), `out` `[t', cout, h', w']`.
    /// Epilogues: none, relu, add + relu, add (not PReLU).
    fn conv3d(
        &self,
        x: &Self::Buf,
        shape: &Conv3dShape,
        w: &Self::Weight,
        bias: Option<&Self::Buf>,
        epilogue: ConvEpilogue<'_, Self::Buf>,
        out: &Self::Buf,
    );

    /// Per location of a frame-major `x` `[t, c, hw]`: the RMS norm over the
    /// `c` channels, `x / √(mean_c x² + eps) · gamma[c]` (`gamma` 1 when
    /// absent), then SiLU when `silu`. The Wan VAE's `WanRMS_norm`
    /// (`F.normalize(x, dim=1) · √c · γ`; `eps` stands in for its `1e-12`
    /// floor on the norm).
    #[allow(clippy::too_many_arguments)]
    fn channel_norm(
        &self,
        x: &Self::Buf,
        t: usize,
        c: usize,
        hw: usize,
        gamma: Option<&Self::Buf>,
        eps: f32,
        silu: bool,
        out: &Self::Buf,
    );

    /// diffusers `AvgDown3D` (+ a residual), frame-major: `x` `[t, c, h, w]`
    /// gets [`avg_down_pad`]`(t, st)` zero frames in front, is rearranged
    /// space-to-depth (channel `((ci·st + kt)·sh + kh)·sw + kw` of the
    /// `[t'/st, c·st·sh·sw, h/sh, w/sw]` result reads padded frame `T'·st +
    /// kt`, row `y'·sh + kh`, column `x'·sw + kw`), then every `group`
    /// consecutive channels are averaged (`c·st·sh·sw / group` output
    /// channels), plus `add` (shaped like the output) when given.
    #[allow(clippy::too_many_arguments)]
    fn avg_down3d(
        &self,
        x: &Self::Buf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        stride: (usize, usize, usize),
        group: usize,
        add: Option<&Self::Buf>,
        out: &Self::Buf,
    );

    /// diffusers `DupUp3D` (+ a residual), frame-major, the inverse
    /// rearrangement of [`Backend::avg_down3d`]: every channel of `x` `[t, c,
    /// h, w]` repeated `repeats` times, then depth-to-space by `(st, sh, sw)`
    /// (output channel `co` at frame `T·st + kt`, row `y·sh + kh`, column
    /// `x·sw + kw` reads input channel `(((co·st + kt)·sh + kh)·sw + kw) /
    /// repeats` at `(T, y, x)`); the first `drop_front` of the `t·st` frames
    /// are dropped (the first chunk's `st − 1`), and `add` (shaped like the
    /// output) is added when given. `out` is `[t·st − drop_front, c·repeats /
    /// (st·sh·sw), h·sh, w·sw]`. With `repeats` 1 this is ltx-rs's
    /// `depth_to_space3d` on a frame-major volume.
    #[allow(clippy::too_many_arguments)]
    fn dup_up3d(
        &self,
        x: &Self::Buf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        stride: (usize, usize, usize),
        repeats: usize,
        drop_front: usize,
        add: Option<&Self::Buf>,
        out: &Self::Buf,
    );

    /// In place: `x = tanh(x / s) · s` over the first `n` elements.
    fn tanh_clamp(&self, x: &Self::Buf, n: usize, s: f32);

    // ---- frames out ------------------------------------------------------
    /// A buffer of `n` 32-bit words that `download` returns bit-exactly (each
    /// f32's bits are the word). Activations may be narrower (CUDA: bf16).
    fn alloc_words(&self, n: usize) -> Self::Buf {
        self.alloc(n)
    }
    /// Blocking read of an [`Backend::alloc_words`] buffer as bytes (packed
    /// RGBA: 4 per pixel). Backends override it to skip the f32 detour.
    fn download_rgba8(&self, buf: &Self::Buf) -> Vec<u8> {
        rgba8_bytes(&self.download(buf))
    }
    /// Packed 32-bit words uploaded bit-exactly (e.g. 8-bit RGBA frames).
    fn upload_words(&self, words: &[u32]) -> Self::Buf {
        let v: Vec<f32> = words.iter().map(|&w| f32::from_bits(w)).collect();
        self.upload_table(if v.is_empty() { &[0.0][..] } else { &v })
    }
    /// Pixel-shuffle `src`, add `base` upsampled ×p (nearest) when given,
    /// clamp, round to 8 bits and pack as [`pack_pixel`] into `out` (from
    /// [`Backend::alloc_words`], one word per pixel). `base` is 8-bit RGBA
    /// frames `[skip + frames, h, w]` from [`Backend::upload_words`], added as
    /// `byte / 255` exactly (bf16 activations would lose a level near 1).
    /// Frames leave the device at 4 bytes per pixel, ready to show.
    fn pack_rgba8(&self, src: &Self::Buf, base: Option<&Self::Buf>, s: &PackShape, out: &Self::Buf);
    /// The inverse layout step: 8-bit RGBA words `[frames, plane]` (from
    /// [`Backend::upload_words`] or [`Backend::pack_rgba8`]) to planar RGB
    /// `[frames, 3, plane]` as `byte / 255`, the upscaler's input. Decoded
    /// frames go straight into the upscaler without a host pass.
    fn unpack_rgba8(&self, src: &Self::Buf, frames: usize, plane: usize, out: &Self::Buf);
}
