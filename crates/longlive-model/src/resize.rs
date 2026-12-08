//! Host-side picture resampling, reproducing the two Python paths that turn a
//! picture into Wan 2.2 latents:
//!
//! * [`torch_bilinear_aa`]: `F.interpolate(x, size, mode="bilinear",
//!   antialias=True, align_corners=False)` on an f32 tensor (torch's CPU
//!   separable kernel: f32 weights from the triangle filter widened by the
//!   scale when shrinking, width pass then height pass). The I2V latent's
//!   preprocessing (`scripts/encode_image_wan22.py`, LongLive 2.0's
//!   `ImagePromptDataset`). Matches torch to f32 rounding (torch may fuse
//!   the multiply-adds).
//! * [`pil_fit_lanczos`]: Pillow's `ImageOps.fit(image, size, LANCZOS)`, the
//!   centred crop to the target aspect and Pillow's 8-bit fixed-point
//!   `ImagingResample` (22 fractional bits, horizontal pass then vertical
//!   through an 8-bit intermediate). Agentic LongLive's memory pictures.
//!   Byte-exact with Pillow 13.

/// An 8-bit RGB picture, row-major `[height, width, 3]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb8 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Rgb8 {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), width * height * 3, "Rgb8: {width}x{height}");
        Self {
            width,
            height,
            data,
        }
    }
}

// ---- torch: bilinear, antialias, f32 ------------------------------------

/// Per output index: first input index and its f32 weights.
struct TorchCoeffs {
    xmin: Vec<usize>,
    w: Vec<Vec<f32>>,
}

/// torch's `HelperInterpBase::_compute_index_ranges_weights` for the
/// antialiased bilinear filter, keeping its float / double mix: `scale` is
/// `(float) in / out`, `center`, `support` and the weights are floats,
/// the expressions around them are evaluated in double.
fn torch_coeffs(input: usize, output: usize) -> TorchCoeffs {
    let scale = input as f32 / output as f32;
    let support: f32 = if scale >= 1.0 {
        (2.0 * 0.5 * scale as f64) as f32
    } else {
        1.0
    };
    let invscale: f32 = if scale >= 1.0 {
        (1.0 / scale as f64) as f32
    } else {
        1.0
    };
    let filter = |x: f32| -> f32 {
        let x = x.abs();
        if x < 1.0 {
            (1.0 - x as f64) as f32
        } else {
            0.0
        }
    };
    let mut xmins = Vec::with_capacity(output);
    let mut ws = Vec::with_capacity(output);
    for i in 0..output {
        let center = (scale as f64 * (i as f64 + 0.5)) as f32;
        let xmin = (((center - support) as f64 + 0.5) as i64).max(0);
        let xsize = (((center + support) as f64 + 0.5) as i64).min(input as i64) - xmin;
        let mut w: Vec<f32> = (0..xsize)
            .map(|j| {
                let d = ((j + xmin) as f32 - center) as f64 + 0.5;
                filter((d * invscale as f64) as f32)
            })
            .collect();
        let total: f32 = w.iter().fold(0.0, |a, &v| a + v);
        if total != 0.0 {
            for v in &mut w {
                *v /= total;
            }
        }
        xmins.push(xmin as usize);
        ws.push(w);
    }
    TorchCoeffs { xmin: xmins, w: ws }
}

/// One axis of the separable resample over `planes` planes of `[outer,
/// inner]` values, along `outer` (`along_rows`) or `inner`.
fn torch_pass(
    src: &[f32],
    planes: usize,
    rows: usize,
    cols: usize,
    out_len: usize,
    along_rows: bool,
) -> Vec<f32> {
    let n = if along_rows { rows } else { cols };
    let c = torch_coeffs(n, out_len);
    let (orows, ocols) = if along_rows {
        (out_len, cols)
    } else {
        (rows, out_len)
    };
    let mut out = vec![0f32; planes * orows * ocols];
    for p in 0..planes {
        let s = &src[p * rows * cols..][..rows * cols];
        let o = &mut out[p * orows * ocols..][..orows * ocols];
        for y in 0..orows {
            for x in 0..ocols {
                let (i, base, stride) = if along_rows {
                    (y, x, cols)
                } else {
                    (x, y * cols, 1)
                };
                let (xmin, w) = (c.xmin[i], &c.w[i]);
                let mut acc = s[base + xmin * stride] * w[0];
                for (j, &wj) in w.iter().enumerate().skip(1) {
                    acc += s[base + (xmin + j) * stride] * wj;
                }
                o[y * ocols + x] = acc;
            }
        }
    }
    out
}

/// `F.interpolate(x, (height, width), mode="bilinear", antialias=True)` of
/// `x` `[c, h, w]` (planar f32); an axis whose size does not change is not
/// resampled (torch skips it too).
pub fn torch_bilinear_aa(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    height: usize,
    width: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), c * h * w);
    let mut cur = x.to_vec();
    let mut cw = w;
    if width != w {
        cur = torch_pass(&cur, c, h, w, width, false);
        cw = width;
    }
    if height != h {
        cur = torch_pass(&cur, c, h, cw, height, true);
    }
    cur
}

/// `scripts/encode_image_wan22.py`'s picture → `[3, height, width]` in
/// [-1, 1]: RGB / 255, [`torch_bilinear_aa`] to the canvas (aspect not
/// kept: the canvas is the picture's frame), `(x − 0.5) / 0.5`.
pub fn i2v_pixels(img: &Rgb8, width: usize, height: usize) -> Vec<f32> {
    let (h, w) = (img.height, img.width);
    let mut planar = vec![0f32; 3 * h * w];
    for (i, px) in img.data.chunks_exact(3).enumerate() {
        for ch in 0..3 {
            planar[ch * h * w + i] = px[ch] as f32 / 255.0;
        }
    }
    let mut x = torch_bilinear_aa(&planar, 3, h, w, height, width);
    for v in &mut x {
        *v = (*v - 0.5) / 0.5;
    }
    x
}

// ---- Pillow: LANCZOS, 8-bit fixed point ---------------------------------

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let x = x * std::f64::consts::PI;
    x.sin() / x
}

fn lanczos(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// Pillow's `precompute_coeffs` + `normalize_coeffs_8bpc` for the input
/// span `[in0, in1)` of an axis of `in_size` pixels. The box is C `float`
/// there, and `in1 − in0` a float subtraction.
struct PilCoeffs {
    xmin: Vec<usize>,
    k: Vec<Vec<i32>>,
}

fn pil_coeffs(in_size: usize, in0: f32, in1: f32, out_size: usize) -> PilCoeffs {
    let scale = (in1 - in0) as f64 / out_size as f64;
    let in0 = in0 as f64;
    let filterscale = scale.max(1.0);
    let support = 3.0 * filterscale;
    let ss = 1.0 / filterscale;
    let one = (1u32 << PRECISION_BITS) as f64;
    let mut xmins = Vec::with_capacity(out_size);
    let mut ks = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = in0 + (xx as f64 + 0.5) * scale;
        // C's `(int)` truncates toward zero, as `as` does.
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) - xmin;
        let mut k: Vec<f64> = (0..xmax)
            .map(|x| lanczos(((x + xmin) as f64 - center + 0.5) * ss))
            .collect();
        let ww: f64 = k.iter().sum();
        if ww != 0.0 {
            for v in &mut k {
                *v /= ww;
            }
        }
        xmins.push(xmin as usize);
        ks.push(
            k.into_iter()
                .map(|v| {
                    if v < 0.0 {
                        (-0.5 + v * one) as i32
                    } else {
                        (0.5 + v * one) as i32
                    }
                })
                .collect(),
        );
    }
    PilCoeffs { xmin: xmins, k: ks }
}

fn clip8(acc: i32) -> u8 {
    if acc >= (1 << PRECISION_BITS) << 8 {
        255
    } else if acc <= 0 {
        0
    } else {
        (acc >> PRECISION_BITS) as u8
    }
}

/// Pillow's `ImagingResample` of an RGB image with LANCZOS and a crop box
/// (`Image.resize(size, LANCZOS, box)`), including `_resize`'s plain crop
/// when the box is integral and already the target size.
pub fn pil_resize_lanczos(img: &Rgb8, width: usize, height: usize, bx: [f64; 4]) -> Rgb8 {
    let full = [0.0, 0.0, img.width as f64, img.height as f64];
    if width == img.width && height == img.height && bx == full {
        return img.clone();
    }
    if bx[0].fract() == 0.0
        && bx[1].fract() == 0.0
        && bx[2] - bx[0] == width as f64
        && bx[3] - bx[1] == height as f64
    {
        let (x0, y0) = (bx[0] as usize, bx[1] as usize);
        let mut data = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            data.extend_from_slice(&img.data[((y0 + y) * img.width + x0) * 3..][..width * 3]);
        }
        return Rgb8::new(width, height, data);
    }
    let bf = bx.map(|v| v as f32);
    let need_h = width != img.width || bf[0] != 0.0 || bf[2] != width as f32;
    let need_v = height != img.height || bf[1] != 0.0 || bf[3] != height as f32;
    // Pillow 13 runs the vertical pass first when the height shrinks by
    // more than twice what the width does; each pass rounds to 8 bits.
    let dh = img.height as i64 - height as i64;
    let dw = img.width as i64 - width as i64;
    let horizontal_first = !(dh > 0 && dh > dw * 2);
    let mut cur = img.clone();
    if horizontal_first {
        if need_h {
            // Pillow runs it over the rows the vertical pass reads only;
            // every row here, the same values.
            cur = pil_pass_h(&cur, bf[0], bf[2], width);
        }
        if need_v {
            cur = pil_pass_v(&cur, bf[1], bf[3], height);
        }
    } else {
        if need_v {
            cur = pil_pass_v(&cur, bf[1], bf[3], height);
        }
        if need_h {
            cur = pil_pass_h(&cur, bf[0], bf[2], width);
        }
    }
    cur
}

fn pil_pass_h(cur: &Rgb8, in0: f32, in1: f32, width: usize) -> Rgb8 {
    let c = pil_coeffs(cur.width, in0, in1, width);
    let half = 1i32 << (PRECISION_BITS - 1);
    let mut out = vec![0u8; cur.height * width * 3];
    for y in 0..cur.height {
        let row = &cur.data[y * cur.width * 3..][..cur.width * 3];
        for x in 0..width {
            for ch in 0..3 {
                let mut acc = half;
                for (j, &k) in c.k[x].iter().enumerate() {
                    acc += row[(c.xmin[x] + j) * 3 + ch] as i32 * k;
                }
                out[(y * width + x) * 3 + ch] = clip8(acc);
            }
        }
    }
    Rgb8::new(width, cur.height, out)
}

fn pil_pass_v(cur: &Rgb8, in0: f32, in1: f32, height: usize) -> Rgb8 {
    let c = pil_coeffs(cur.height, in0, in1, height);
    let half = 1i32 << (PRECISION_BITS - 1);
    let stride = cur.width * 3;
    let mut out = vec![0u8; height * stride];
    for y in 0..height {
        for i in 0..stride {
            let mut acc = half;
            for (j, &k) in c.k[y].iter().enumerate() {
                acc += cur.data[(c.xmin[y] + j) * stride + i] as i32 * k;
            }
            out[y * stride + i] = clip8(acc);
        }
    }
    Rgb8::new(cur.width, height, out)
}

/// `PIL.ImageOps.fit(image, (width, height), Image.LANCZOS)` with the
/// defaults (no bleed, centred): the largest centred box of the target
/// aspect, resampled to the target size.
pub fn pil_fit_lanczos(img: &Rgb8, width: usize, height: usize) -> Rgb8 {
    let (lw, lh) = (img.width as f64, img.height as f64);
    let live_ratio = lw / lh;
    let output_ratio = width as f64 / height as f64;
    let (cw, ch) = if live_ratio == output_ratio {
        (lw, lh)
    } else if live_ratio >= output_ratio {
        (output_ratio * lh, lh)
    } else {
        (lw, lw / output_ratio)
    };
    let left = (lw - cw) * 0.5;
    let top = (lh - ch) * 0.5;
    pil_resize_lanczos(img, width, height, [left, top, left + cw, top + ch])
}

/// Agentic LongLive's memory picture (`backends/longlive.py`
/// `encode_image`): [`pil_fit_lanczos`] to the canvas, then `v / 127.5 − 1`
/// in f32, as `[3, height, width]`.
pub fn memory_pixels(img: &Rgb8, width: usize, height: usize) -> Vec<f32> {
    let fit = pil_fit_lanczos(img, width, height);
    let plane = width * height;
    let mut x = vec![0f32; 3 * plane];
    for (i, px) in fit.data.chunks_exact(3).enumerate() {
        for ch in 0..3 {
            x[ch * plane + i] = px[ch] as f32 / 127.5 - 1.0;
        }
    }
    x
}
