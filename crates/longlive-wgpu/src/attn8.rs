//! 8-bit self-attention on WebGPU (`longlive_core::attn8`), an emulation:
//! `attn_qk8.wgsl` rounds Q, K (and V's E4M3 codes) into packed f32 copies
//! exactly as the host oracle does, reading K / V from a packed buffer or
//! from a strided (f32 or 16-bit) cache in place; INT8 Q·Kᵀ then runs the
//! exact attention kernel on the copies, FP8 P·V the oracle's two-pass
//! kernel (`attn_pv8.wgsl`).

use crate::{GBuf, MAX_DIM, Wgpu};
use longlive_core::Backend;

const ATTN_QK8: &str = include_str!("shaders/attn_qk8.wgsl");
const ATTN_PV8: &str = include_str!("shaders/attn_pv8.wgsl");

impl Wgpu {
    /// `k` / `v`: `[heads, stride, d]` (f16 pairs with `half`), the first
    /// `sk` rows of each head attended. `out` is `[sq, heads·d]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention8(
        &self,
        q: &GBuf,
        k: &GBuf,
        v: &GBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        stride: usize,
        d: usize,
        half: bool,
        pv8: bool,
        out: &GBuf,
    ) {
        assert!(d <= 256, "attention_qk8: head dim {d} > 256");
        assert!(!half || d.is_multiple_of(2), "16-bit K/V rows hold pairs");
        let pipe = self.pipeline("attn_qk8", || ATTN_QK8.to_string());
        let (h32, tiles) = (heads as u32, |n: usize| n.div_ceil(64).max(1) as u32);
        let params = |mode: u32| {
            [
                h32,
                sq as u32,
                sk as u32,
                d as u32,
                mode,
                stride as u32,
                half as u32,
                0,
            ]
        };
        let (kmean, q8, k8) = (
            self.alloc(heads * d),
            self.alloc(heads * sq * d),
            self.alloc(heads * sk * d),
        );
        let dm = &self.dummy;
        let bind = [q, k, &kmean, &q8, &k8];
        self.dispatch(&pipe, &params(0), &bind, (h32, 1, 1));
        self.dispatch(&pipe, &params(1), &bind, (tiles(sq), h32, 1));
        self.dispatch(&pipe, &params(2), &bind, (tiles(sk), h32, 1));
        if !pv8 || d > 128 {
            // INT8 Q·Kᵀ: the exact kernel on the rounded copies (V packed
            // as f32 first where it lives in a cache). Past d = 128 the
            // two-pass FP8 kernel has no thread per channel: the host oracle.
            if pv8 {
                return self.attention8_host(q, k, v, heads, sq, sk, stride, d, half, out);
            }
            if stride == sk && !half {
                return self.attention(&q8, &k8, v, heads, sq, sk, d, out);
            }
            let vp = self.alloc(heads * sk * d);
            self.dispatch(
                &pipe,
                &params(5),
                &[q, v, &kmean, &vp, &k8],
                (tiles(sk), h32, 1),
            );
            return self.attention(&q8, &k8, &vp, heads, sq, sk, d, out);
        }
        // V: mean (mode 0), scale (mode 3), codes (mode 4).
        let (vmean, v8, vscale) = (
            self.alloc(heads * d),
            self.alloc(heads * sk * d),
            self.alloc(heads),
        );
        let vbind = [dm, v, &vmean, &v8, &vscale];
        self.dispatch(&pipe, &params(0), &vbind, (h32, 1, 1));
        self.dispatch(&pipe, &params(3), &vbind, (h32, 1, 1));
        self.dispatch(&pipe, &params(4), &vbind, (tiles(sk), h32, 1));
        let pipe8 = self.pipeline("attn_pv8", || ATTN_PV8.to_string());
        let rows = sq.max(1) as u32;
        let gy = rows.div_ceil(MAX_DIM);
        let gx = rows.div_ceil(gy);
        let sl2 = std::f32::consts::LOG2_E / (d as f32).sqrt();
        let p8 = [h32, sq as u32, sk as u32, d as u32, sl2.to_bits(), gx, 0, 0];
        self.dispatch(
            &pipe8,
            &p8,
            &[&q8, &k8, &v8, &vmean, &vscale, out],
            (gx, gy, h32),
        );
    }

    /// The FP8 oracle on the host (head dims the two-pass kernel does not take).
    #[allow(clippy::too_many_arguments)]
    fn attention8_host(
        &self,
        q: &GBuf,
        k: &GBuf,
        v: &GBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        stride: usize,
        d: usize,
        half: bool,
        out: &GBuf,
    ) {
        use longlive_core::attn8::{attention_pv8_reference, pack_rows};
        let unpack = |b: &GBuf| -> Vec<f32> {
            let x = self.download(b);
            let x = if half {
                x.iter()
                    .flat_map(|w| {
                        let u = w.to_bits();
                        [
                            half::f16::from_bits(u as u16).to_f32(),
                            half::f16::from_bits((u >> 16) as u16).to_f32(),
                        ]
                    })
                    .collect()
            } else {
                x
            };
            pack_rows(&x, heads, sk, stride, d)
        };
        let qh = self.download(q);
        let o = attention_pv8_reference(
            &qh[..heads * sq * d],
            &unpack(k),
            &unpack(v),
            heads,
            sq,
            sk,
            d,
        );
        self.write(out, &o);
    }
}
