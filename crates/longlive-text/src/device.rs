//! UMT5 with its projections on a [`Backend`] (CUDA / WebGPU): the 168
//! linears are 9.3 GB of the encoder's 11.4 GB and all of its arithmetic,
//! so they move to the device; the embedding table (2.1 GB, read a row per
//! token) stays memory-mapped on the host, and so do the RMS norms, the
//! relative-bias attention (a prompt is at most 512 tokens) and the f32
//! residual stream. Each projection is one upload, one GEMM and one download
//! of a few MB. The device rounds activations to its own precision (bf16 on
//! CUDA), the precision Diffusers runs Wan's text encoder in.

use crate::umt5::{Linears, Umt5};
use longlive_core::{
    Result,
    backend::{Act, Backend},
};

struct Layer<W> {
    /// `[3·inner, d_model]`: q, k and v stacked, one GEMM.
    qkv: W,
    o: W,
    wi_0: W,
    wi_1: W,
    wo: W,
}

pub struct DeviceUmt5<B: Backend> {
    host: Umt5,
    be: B,
    layers: Vec<Layer<B::Weight>>,
}

impl<B: Backend> DeviceUmt5<B> {
    /// Uploads every layer's projections (layer by layer, so the f32
    /// staging is one layer's at most).
    pub fn load(host: Umt5, be: B) -> Result<Self> {
        let mut layers = Vec::with_capacity(host.cfg.layers);
        for l in 0..host.cfg.layers {
            let w = |name: &str| -> Result<B::Weight> {
                let (data, rows, cols) = host.proj_f32(l, name)?;
                Ok(be.weight(&data, rows, cols))
            };
            let (mut qkv, rows, cols) = host.proj_f32(l, "q")?;
            for name in ["k", "v"] {
                qkv.extend_from_slice(&host.proj_f32(l, name)?.0);
            }
            layers.push(Layer {
                qkv: be.weight(&qkv, 3 * rows, cols),
                o: w("o")?,
                wi_0: w("wi_0")?,
                wi_1: w("wi_1")?,
                wo: w("wo")?,
            });
        }
        be.sync();
        Ok(Self { host, be, layers })
    }

    pub fn backend_name(&self) -> String {
        self.be.name()
    }

    pub fn encode(&self, ids: &[u32]) -> Result<Vec<f32>> {
        self.host.encode_with(ids, self)
    }

    pub fn cfg(&self) -> &crate::Umt5Config {
        &self.host.cfg
    }

    fn run(&self, x: &B::Buf, n: usize, w: &B::Weight, out: usize, act: Act) -> B::Buf {
        let y = self.be.alloc(n * out);
        self.be.linear(x, 0, n, w, None, act, &y, 0);
        y
    }
}

impl<B: Backend> Linears for DeviceUmt5<B> {
    fn qkv(&self, l: usize, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let c = &self.host.cfg;
        let xb = self.be.upload(x);
        let y = self.run(&xb, n, &self.layers[l].qkv, 3 * c.heads * c.d_kv, Act::None);
        Ok(self.be.download(&y))
    }
    fn o(&self, l: usize, ctx: &[f32], n: usize) -> Result<Vec<f32>> {
        let xb = self.be.upload(ctx);
        let y = self.run(&xb, n, &self.layers[l].o, self.host.cfg.d_model, Act::None);
        Ok(self.be.download(&y))
    }
    fn ffn(&self, l: usize, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let c = &self.host.cfg;
        let w = &self.layers[l];
        let xb = self.be.upload(x);
        let g = self
            .be
            .download(&self.run(&xb, n, &w.wi_0, c.d_ff, Act::GeluTanh));
        let u = self
            .be
            .download(&self.run(&xb, n, &w.wi_1, c.d_ff, Act::None));
        let gu: Vec<f32> = g.iter().zip(&u).map(|(a, b)| a * b).collect();
        let gb = self.be.upload(&gu);
        let y = self.run(&gb, n, &w.wo, c.d_model, Act::None);
        Ok(self.be.download(&y))
    }
}
