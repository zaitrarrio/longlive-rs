//! Backend conformance: every op, and then the whole tiny model, against the
//! CPU reference on the same random inputs. `longlive check --backend …` runs
//! this on real hardware; the WebGPU backend runs it in CI on lavapipe.
//!
//! Shapes are chosen to hit tile edges (rows and columns that are not
//! multiples of 64, odd head counts, sequence lengths below one tile).

use crate::{
    dit::WanDit,
    pipeline::{Options, Pipeline, Timings},
    taehv::TaeHv,
};
use longlive_core::{
    backend::{
        Act, Backend, Conv3dShape, ConvEpilogue, ConvShape, ModLayout, NormKind, rgba8_bytes,
    },
    config::{TaeConfig, WanConfig},
    geometry::Geometry,
    quant::{Fp4Recipe, WeightQuant},
    rng::Rng,
    schedule::DmdSchedule,
    weights::Synthetic,
};
use longlive_cpu::Cpu;

#[derive(Debug, Clone)]
pub struct CheckResult {
    pub name: String,
    /// `max |a − b| / (max |b| + 1e-6)` over the output.
    pub rel_err: f32,
    pub ok: bool,
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "output lengths differ");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| {
        let d = (x - y).abs();
        if d.is_nan() { f32::INFINITY } else { m.max(d) }
    });
    worst / scale
}

/// Runs `f` on both backends with the same host inputs.
struct Pair<'a, B: Backend> {
    be: &'a B,
    tol: f32,
    out: Vec<CheckResult>,
    /// Browser: keep GPU outputs on the device and compare them after an
    /// async readback ([`ops_deferred`]); a blocking download is impossible there.
    defer: bool,
    pending: Vec<Pending<B>>,
}

/// A backend output not read yet.
pub enum Got<B: Backend> {
    Now(Vec<f32>),
    Dev(B::Buf),
}

trait IntoGot<B: Backend> {
    fn into_got(self) -> Got<B>;
}
impl<B: Backend> IntoGot<B> for Vec<f32> {
    fn into_got(self) -> Got<B> {
        Got::Now(self)
    }
}
impl<B: Backend> IntoGot<B> for Got<B> {
    fn into_got(self) -> Got<B> {
        self
    }
}

/// One check whose backend output is still on the device.
pub struct Pending<B: Backend> {
    pub name: String,
    /// Read this back (e.g. `Wgpu::try_download_async`) and pass it to [`Pending::finish`].
    pub buf: B::Buf,
    want: Vec<f32>,
    rgba: bool,
}

impl<B: Backend> Pending<B> {
    /// Compare the read-back output (`f32` words; packed RGBA for pack checks).
    pub fn finish(&self, got: &[f32], tol: f32) -> CheckResult {
        let got = &got[..self.want.len().min(got.len())];
        if self.rgba {
            result_rgba8(self.name.clone(), got, &self.want)
        } else {
            result(self.name.clone(), got, &self.want, tol)
        }
    }
}

fn result(name: String, got: &[f32], want: &[f32], tol: f32) -> CheckResult {
    let e = rel(got, want);
    CheckResult {
        name,
        rel_err: e,
        ok: e <= tol,
    }
}

/// Packed RGBA words: ok when no byte differs by more than one 8-bit level.
fn result_rgba8(name: String, got: &[f32], want: &[f32]) -> CheckResult {
    let (g, w) = (rgba8_bytes(got), rgba8_bytes(want));
    let max = g
        .iter()
        .zip(&w)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    let lv = |v: &[u8]| v.iter().map(|&b| b as f32).collect::<Vec<_>>();
    CheckResult {
        name,
        rel_err: rel(&lv(&g), &lv(&w)),
        ok: g.len() == w.len() && max <= 1,
    }
}

/// Ops whose GPU outputs are left on the device: compare after reading back.
pub struct Deferred<B: Backend> {
    /// Checks that needed no readback (none today).
    pub done: Vec<CheckResult>,
    pub pending: Vec<Pending<B>>,
}

impl<'a, B: Backend> Pair<'a, B> {
    /// The backend's copy of `b`: downloaded now, or left on the device.
    fn dl(&self, b: B::Buf) -> Got<B> {
        if self.defer {
            Got::Dev(b)
        } else {
            Got::Now(self.be.download(&b))
        }
    }

    /// Packed RGBA words (`pack_rgba8`): ok when no byte differs by more than
    /// one 8-bit level (a ~1e-4 difference upstream may flip a rounding);
    /// the reported error is the relative error of the levels.
    fn record_rgba8(&mut self, name: impl Into<String>, got: impl IntoGot<B>, want: Vec<f32>) {
        match got.into_got() {
            Got::Now(g) => self.record_rgba8_now(name, g, want),
            Got::Dev(buf) => self.pending.push(Pending {
                name: name.into(),
                buf,
                want,
                rgba: true,
            }),
        }
    }

    fn record_rgba8_now(&mut self, name: impl Into<String>, got: Vec<f32>, want: Vec<f32>) {
        self.out.push(result_rgba8(name.into(), &got, &want));
    }

    fn record(&mut self, name: impl Into<String>, got: impl IntoGot<B>, want: Vec<f32>) {
        match got.into_got() {
            Got::Now(g) => self.record_now(name, g, want),
            Got::Dev(buf) => self.pending.push(Pending {
                name: name.into(),
                buf,
                want,
                rgba: false,
            }),
        }
    }

    fn record_now(&mut self, name: impl Into<String>, got: Vec<f32>, want: Vec<f32>) {
        self.out.push(result(name.into(), &got, &want, self.tol));
    }
}

pub fn run_all<B: Backend>(be: &B, tol: f32) -> Vec<CheckResult> {
    let mut p = Pair {
        be,
        tol,
        out: Vec::new(),
        defer: false,
        pending: Vec::new(),
    };
    let mut rng = Rng::new(42);
    ops(&mut p, &mut rng);
    vsa_real(&mut p, &mut rng);
    model(&mut p);
    upscaler(&mut p);
    wan_vae(&mut p);
    causal(&mut p);
    causal_memrope(&mut p);
    causal_longlive(&mut p);
    pack(&mut p, &mut rng);
    unpack(&mut p, &mut rng);
    model_vsa(&mut p, WeightQuant::Native);
    model_vsa(&mut p, WeightQuant::Int8);
    model_vsa(
        &mut p,
        WeightQuant::Int4 {
            group: 32,
            hqq: true,
            ffn_only: false,
        },
    );
    blockfp_linears(&mut p);
    blockfp_model(&mut p, WeightQuant::Mxfp8);
    blockfp_model(&mut p, WeightQuant::nvfp4(false, Fp4Recipe::H3));
    blockfp_model(&mut p, WeightQuant::nvfp4(true, Fp4Recipe::H3));
    nvfp4_release(&mut p);
    attn8_ops(&mut p);
    attn8_models(&mut p);
    p.out
}

/// The op checks with the backend's outputs left on the device, for the
/// browser (Prompt Studio `?selftest=1`): read each `pending` buffer back
/// asynchronously and call [`Pending::finish`]. The model-level checks need
/// blocking readbacks and are not included; the clip itself is the browser's
/// model-level check.
pub fn ops_deferred<B: Backend>(be: &B, tol: f32) -> Deferred<B> {
    let mut p = Pair {
        be,
        tol,
        out: Vec::new(),
        defer: true,
        pending: Vec::new(),
    };
    let mut rng = Rng::new(42);
    ops(&mut p, &mut rng);
    vsa_real(&mut p, &mut rng);
    pack(&mut p, &mut rng);
    unpack(&mut p, &mut rng);
    blockfp_linears(&mut p);
    Deferred {
        done: p.out,
        pending: p.pending,
    }
}

/// VSA at the token grids the browser runs (480×272×81 and 832×480×81 after
/// the 2×2 patch), d = 128 like the model, few heads to keep the CPU
/// reference cheap. The small cases in `ops` never exceed 256 key tiles.
/// `x` rounded to bf16 (nearest even on the top 16 bits, finite inputs):
/// the values CUDA's uploads hold, so a VSA case's top-k sees the same
/// scores on both sides.
fn bf(x: Vec<f32>) -> Vec<f32> {
    x.into_iter()
        .map(|v| {
            let b = v.to_bits();
            f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
        })
        .collect()
}

fn vsa_real<B: Backend>(p: &mut Pair<'_, B>, rng: &mut Rng) {
    let (be, cpu) = (p.be, &Cpu);
    for &(grid, heads) in &[((21, 17, 30), 2), ((21, 30, 52), 1)] {
        let (d, sparsity) = (128, 0.8);
        let spec = longlive_core::vsa::VsaSpec::new(grid, heads, d, sparsity);
        let s = spec.plan.seq;
        // bf16-representable inputs: CUDA rounds uploads to bf16, and with
        // random q / k the pooled tile scores sit so close together that the
        // rounding alone flips top-k picks (the CPU oracle on bf16-rounded
        // inputs moves 0.41 / 0.21 from its f32 self), which the backend
        // would be charged for. Both sides get the same rounded values.
        let (q, k, v, g) = (
            bf(rng.normal(heads * s * d)),
            bf(rng.normal(heads * s * d)),
            bf(rng.normal(heads * s * d)),
            bf(rng.normal(heads * s * d)),
        );
        let (gq, gk, gv, gg, go) = (
            be.upload(&q),
            be.upload(&k),
            be.upload(&v),
            be.upload(&g),
            be.alloc(s * heads * d),
        );
        let st = be.vsa_prepare(&spec);
        be.vsa_attention(&gq, &gk, &gv, &gg, &st, &go);
        let (cq, ck, cv, cg, co) = (
            cpu.upload(&q),
            cpu.upload(&k),
            cpu.upload(&v),
            cpu.upload(&g),
            cpu.alloc(s * heads * d),
        );
        let cs = cpu.vsa_prepare(&spec);
        cpu.vsa_attention(&cq, &ck, &cv, &cg, &cs, &co);
        let want = cpu.download(&co);
        p.record(
            format!(
                "vsa {grid:?} h{heads} d{d} topk {}/{} (model grid)",
                spec.topk,
                spec.plan.num_tiles()
            ),
            p.dl(go),
            want,
        );
    }
}

fn ops<B: Backend>(p: &mut Pair<'_, B>, rng: &mut Rng) {
    let (be, cpu) = (p.be, &Cpu);
    // linear: odd M/N/K, row offsets, both activations.
    for &(m, k, n, act) in &[
        (1, 8, 4, Act::None),
        (37, 70, 33, Act::None),
        (130, 96, 200, Act::GeluTanh),
        (65, 256, 64, Act::None),
        (300, 96, 260, Act::GeluTanh),
        (129, 1536, 130, Act::None),
        (1100, 1536, 200, Act::GeluTanh),
    ] {
        let x = rng.normal((m + 3) * k);
        let w = rng.uniform(n * k, 0.2);
        let b = rng.normal(n);
        let run = |x0: &[f32]| -> (B::Buf, Vec<f32>) {
            let gx = be.upload(x0);
            let gw = be.weight(&w, n, k);
            let gb = be.upload(&b);
            let gy = be.alloc((m + 2) * n);
            be.linear(&gx, 3, m, &gw, Some(&gb), act, &gy, 2);
            let cx = cpu.upload(x0);
            let cw = cpu.weight(&w, n, k);
            let cb = cpu.upload(&b);
            let cy = cpu.alloc((m + 2) * n);
            cpu.linear(&cx, 3, m, &cw, Some(&cb), act, &cy, 2);
            (gy, cpu.download(&cy))
        };
        let (g, c) = run(&x);
        p.record(format!("linear {m}x{k}x{n} {act:?}"), p.dl(g), c);
        if k % 2 == 0 && m > 1 {
            // int8 weight-only: grouped when k is a multiple of 128, per row
            // otherwise; the CPU dequantizes, so this checks the kernels'
            // unpacking and scaling, not the quantization error.
            let q = longlive_core::quant::Q8::quantize(&w, n, k);
            let gx = be.upload(&x);
            let gb = be.upload(&b);
            let gy = be.alloc((m + 2) * n);
            be.linear(&gx, 3, m, &be.weight_q8(&q), Some(&gb), act, &gy, 2);
            let cx = cpu.upload(&x);
            let cb = cpu.upload(&b);
            let cy = cpu.alloc((m + 2) * n);
            cpu.linear(&cx, 3, m, &cpu.weight_q8(&q), Some(&cb), act, &cy, 2);
            p.record(
                format!("linear int8/{} {m}x{k}x{n} {act:?}", q.group),
                p.dl(gy),
                cpu.download(&cy),
            );
            // 4-bit: group 64 (per row when k is not a multiple), HQQ on the
            // odd-K case so a fractional zero point is exercised.
            let q = longlive_core::quant::Q4::quantize(&w, n, k, 64, k % 64 != 0);
            let gy = be.alloc((m + 2) * n);
            be.linear(&gx, 3, m, &be.weight_q4(&q), Some(&gb), act, &gy, 2);
            let cy = cpu.alloc((m + 2) * n);
            cpu.linear(&cx, 3, m, &cpu.weight_q4(&q), Some(&cb), act, &cy, 2);
            p.record(
                format!("linear int4/{} {m}x{k}x{n} {act:?}", q.group),
                p.dl(gy),
                cpu.download(&cy),
            );
        }
    }

    // Norms: AdaLN, residual+affine, residual+mod, gated residual.
    let (rows, dim) = (19, 96);
    let h = rng.normal(rows * dim);
    let a = rng.normal(rows * dim);
    let mods = rng.uniform(6 * dim, 0.5);
    let nw = rng
        .uniform(dim, 0.5)
        .iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    let nb = rng.uniform(dim, 0.5);
    {
        let (gh, gm, go) = (be.upload(&h), be.upload(&mods), be.alloc(rows * dim));
        be.layer_norm(
            &gh,
            rows,
            dim,
            NormKind::Mod { scale: 1, shift: 0 },
            &gm,
            ModLayout::ONE,
            1e-6,
            &go,
        );
        let (ch, cm, co) = (cpu.upload(&h), cpu.upload(&mods), cpu.alloc(rows * dim));
        cpu.layer_norm(
            &ch,
            rows,
            dim,
            NormKind::Mod { scale: 1, shift: 0 },
            &cm,
            ModLayout::ONE,
            1e-6,
            &co,
        );
        let (g, c) = (p.dl(go), cpu.download(&co));
        p.record("layer_norm mod", g, c);
    }
    // Per-frame modulation tables (LongLive 2.0's I2V block): 19 rows in
    // frames of 4 tokens read 5 tables of 6 slots; the gate, scale and shift
    // all follow the frame.
    {
        let pf = ModLayout::per_frame(4, 6);
        let fm = rng.uniform(5 * 6 * dim, 0.5);
        let (gh, ga, gm, go) = (
            be.upload(&h),
            be.upload(&a),
            be.upload(&fm),
            be.alloc(rows * dim),
        );
        let (ch, ca, cm, co) = (
            cpu.upload(&h),
            cpu.upload(&a),
            cpu.upload(&fm),
            cpu.alloc(rows * dim),
        );
        be.layer_norm(
            &gh,
            rows,
            dim,
            NormKind::Mod { scale: 1, shift: 0 },
            &gm,
            pf,
            1e-6,
            &go,
        );
        cpu.layer_norm(
            &ch,
            rows,
            dim,
            NormKind::Mod { scale: 1, shift: 0 },
            &cm,
            pf,
            1e-6,
            &co,
        );
        p.record("layer_norm mod per-frame", p.dl(go), cpu.download(&co));
        let (go, co) = (be.alloc(rows * dim), cpu.alloc(rows * dim));
        be.residual_norm(
            &gh,
            &ga,
            rows,
            dim,
            &gm,
            pf,
            Some(2),
            NormKind::Mod { scale: 4, shift: 3 },
            1e-6,
            &go,
        );
        cpu.residual_norm(
            &ch,
            &ca,
            rows,
            dim,
            &cm,
            pf,
            Some(2),
            NormKind::Mod { scale: 4, shift: 3 },
            1e-6,
            &co,
        );
        p.record(
            "residual_norm gate+mod per-frame (normed)",
            p.dl(go),
            cpu.download(&co),
        );
        be.gate_residual(&gh, &ga, rows, dim, &gm, pf, 5);
        cpu.gate_residual(&ch, &ca, rows, dim, &cm, pf, 5);
        p.record("gate_residual per-frame", p.dl(gh), cpu.download(&ch));
    }
    // lincomb: one to four terms (the UniPC update and CFG).
    {
        let n = 1000;
        let ts: Vec<Vec<f32>> = (0..4).map(|_| rng.normal(n)).collect();
        let cs = [0.75f32, -1.5, 0.3, 2.0];
        for k in 1..=4 {
            let gt: Vec<B::Buf> = ts[..k].iter().map(|t| be.upload(t)).collect();
            let ct: Vec<_> = ts[..k].iter().map(|t| cpu.upload(t)).collect();
            let (go, co) = (be.alloc(n), cpu.alloc(n));
            let gterms: Vec<(f32, &B::Buf)> = cs.iter().copied().zip(gt.iter()).collect();
            let cterms: Vec<_> = cs.iter().copied().zip(ct.iter()).collect();
            be.lincomb(&go, &gterms, n);
            cpu.lincomb(&co, &cterms, n);
            p.record(format!("lincomb {k} terms"), p.dl(go), cpu.download(&co));
        }
    }
    for gated in [true, false] {
        let gate = gated.then_some(2);
        let (gh, ga, gm, gw, gb, go) = (
            be.upload(&h),
            be.upload(&a),
            be.upload(&mods),
            be.upload(&nw),
            be.upload(&nb),
            be.alloc(rows * dim),
        );
        let (ch, ca, cm, cw, cb, co) = (
            cpu.upload(&h),
            cpu.upload(&a),
            cpu.upload(&mods),
            cpu.upload(&nw),
            cpu.upload(&nb),
            cpu.alloc(rows * dim),
        );
        if gated {
            be.residual_norm(
                &gh,
                &ga,
                rows,
                dim,
                &gm,
                ModLayout::ONE,
                gate,
                NormKind::Affine { w: &gw, b: &gb },
                1e-6,
                &go,
            );
            cpu.residual_norm(
                &ch,
                &ca,
                rows,
                dim,
                &cm,
                ModLayout::ONE,
                gate,
                NormKind::Affine { w: &cw, b: &cb },
                1e-6,
                &co,
            );
        } else {
            be.residual_norm(
                &gh,
                &ga,
                rows,
                dim,
                &gm,
                ModLayout::ONE,
                gate,
                NormKind::Mod { scale: 4, shift: 3 },
                1e-6,
                &go,
            );
            cpu.residual_norm(
                &ch,
                &ca,
                rows,
                dim,
                &cm,
                ModLayout::ONE,
                gate,
                NormKind::Mod { scale: 4, shift: 3 },
                1e-6,
                &co,
            );
        }
        let name = if gated {
            "residual_norm gate+affine"
        } else {
            "residual_norm add+mod"
        };
        let (g1, c1, g2, c2) = (p.dl(gh), cpu.download(&ch), p.dl(go), cpu.download(&co));
        p.record(format!("{name} (h)"), g1, c1);
        p.record(format!("{name} (normed)"), g2, c2);
    }
    {
        let (gh, ga, gm) = (be.upload(&h), be.upload(&a), be.upload(&mods));
        be.gate_residual(&gh, &ga, rows, dim, &gm, ModLayout::ONE, 5);
        let (ch, ca, cm) = (cpu.upload(&h), cpu.upload(&a), cpu.upload(&mods));
        cpu.gate_residual(&ch, &ca, rows, dim, &cm, ModLayout::ONE, 5);
        let (g, c) = (p.dl(gh), cpu.download(&ch));
        p.record("gate_residual", g, c);
    }

    // head_split with RMS + RoPE, and plain.
    let (heads, hd, s) = (3, 12, 23);
    let stride = 3 * heads * hd + 5;
    let src = rng.normal(s * stride);
    let w = rng
        .uniform(heads * hd, 0.3)
        .iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    let ang = rng.uniform(s * hd / 2, 3.0);
    let (cs, sn): (Vec<f32>, Vec<f32>) = ang.iter().map(|a| (a.cos(), a.sin())).unzip();
    for (name, norm, rope) in [
        ("head_split rms+rope", true, true),
        ("head_split plain", false, false),
    ] {
        let (gs, gw, gc, gn, go) = (
            be.upload(&src),
            be.upload(&w),
            be.upload_table(&cs),
            be.upload_table(&sn),
            be.alloc(s * heads * hd),
        );
        let (xs, xw, xc, xn, xo) = (
            cpu.upload(&src),
            cpu.upload(&w),
            cpu.upload(&cs),
            cpu.upload(&sn),
            cpu.alloc(s * heads * hd),
        );
        be.head_split(
            &gs,
            s,
            stride,
            7,
            heads,
            hd,
            norm.then_some(&gw),
            rope.then_some((&gc, &gn)),
            1e-6,
            &go,
        );
        cpu.head_split(
            &xs,
            s,
            stride,
            7,
            heads,
            hd,
            norm.then_some(&xw),
            rope.then_some((&xc, &xn)),
            1e-6,
            &xo,
        );
        let (g, c) = (p.dl(go), cpu.download(&xo));
        p.record(name, g, c);
    }

    // attention: self (sq = sk), cross (sk ≠ sq), short sequences, d = 128.
    for &(heads, sq, sk, d) in &[
        (2, 5, 5, 16),
        (3, 70, 70, 64),
        (2, 100, 13, 128),
        (1, 33, 129, 128),
        (12, 200, 200, 128),
        (3, 130, 512, 128),
    ] {
        let q = rng.normal(heads * sq * d);
        let k = rng.normal(heads * sk * d);
        let v = rng.normal(heads * sk * d);
        let (gq, gk, gv, go) = (
            be.upload(&q),
            be.upload(&k),
            be.upload(&v),
            be.alloc(sq * heads * d),
        );
        be.attention(&gq, &gk, &gv, heads, sq, sk, d, &go);
        let (cq, ck, cv, co) = (
            cpu.upload(&q),
            cpu.upload(&k),
            cpu.upload(&v),
            cpu.alloc(sq * heads * d),
        );
        cpu.attention(&cq, &ck, &cv, heads, sq, sk, d, &co);
        let (g, c) = (p.dl(go), cpu.download(&co));
        p.record(format!("attention h{heads} {sq}x{sk} d{d}"), g, c);
    }

    // K/V cache: stores in two runs (one landing mid-cache), attention over
    // the valid prefix of a larger cache read in place, f32 and 16-bit.
    for &(heads, sq, valid, cap, d, half) in &[
        (3, 70, 130, 200, 128, false),
        (3, 70, 130, 200, 128, true),
        (2, 33, 64, 96, 64, true),
        (12, 100, 300, 300, 128, true),
    ] {
        let (strided, can_half) = be.kv_caps(d);
        let half = half && can_half;
        let cap = if strided { cap } else { valid };
        let n = valid + 7; // source rows; the store takes rows 3 .. 3 + valid
        let (q, k, v) = (
            rng.normal(heads * sq * d),
            rng.normal(heads * n * d),
            rng.normal(heads * n * d),
        );
        let a = valid / 3;
        let (gq, gk, gv, gkc, gvc, go) = (
            be.upload(&q),
            be.upload(&k),
            be.upload(&v),
            be.alloc_kv(heads * cap * d, half),
            be.alloc_kv(heads * cap * d, half),
            be.alloc(sq * heads * d),
        );
        // rows 3 .. 3 + a to cache rows 0 .. a; the rest after them.
        be.kv_store(&gk, n, 3, a, heads, d, &gkc, 0, cap, half);
        be.kv_store(&gk, n, 3 + a, valid - a, heads, d, &gkc, a, cap, half);
        be.kv_store(&gv, n, 3, a, heads, d, &gvc, 0, cap, half);
        be.kv_store(&gv, n, 3 + a, valid - a, heads, d, &gvc, a, cap, half);
        be.attention_kv(&gq, &gkc, &gvc, heads, sq, valid, cap, d, half, &go);
        let (cq, ck, cv, ckc, cvc, co) = (
            cpu.upload(&q),
            cpu.upload(&k),
            cpu.upload(&v),
            cpu.alloc_kv(heads * cap * d, half),
            cpu.alloc_kv(heads * cap * d, half),
            cpu.alloc(sq * heads * d),
        );
        cpu.kv_store(&ck, n, 3, a, heads, d, &ckc, 0, cap, half);
        cpu.kv_store(&ck, n, 3 + a, valid - a, heads, d, &ckc, a, cap, half);
        cpu.kv_store(&cv, n, 3, a, heads, d, &cvc, 0, cap, half);
        cpu.kv_store(&cv, n, 3 + a, valid - a, heads, d, &cvc, a, cap, half);
        cpu.attention_kv(&cq, &ckc, &cvc, heads, sq, valid, cap, d, half, &co);
        let want = cpu.download(&co);
        p.record(
            format!(
                "kv cache h{heads} {sq}x{valid}/{cap} d{d}{}",
                if half { " f16" } else { "" }
            ),
            p.dl(go),
            want,
        );
    }

    // TriAttention's KV compression ops on a cache filled through kv_store:
    // the trigonometric scores of a dynamic region (both offset
    // aggregations) and the per-head gather of kept rows, f32 and 16-bit.
    for &(heads, rows, cap, d, half, agg_max) in &[
        (3, 130, 200, 128, false, false),
        (3, 130, 200, 128, true, true),
        (2, 64, 96, 64, true, false),
        (2, 57, 72, 12, false, true),
    ] {
        use longlive_core::triattn::{TriScore, TriStats};
        let (strided, can_half) = be.kv_caps(d);
        let half = half && can_half;
        let (tpf, grid_w) = (6, 3);
        let sink = tpf;
        let dyn_len = rows - sink - tpf;
        let stats = TriStats::synthetic(1, heads, d / 2, 40 + heads as u64).table();
        let om = longlive_core::triattn::omega(d, 10000.0);
        let g = TriScore {
            tpf,
            grid_w,
            pos0: 4 * tpf + sink,
            current_end_frame: (4 * tpf + rows) / tpf + 1,
            offsets: 8,
            agg_max,
        };
        let k = rng.normal(heads * rows * d);
        let n = rows / 2;
        // Sorted distinct rows per head, as a compression keeps them.
        let keep: Vec<u32> = (0..heads)
            .flat_map(|h| {
                let mut idx: Vec<u32> = (0..rows as u32).collect();
                for i in (1..idx.len()).rev() {
                    let u = (rng.uniform(1, 1.0)[0] + 1.0) * 0.5;
                    let j = ((u * (i + 1) as f32) as usize).min(i);
                    idx.swap(i, j);
                }
                idx.truncate(n);
                idx.sort_unstable();
                let _ = h;
                idx
            })
            .collect();
        let q = rng.normal(heads * 5 * d);
        #[allow(clippy::too_many_arguments)]
        fn fill<T: Backend>(
            be: &T,
            k: &[f32],
            q: &[f32],
            keep: &[u32],
            stats: &[f32],
            om: &[f32],
            g: &longlive_core::triattn::TriScore,
            (heads, rows, cap, d, half): (usize, usize, usize, usize, bool),
            (sink, dyn_len, n, strided): (usize, usize, usize, bool),
        ) -> (T::Buf, T::Buf, T::Buf) {
            let kc = be.alloc_kv(heads * cap * d, half);
            be.kv_store(&be.upload(k), rows, 0, rows, heads, d, &kc, 0, cap, half);
            let out = be.alloc_words(heads * dyn_len);
            be.kv_tri_scores(
                &kc,
                heads,
                cap,
                d,
                half,
                sink,
                dyn_len,
                &be.upload_table(stats),
                0,
                &be.upload_table(om),
                g,
                &out,
                0,
            );
            let dst = be.alloc_kv(heads * cap * d, half);
            be.kv_gather(&kc, heads, cap, d, half, &be.upload_words(keep), 0, n, &dst);
            // The gathered rows read back through attention where the cache
            // is read in place, else as they are (CUDA's bf16 cache).
            let att = be.alloc(5 * heads * d);
            if strided {
                let vdst = be.alloc_kv(heads * cap * d, half);
                be.kv_gather(
                    &kc,
                    heads,
                    cap,
                    d,
                    half,
                    &be.upload_words(keep),
                    0,
                    n,
                    &vdst,
                );
                be.attention_kv(&be.upload(q), &dst, &vdst, heads, 5, n, cap, d, half, &att);
            }
            (out, dst, att)
        }
        let shape = (heads, rows, cap, d, half);
        let plan = (sink, dyn_len, n, strided);
        let (go, gd, ga) = fill(be, &k, &q, &keep, &stats, &om, &g, shape, plan);
        let (co, cd, ca) = fill(cpu, &k, &q, &keep, &stats, &om, &g, shape, plan);
        let tag = format!(
            "h{heads} {rows}/{cap} d{d}{}{}",
            if half { " f16" } else { "" },
            if agg_max { " max" } else { "" }
        );
        p.record(format!("kv tri scores {tag}"), p.dl(go), cpu.download(&co));
        if strided {
            p.record(
                format!("kv gather {tag} (attention)"),
                p.dl(ga),
                cpu.download(&ca),
            );
        } else {
            let (g, c) = (be.download(&gd), cpu.download(&cd));
            let pick = |x: &[f32]| -> Vec<f32> {
                (0..heads)
                    .flat_map(|h| x[h * cap * d..][..n * d].to_vec())
                    .collect()
            };
            p.record_now(format!("kv gather {tag}"), pick(&g), pick(&c));
        }
    }

    // VSA: partial tiles in every axis, two head dims, two sparsities. The
    // inputs are bf16-representable like the model-grid cases': bf16 upload
    // rounding alone moved (5, 6, 9) by 0.29 from its f32 oracle once the
    // RNG draw changed (a top-k near-tie), which CUDA was charged for.
    for &(grid, heads, d, sparsity) in &[
        ((5, 6, 9), 2, 128, 0.75),
        ((4, 8, 8), 3, 16, 0.5),
        ((9, 5, 7), 1, 64, 0.8),
    ] {
        let spec = longlive_core::vsa::VsaSpec::new(grid, heads, d, sparsity);
        let s = spec.plan.seq;
        let (q, k, v, g) = (
            bf(rng.normal(heads * s * d)),
            bf(rng.normal(heads * s * d)),
            bf(rng.normal(heads * s * d)),
            bf(rng.normal(heads * s * d)),
        );
        let (gq, gk, gv, gg, go) = (
            be.upload(&q),
            be.upload(&k),
            be.upload(&v),
            be.upload(&g),
            be.alloc(s * heads * d),
        );
        let st = be.vsa_prepare(&spec);
        be.vsa_attention(&gq, &gk, &gv, &gg, &st, &go);
        let (cq, ck, cv, cg, co) = (
            cpu.upload(&q),
            cpu.upload(&k),
            cpu.upload(&v),
            cpu.upload(&g),
            cpu.alloc(s * heads * d),
        );
        let cs = cpu.vsa_prepare(&spec);
        cpu.vsa_attention(&cq, &ck, &cv, &cg, &cs, &co);
        let (gout, cout) = (p.dl(go), cpu.download(&co));
        p.record(
            format!(
                "vsa {grid:?} h{heads} d{d} topk {}/{}",
                spec.topk,
                spec.plan.num_tiles()
            ),
            gout,
            cout,
        );
    }

    // patchify / unpatchify / dmd_step / tanh_clamp.
    let (c, t, hh, ww, pp) = (3, 2, 6, 10, 2);
    let lat = rng.normal(c * t * hh * ww);
    {
        let (gl, go) = (be.upload(&lat), be.alloc(lat.len()));
        be.patchify(&gl, c, t, hh, ww, pp, &go);
        let (cl, co) = (cpu.upload(&lat), cpu.alloc(lat.len()));
        cpu.patchify(&cl, c, t, hh, ww, pp, &co);
        let (g, cc) = (p.dl(go), cpu.download(&co));
        p.record("patchify", g, cc);
        let (gu, cu) = (be.alloc(lat.len()), cpu.alloc(lat.len()));
        be.unpatchify(&gl, c, t, hh, ww, pp, &gu);
        cpu.unpatchify(&cl, c, t, hh, ww, pp, &cu);
        let (g, cc) = (p.dl(gu), cpu.download(&cu));
        p.record("unpatchify", g, cc);
    }
    {
        let n = 1001;
        let (x, v, e) = (rng.normal(n), rng.normal(n), rng.normal(n));
        let (gx, gv, ge) = (be.upload(&x), be.upload(&v), be.upload(&e));
        be.dmd_step(&gx, &gv, Some(&ge), 0.757, 0.522, n);
        be.tanh_clamp(&gx, n, 3.0);
        let (cx, cv, ce) = (cpu.upload(&x), cpu.upload(&v), cpu.upload(&e));
        cpu.dmd_step(&cx, &cv, Some(&ce), 0.757, 0.522, n);
        cpu.tanh_clamp(&cx, n, 3.0);
        let (g, c) = (p.dl(gx), cpu.download(&cx));
        p.record("dmd_step + tanh_clamp", g, c);
    }

    // MemRoPE cache ops: rope_heads between strided head layouts, kv_ema
    // (initialising and blending) on a [heads, rows, d] cache.
    {
        let (heads, rows, d, stride) = (3, 37, 24, 50 * 24);
        let src = rng.normal(heads * stride);
        let half = d / 2;
        let ang: Vec<f32> = (0..rows * half)
            .map(|i| (i as f32 * 0.37).sin() * 3.0)
            .collect();
        let (cs, sn): (Vec<f32>, Vec<f32>) = ang.iter().map(|a| (a.cos(), a.sin())).unzip();
        let n_out = heads * rows * d + 5;
        let gs = be.upload(&src);
        let go = be.alloc(n_out);
        let (gc, gn) = (be.upload_table(&cs), be.upload_table(&sn));
        be.rope_heads(
            &gs,
            2 * d,
            stride,
            &go,
            5,
            rows * d,
            heads,
            rows,
            d,
            (&gc, &gn),
        );
        let cs_ = cpu.upload(&src);
        let co = cpu.alloc(n_out);
        let (cc, cn) = (cpu.upload_table(&cs), cpu.upload_table(&sn));
        cpu.rope_heads(
            &cs_,
            2 * d,
            stride,
            &co,
            5,
            rows * d,
            heads,
            rows,
            d,
            (&cc, &cn),
        );
        let (g, c) = (p.dl(go), cpu.download(&co));
        p.record("rope_heads 3x37x24 (strided)", g, c);

        let frame = 6;
        let buf = rng.normal(heads * stride);
        let gb = be.upload(&buf);
        let cb = cpu.upload(&buf);
        // First eviction: both memory frames become the mean of 3 frames;
        // then a blend with the long / short rates.
        be.kv_ema(
            &gb,
            heads,
            stride,
            d,
            5 * frame,
            3 * frame,
            frame,
            frame,
            [1.0, 1.0],
        );
        cpu.kv_ema(
            &cb,
            heads,
            stride,
            d,
            5 * frame,
            3 * frame,
            frame,
            frame,
            [1.0, 1.0],
        );
        be.kv_ema(
            &gb,
            heads,
            stride,
            d,
            3 * frame + 1,
            2 * frame + 3,
            frame,
            frame,
            [0.01, 0.1],
        );
        cpu.kv_ema(
            &cb,
            heads,
            stride,
            d,
            3 * frame + 1,
            2 * frame + 3,
            frame,
            frame,
            [0.01, 0.1],
        );
        let (g, c) = (p.dl(gb), cpu.download(&cb));
        p.record("kv_ema init + blend 3x50x24", g, c);
    }

    // conv2d: 3×3 with concat + upsample + epilogues, 1×1.
    let cases = [
        (
            ConvShape {
                frames: 2,
                cin_a: 5,
                cin_b: 3,
                cout: 7,
                h: 9,
                w: 11,
                upsample: false,
                k: 3,
            },
            0u8,
        ),
        (
            ConvShape {
                frames: 3,
                cin_a: 4,
                cin_b: 0,
                cout: 6,
                h: 5,
                w: 7,
                upsample: true,
                k: 3,
            },
            1,
        ),
        (
            ConvShape {
                frames: 1,
                cin_a: 6,
                cin_b: 0,
                cout: 6,
                h: 8,
                w: 8,
                upsample: false,
                k: 3,
            },
            2,
        ),
        (
            ConvShape {
                frames: 2,
                cin_a: 8,
                cin_b: 0,
                cout: 16,
                h: 6,
                w: 5,
                upsample: false,
                k: 1,
            },
            0,
        ),
        // Tensor-core tiling on CUDA: many K tiles, two N tiles + tail,
        // concat + upsample, M tail.
        (
            ConvShape {
                frames: 2,
                cin_a: 40,
                cin_b: 24,
                cout: 72,
                h: 13,
                w: 17,
                upsample: true,
                k: 3,
            },
            2,
        ),
        (
            ConvShape {
                frames: 3,
                cin_a: 130,
                cin_b: 0,
                cout: 3,
                h: 11,
                w: 9,
                upsample: false,
                k: 1,
            },
            1,
        ),
        // PReLU (the upscaler): slopes indexed past the first N tile.
        (
            ConvShape {
                frames: 2,
                cin_a: 64,
                cin_b: 0,
                cout: 72,
                h: 9,
                w: 10,
                upsample: false,
                k: 3,
            },
            3,
        ),
        // CUDA's im2col + cuBLAS path (upsampling, cin ≥ 64, ≥ 1024 output
        // pixels): the residual, concat + PReLU, 1×1 through the upsample.
        (
            ConvShape {
                frames: 2,
                cin_a: 64,
                cin_b: 0,
                cout: 40,
                h: 12,
                w: 13,
                upsample: true,
                k: 3,
            },
            2,
        ),
        (
            ConvShape {
                frames: 1,
                cin_a: 40,
                cin_b: 24,
                cout: 24,
                h: 17,
                w: 16,
                upsample: true,
                k: 3,
            },
            3,
        ),
        (
            ConvShape {
                frames: 2,
                cin_a: 64,
                cin_b: 0,
                cout: 16,
                h: 16,
                w: 9,
                upsample: true,
                k: 1,
            },
            0,
        ),
    ];
    for (s, ep) in cases {
        let a = rng.normal(s.frames * s.cin_a * s.h * s.w);
        let b = rng.normal(s.frames * s.cin_b * s.h * s.w);
        let w = rng.uniform(s.cout * s.k_len(), 0.3);
        let bias = rng.normal(s.cout);
        let r = rng.normal(s.out_len());
        let (ga, gb, gw, gbias, gr, go) = (
            be.upload(&a),
            be.upload(&b),
            be.weight(&w, s.cout, s.k_len()),
            be.upload(&bias),
            be.upload(&r),
            be.alloc(s.out_len()),
        );
        let (ca, cb, cw, cbias, cr, co) = (
            cpu.upload(&a),
            cpu.upload(&b),
            cpu.weight(&w, s.cout, s.k_len()),
            cpu.upload(&bias),
            cpu.upload(&r),
            cpu.alloc(s.out_len()),
        );
        let (gep, cep) = match ep {
            1 => (ConvEpilogue::Relu, ConvEpilogue::Relu),
            2 => (ConvEpilogue::AddRelu(&gr), ConvEpilogue::AddRelu(&cr)),
            3 => (ConvEpilogue::Prelu(&gr), ConvEpilogue::Prelu(&cr)),
            _ => (ConvEpilogue::None, ConvEpilogue::None),
        };
        let has_b = s.cin_b > 0;
        be.conv2d(&ga, has_b.then_some(&gb), &s, &gw, Some(&gbias), gep, &go);
        cpu.conv2d(&ca, has_b.then_some(&cb), &s, &cw, Some(&cbias), cep, &co);
        let (g, c) = (p.dl(go), cpu.download(&co));
        p.record(
            format!(
                "conv2d k{} cin {}+{} up={} ep={ep}",
                s.k, s.cin_a, s.cin_b, s.upsample
            ),
            g,
            c,
        );
    }
    vae_ops(p, rng);
}

/// The Wan VAE encoder's ops: conv3d (causal 3³ with the residual add, the
/// spatial stride-2 downsample, the strided time conv, 1×1×1; M / N / K
/// tails and several tensor-core K tiles on CUDA), channel_norm (with and
/// without SiLU / gamma), avg_down3d (odd frame counts for the front
/// padding, channel groups, the residual) and wide-head attention.
fn vae_ops<B: Backend>(p: &mut Pair<'_, B>, rng: &mut Rng) {
    let (be, cpu) = (p.be, &Cpu);
    let k333 = |cin, cout, t, h, w| Conv3dShape::causal(cin, cout, t, h, w, 3);
    let cases = [
        (k333(5, 7, 3, 9, 11), 0u8),
        (k333(40, 72, 4, 7, 10), 4),
        (k333(12, 20, 6, 8, 12), 1),
        (
            Conv3dShape {
                cin: 9,
                cout: 9,
                t: 3,
                h: 10,
                w: 14,
                k: (1, 3, 3),
                stride: (1, 2, 2),
                pad_t: (0, 0),
                pad_h: (0, 1),
                pad_w: (0, 1),
            },
            0,
        ),
        (
            Conv3dShape {
                cin: 70,
                cout: 70,
                t: 5,
                h: 4,
                w: 6,
                k: (3, 1, 1),
                stride: (2, 1, 1),
                pad_t: (0, 0),
                pad_h: (0, 0),
                pad_w: (0, 0),
            },
            2,
        ),
        (
            Conv3dShape {
                cin: 130,
                cout: 3,
                t: 2,
                h: 11,
                w: 9,
                k: (1, 1, 1),
                stride: (1, 1, 1),
                pad_t: (0, 0),
                pad_h: (0, 0),
                pad_w: (0, 0),
            },
            0,
        ),
        // CUDA's im2col + cuBLAS path (cin ≥ 64, k_len % 8 == 0, ≥ 1024
        // output voxels; planes not multiples of 8): causal 3³ with the
        // residual, one cached frame in front, the stride-2 downsample, the
        // strided time conv, 1×1×1 (the input read as the column block).
        (k333(64, 40, 2, 20, 27), 4),
        (
            Conv3dShape {
                pad_t: (1, 0),
                ..k333(72, 64, 3, 23, 24)
            },
            0,
        ),
        (
            Conv3dShape {
                cin: 64,
                cout: 24,
                t: 2,
                h: 50,
                w: 46,
                k: (1, 3, 3),
                stride: (1, 2, 2),
                pad_t: (0, 0),
                pad_h: (0, 1),
                pad_w: (0, 1),
            },
            2,
        ),
        (
            Conv3dShape {
                cin: 64,
                cout: 32,
                t: 5,
                h: 24,
                w: 23,
                k: (3, 1, 1),
                stride: (2, 1, 1),
                pad_t: (0, 0),
                pad_h: (0, 0),
                pad_w: (0, 0),
            },
            1,
        ),
        (
            Conv3dShape {
                cin: 64,
                cout: 24,
                t: 3,
                h: 19,
                w: 19,
                k: (1, 1, 1),
                stride: (1, 1, 1),
                pad_t: (0, 0),
                pad_h: (0, 0),
                pad_w: (0, 0),
            },
            0,
        ),
    ];
    for (s, ep) in cases {
        let x = rng.normal(s.in_len());
        let w = rng.uniform(s.cout * s.k_len(), 0.3);
        let bias = rng.normal(s.cout);
        let r = rng.normal(s.out_len());
        let (gx, gw, gbias, gr, go) = (
            be.upload(&x),
            be.weight(&w, s.cout, s.k_len()),
            be.upload(&bias),
            be.upload(&r),
            be.alloc(s.out_len()),
        );
        let (cx, cw, cbias, cr, co) = (
            cpu.upload(&x),
            cpu.weight(&w, s.cout, s.k_len()),
            cpu.upload(&bias),
            cpu.upload(&r),
            cpu.alloc(s.out_len()),
        );
        let (gep, cep) = match ep {
            1 => (ConvEpilogue::Relu, ConvEpilogue::Relu),
            2 => (ConvEpilogue::AddRelu(&gr), ConvEpilogue::AddRelu(&cr)),
            4 => (ConvEpilogue::Add(&gr), ConvEpilogue::Add(&cr)),
            _ => (ConvEpilogue::None, ConvEpilogue::None),
        };
        let with_bias = ep != 1;
        be.conv3d(&gx, &s, &gw, with_bias.then_some(&gbias), gep, &go);
        cpu.conv3d(&cx, &s, &cw, with_bias.then_some(&cbias), cep, &co);
        let (g, c) = (p.dl(go), cpu.download(&co));
        p.record(
            format!(
                "conv3d {}->{} k{:?} s{:?} {}x{}x{} ep={ep}",
                s.cin, s.cout, s.k, s.stride, s.t, s.h, s.w
            ),
            g,
            c,
        );
    }

    for &(t, c, hw, gamma, silu) in &[
        (1, 5, 37, true, true),
        (3, 64, 70, true, false),
        (2, 160, 300, false, true),
    ] {
        let x = rng.normal(t * c * hw);
        let gm: Vec<f32> = rng.uniform(c, 0.5).into_iter().map(|v| 1.0 + v).collect();
        let (gx, gg, go) = (be.upload(&x), be.upload(&gm), be.alloc(t * c * hw));
        let (cx, cg, co) = (cpu.upload(&x), cpu.upload(&gm), cpu.alloc(t * c * hw));
        be.channel_norm(&gx, t, c, hw, gamma.then_some(&gg), 1e-24, silu, &go);
        cpu.channel_norm(&cx, t, c, hw, gamma.then_some(&cg), 1e-24, silu, &co);
        let (g, cc) = (p.dl(go), cpu.download(&co));
        p.record(
            format!("channel_norm t{t} c{c} hw{hw} gamma={gamma} silu={silu}"),
            g,
            cc,
        );
    }

    for &(c, t, h, w, stride, group, add) in &[
        (5, 1, 6, 8, (1, 2, 2), 2, true),
        (4, 3, 4, 6, (2, 2, 2), 4, false),
        (6, 5, 6, 10, (2, 2, 2), 3, true),
        (8, 4, 8, 8, (1, 2, 2), 1, false),
    ] {
        let (st, sh, sw) = stride;
        let ot = (longlive_core::backend::avg_down_pad(t, st) + t) / st;
        let n = ot * c * st * sh * sw / group * (h / sh) * (w / sw);
        let x = rng.normal(c * t * h * w);
        let r = rng.normal(n);
        let (gx, gr, go) = (be.upload(&x), be.upload(&r), be.alloc(n));
        let (cx, cr, co) = (cpu.upload(&x), cpu.upload(&r), cpu.alloc(n));
        be.avg_down3d(&gx, c, t, h, w, stride, group, add.then_some(&gr), &go);
        cpu.avg_down3d(&cx, c, t, h, w, stride, group, add.then_some(&cr), &co);
        let (g, cc) = (p.dl(go), cpu.download(&co));
        p.record(
            format!("avg_down3d c{c} t{t} {h}x{w} s{stride:?} g{group} add={add}"),
            g,
            cc,
        );
    }

    // dup_up3d (the decoder's residual up blocks): the three Wan 2.2 shapes
    // (repeats 8 / 4 / 2), the first chunk's dropped frame, without a residual.
    for &(c, t, h, w, stride, repeats, drop, add) in &[
        (6, 1, 3, 5, (2, 2, 2), 8, 1, true),
        (6, 2, 3, 4, (2, 2, 2), 4, 0, true),
        (4, 4, 5, 3, (1, 2, 2), 2, 0, true),
        (3, 3, 2, 7, (2, 2, 2), 8, 1, false),
    ] {
        let (co, ot, oh, ow) =
            longlive_core::backend::dup_up_dims(c, t, h, w, stride, repeats, drop);
        let n = ot * co * oh * ow;
        let x = rng.normal(c * t * h * w);
        let r = rng.normal(n);
        let (gx, gr, go) = (be.upload(&x), be.upload(&r), be.alloc(n));
        let (cx, cr, co_) = (cpu.upload(&x), cpu.upload(&r), cpu.alloc(n));
        be.dup_up3d(
            &gx,
            c,
            t,
            h,
            w,
            stride,
            repeats,
            drop,
            add.then_some(&gr),
            &go,
        );
        cpu.dup_up3d(
            &cx,
            c,
            t,
            h,
            w,
            stride,
            repeats,
            drop,
            add.then_some(&cr),
            &co_,
        );
        let (g, cc) = (p.dl(go), cpu.download(&co_));
        p.record(
            format!("dup_up3d c{c} t{t} {h}x{w} s{stride:?} r{repeats} drop{drop} add={add}"),
            g,
            cc,
        );
    }

    // Wide heads (the VAE's mid attention is one head of 4 × base width):
    // one and two 128-wide channel halves, key chunk tails.
    for &(heads, sq, sk, d) in &[(1, 33, 33, 160), (2, 20, 140, 132), (1, 70, 70, 640)] {
        let q = rng.normal(heads * sq * d);
        let k = rng.normal(heads * sk * d);
        let v = rng.normal(heads * sk * d);
        let (gq, gk, gv, go) = (
            be.upload(&q),
            be.upload(&k),
            be.upload(&v),
            be.alloc(sq * heads * d),
        );
        be.attention(&gq, &gk, &gv, heads, sq, sk, d, &go);
        let (cq, ck, cv, co) = (
            cpu.upload(&q),
            cpu.upload(&k),
            cpu.upload(&v),
            cpu.alloc(sq * heads * d),
        );
        cpu.attention(&cq, &ck, &cv, heads, sq, sk, d, &co);
        let (g, c) = (p.dl(go), cpu.download(&co));
        p.record(format!("attention h{heads} {sq}x{sk} d{d} (wide)"), g, c);
    }
}

/// The tiny Wan VAE encoder (synthetic weights) on both backends: a 9-frame
/// clip (the first-frame chunk and two chunks of 4, so every time cache and
/// the strided time convs are used) and a memory-block-like 5-frame clip on a
/// wider model whose mid attention has a 160-wide head.
fn wan_vae<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::wan_vae::{WanVaeConfig, WanVaeEncoder};
    let (be, cpu) = (p.be, &Cpu);
    for &(base, t, h, w, seed) in &[(8, 9, 32, 48, 21u64), (40, 5, 32, 32, 22)] {
        let cfg = WanVaeConfig::tiny(base, 8);
        let src = Synthetic { seed };
        let g = WanVaeEncoder::from_source(be, &src, cfg.clone()).expect("synthetic VAE");
        let c = WanVaeEncoder::from_source(cpu, &src, cfg).expect("synthetic VAE");
        let video = Rng::new(seed).uniform(3 * t * h * w, 1.0);
        let gz = g.encode(be, &video, t, h, w).expect("encode");
        let cz = c.encode(cpu, &video, t, h, w).expect("encode");
        p.record(
            format!("tiny Wan VAE encoder base {base}, {t}x{h}x{w} (posterior mean)"),
            gz,
            cz,
        );
    }
    wan_vae_decoder(p);
}

/// The tiny Wan VAE decoders (synthetic weights) on both backends, streamed
/// as a rollout hands them blocks: Wan 2.2's layout (residual, DupUp3D,
/// patch 2; at decoder width 40 the mid attention has a 160-wide head) and
/// Wan 2.1's, a one-frame first block then two-frame blocks, so every time
/// cache, the first-chunk drops and the cached time-upsample convs run.
fn wan_vae_decoder<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::wan_vae::WanVaeConfig;
    use crate::wan_vae_decoder::WanVaeDecoder;
    let (be, cpu) = (p.be, &Cpu);
    let cases = [
        ("2.2", WanVaeConfig::tiny(8, 8), 2, 3, 31u64),
        ("2.2", WanVaeConfig::tiny(40, 8), 2, 2, 32),
        ("2.1", WanVaeConfig::tiny_wan21(8, 6), 3, 4, 33),
    ];
    for (layout, cfg, h, w, seed) in cases {
        let src = Synthetic { seed };
        let base = cfg.decoder_base_dim;
        let g = WanVaeDecoder::from_source(be, &src, cfg.clone()).expect("synthetic VAE");
        let c = WanVaeDecoder::from_source(cpu, &src, cfg.clone()).expect("synthetic VAE");
        let (mut gs, mut cs) = (g.stream(), c.stream());
        let mut rng = Rng::new(seed);
        for n in [1, 2, 2] {
            let z = rng.uniform(cfg.z_dim * n * h * w, 1.0);
            let gf = g.push_host(be, &mut gs, &z, n, h, w).expect("decode");
            let cf = c.push_host(cpu, &mut cs, &z, n, h, w).expect("decode");
            let at = cs.frames_out() - cf.frames;
            let got = p.dl(gf.buf);
            p.record(
                format!(
                    "tiny Wan {layout} VAE decoder width {base}, {n} latent frames at pixel frame {at}"
                ),
                got,
                cpu.download(&cf.buf),
            );
        }
    }
}

/// The tiny DiT for 3 DMD steps and the tiny TAEHV, synthetic weights, both backends.
fn model<B: Backend>(p: &mut Pair<'_, B>) {
    let (be, cpu) = (p.be, &Cpu);
    let cfg = WanConfig::tiny();
    let tae = TaeConfig::tiny();
    let src = Synthetic { seed: 3 };
    let g = Geometry {
        width: 64,
        height: 32,
        frames: 9,
    };
    let embeds = Rng::new(5).normal(cfg.text_len * cfg.text_dim);
    let opt = Options {
        geometry: g,
        seed: 11,
        ffn_chunk: 7,
        tae_chunk: 2,
        attention: Some(crate::dit::Attention::Dense),
    };
    let gp = Pipeline {
        dit: WanDit::load(be, cfg.clone(), &src).unwrap(),
        tae: Some(TaeHv::load(be, tae.clone(), &src).unwrap()),
        schedule: DmdSchedule::fastwan_1_3b(),
    };
    let cp = Pipeline {
        dit: WanDit::load(cpu, cfg.clone(), &src).unwrap(),
        tae: Some(TaeHv::load(cpu, tae, &src).unwrap()),
        schedule: DmdSchedule::fastwan_1_3b(),
    };
    let (mut t1, mut t2) = (Timings::default(), Timings::default());
    let gl = gp.denoise(be, &embeds, &opt, &mut t1).unwrap();
    let cl = cp.denoise(cpu, &embeds, &opt, &mut t2).unwrap();
    p.record("tiny DiT, 3 DMD steps (latent)", gl.clone(), cl.clone());
    // LongLive-Plug's dense sampler: 4 UniPC steps at shift 5, CFG 3.
    let neg = Rng::new(6).normal(cfg.text_len * cfg.text_dim);
    let (mut t3, mut t4) = (Timings::default(), Timings::default());
    let gu = gp
        .denoise_unipc(
            be,
            &embeds,
            Some(&neg),
            4,
            5.0,
            3.0,
            &opt,
            &mut t3,
            &mut |_| {},
        )
        .unwrap();
    let cu = cp
        .denoise_unipc(
            cpu,
            &embeds,
            Some(&neg),
            4,
            5.0,
            3.0,
            &opt,
            &mut t4,
            &mut |_| {},
        )
        .unwrap();
    p.record("tiny DiT, 4 UniPC steps, CFG 3 (latent)", gu, cu);
    // Decode the *same* latent on both (float frames, not 8-bit: a one-level
    // rounding flip is not an error), so decoder error is not compounded.
    let (lt, lh, lw) = g.latent_for(&cfg);
    let (gt, ct) = (gp.tae.as_ref().unwrap(), cp.tae.as_ref().unwrap());
    let ch = gt.cfg.latent_channels;
    let plane = lh * lw;
    let mut z = Vec::with_capacity(cl.len());
    for f in 0..lt {
        for c in 0..ch {
            z.extend_from_slice(&cl[(c * lt + f) * plane..][..plane]);
        }
    }
    let gf = gt.decode_chunk(be, &mut gt.state(), &z, lt, lh, lw).data;
    let cf = ct.decode_chunk(cpu, &mut ct.state(), &z, lt, lh, lw).data;
    p.record("tiny TAEHV decode (frames)", gf, cf);
}

/// `unpack_rgba8` (8-bit RGBA words → planar RGB in [0, 1], the upscaler's
/// input): exact up to the backend's activation precision.
fn unpack<B: Backend>(p: &mut Pair<'_, B>, rng: &mut Rng) {
    let (be, cpu) = (p.be, &Cpu);
    let (frames, plane) = (3, 7 * 11);
    let words: Vec<u32> = rng
        .uniform(frames * plane * 3, 1.0)
        .chunks_exact(3)
        .map(|c| {
            let q = |v: f32| ((v + 1.0) * 127.5) as u32;
            q(c[0]) | q(c[1]) << 8 | q(c[2]) << 16 | 0xff00_0000
        })
        .collect();
    let (gs, cs) = (be.upload_words(&words), cpu.upload_words(&words));
    let (go, co) = (be.alloc(frames * 3 * plane), cpu.alloc(frames * 3 * plane));
    be.unpack_rgba8(&gs, frames, plane, &go);
    cpu.unpack_rgba8(&cs, frames, plane, &co);
    p.record("unpack_rgba8 3 frames", p.dl(go), cpu.download(&co));
    // A frame range of packed words copied out (the upscaler's batches).
    let (gw, cw) = (be.alloc_words(2 * plane), cpu.alloc_words(2 * plane));
    be.copy(&gs, plane, &gw, 0, 2 * plane);
    cpu.copy(&cs, plane, &cw, 0, 2 * plane);
    p.record_rgba8(
        "copy of packed words (frames 1..3)",
        p.dl(gw),
        cpu.download(&cw),
    );
}

/// `pack_rgba8` (decoder / upscaler output → 8-bit RGBA), with and without
/// the residual, values straddling [0, 1]; compared as 8-bit levels.
fn pack<B: Backend>(p: &mut Pair<'_, B>, rng: &mut Rng) {
    use longlive_core::backend::PackShape;
    let (be, cpu) = (p.be, &Cpu);
    for (s, with_base) in [
        (
            PackShape {
                frames: 3,
                skip: 1,
                h: 5,
                w: 7,
                p: 2,
                down: 1,
            },
            false,
        ),
        (
            PackShape {
                frames: 2,
                skip: 0,
                h: 6,
                w: 9,
                p: 4,
                down: 1,
            },
            true,
        ),
        (
            PackShape {
                frames: 2,
                skip: 1,
                h: 5,
                w: 6,
                p: 4,
                down: 2,
            },
            true,
        ),
    ] {
        let total = s.skip + s.frames;
        let src: Vec<f32> = rng
            .uniform(total * 3 * s.p * s.p * s.h * s.w, 0.7)
            .into_iter()
            .map(|v| v + 0.4)
            .collect();
        let base: Vec<u32> = rng
            .uniform(total * s.h * s.w * 3, 1.0)
            .chunks_exact(3)
            .map(|c| {
                let q = |v: f32| ((v + 1.0) * 127.5) as u32;
                q(c[0]) | q(c[1]) << 8 | q(c[2]) << 16
            })
            .collect();
        let (gs, gb, go) = (
            be.upload(&src),
            be.upload_words(&base),
            be.alloc_words(s.pixels()),
        );
        let (cs, cb, co) = (
            cpu.upload(&src),
            cpu.upload_words(&base),
            cpu.alloc_words(s.pixels()),
        );
        be.pack_rgba8(&gs, with_base.then_some(&gb), &s, &go);
        cpu.pack_rgba8(&cs, with_base.then_some(&cb), &s, &co);
        p.record_rgba8(
            format!(
                "pack_rgba8 p{} down {} skip {} base {with_base} (≤1 level)",
                s.p, s.down, s.skip
            ),
            p.dl(go),
            cpu.download(&co),
        );
    }
}

/// The causal rollout end to end on the tiny model: four 2-frame blocks
/// through a 5-frame cache with a 1-frame sink (the third and fourth blocks
/// evict), four DMD steps each plus the clean rewrite; the GPU's latents vs
/// the CPU's, block by block (the cache carries any error forward).
fn causal<B: Backend>(p: &mut Pair<'_, B>) {
    causal_with(p, WanConfig::tiny(), false);
    // head_dim 32: the cache is read in place by the flash kernel (where the
    // backend can) and stored as 16-bit values.
    causal_with(p, WanConfig::tiny_vsa(), true);
}

fn causal_with<B: Backend>(p: &mut Pair<'_, B>, cfg: WanConfig, half_kv: bool) {
    use crate::causal::{CausalConfig, CausalRollout};
    let (be, cpu) = (p.be, &Cpu);
    let src = Synthetic { seed: 3 };
    let embeds = Rng::new(5).normal(cfg.text_len * cfg.text_dim);
    let ccfg = CausalConfig {
        block_frames: 2,
        cap_frames: 5,
        sink_frames: 1,
        timesteps: CausalConfig::self_forcing().timesteps,
        half_kv,
        memory: crate::causal::Memory::Window,
        ..CausalConfig::self_forcing()
    };
    let d = cfg.head_dim;
    let gd = WanDit::load(be, cfg.clone(), &src).unwrap();
    let cd = WanDit::load(cpu, cfg, &src).unwrap();
    let (gpr, cpr) = (
        gd.prepare_prompt(be, &embeds),
        cd.prepare_prompt(cpu, &embeds),
    );
    let mut g = CausalRollout::new(be, &gd, ccfg.clone(), (4, 6), 7, 21).unwrap();
    let mut c = CausalRollout::new(cpu, &cd, ccfg, (4, 6), 7, 21).unwrap();
    let (mut gl, mut cl) = (Vec::new(), Vec::new());
    for _ in 0..4 {
        let x = g.next_block(be, &gpr).unwrap();
        gl.extend(be.download(x));
        let x = c.next_block(cpu, &cpr).unwrap();
        cl.extend(cpu.download(x));
    }
    p.record(
        format!(
            "tiny causal rollout d{d}{}, 4 blocks, rolling cache (latent)",
            if half_kv { " f16 cache" } else { "" }
        ),
        gl,
        cl,
    );
}

/// The MemRoPE rollout (History Forcing's memory) on the tiny model: six
/// 2-frame blocks through a 7-frame cache (1 sink, 2 EMA, 2 recent, the
/// block): the fourth block evicts one frame and initialises the memory,
/// the fifth and sixth evict two and blend it. GPU latents vs the CPU's.
fn causal_memrope<B: Backend>(p: &mut Pair<'_, B>) {
    causal_memrope_with(p, WanConfig::tiny(), false);
    // head_dim 32: attention reads the strided cache in place where the
    // backend can; a 16-bit cache request is ignored with MemRoPE.
    causal_memrope_with(p, WanConfig::tiny_vsa(), true);
}

fn causal_memrope_with<B: Backend>(p: &mut Pair<'_, B>, cfg: WanConfig, half_kv: bool) {
    use crate::causal::{CausalConfig, CausalRollout, Memory};
    let (be, cpu) = (p.be, &Cpu);
    let d = cfg.head_dim;
    let src = Synthetic { seed: 3 };
    let embeds = Rng::new(5).normal(cfg.text_len * cfg.text_dim);
    let ccfg = CausalConfig {
        block_frames: 2,
        cap_frames: 7,
        sink_frames: 1,
        timesteps: CausalConfig::self_forcing().timesteps,
        half_kv,
        memory: Memory::MemRope {
            alpha_long: 0.01,
            alpha_short: 0.1,
        },
        ..CausalConfig::self_forcing()
    };
    let gd = WanDit::load(be, cfg.clone(), &src).unwrap();
    let cd = WanDit::load(cpu, cfg, &src).unwrap();
    let (gpr, cpr) = (
        gd.prepare_prompt(be, &embeds),
        cd.prepare_prompt(cpu, &embeds),
    );
    let mut g = CausalRollout::new(be, &gd, ccfg.clone(), (4, 6), 7, 21).unwrap();
    let mut c = CausalRollout::new(cpu, &cd, ccfg, (4, 6), 7, 21).unwrap();
    let (mut gl, mut cl) = (Vec::new(), Vec::new());
    for _ in 0..6 {
        let x = g.next_block(be, &gpr).unwrap();
        gl.extend(be.download(x));
        let x = c.next_block(cpu, &cpr).unwrap();
        cl.extend(cpu.download(x));
    }
    p.record(
        format!("tiny MemRoPE rollout d{d}, 6 blocks, EMA memory (latent)"),
        gl,
        cl,
    );
}

/// LongLive's rollouts on the tiny model, GPU latents vs the CPU's, block
/// by block:
/// - 1.0 interactive: 2-frame blocks through a 5-frame cache with a 1-frame
///   sink; prompt switches recache after block 1 (from frame 0) and after
///   block 3 (the full window, the sink kept);
/// - the same with Infinity-RoPE;
/// - 2.0 T2V: UniPC, a one-frame first block, scene cuts at blocks 2 and 4
///   (pinned shot sinks, RoPE offset 1.5 per shot);
/// - 2.0 I2V with CFG 3: the first block's frame 0 held at an image latent
///   at t = 0, a second cache for the negative prompt.
fn causal_longlive<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::causal::{BlockInput, CausalConfig, CausalRollout, Memory, Sampler};
    let (be, cpu) = (p.be, &Cpu);
    let cfg = WanConfig::tiny();
    let src = Synthetic { seed: 3 };
    let mut rng = Rng::new(5);
    let texts: Vec<Vec<f32>> = (0..3)
        .map(|_| rng.normal(cfg.text_len * cfg.text_dim))
        .collect();
    let gd = WanDit::load(be, cfg.clone(), &src).unwrap();
    let cd = WanDit::load(cpu, cfg.clone(), &src).unwrap();
    let gp: Vec<_> = texts.iter().map(|e| gd.prepare_prompt(be, e)).collect();
    let cp: Vec<_> = texts.iter().map(|e| cd.prepare_prompt(cpu, e)).collect();
    let v1 = CausalConfig {
        block_frames: 2,
        cap_frames: 5,
        sink_frames: 1,
        ..CausalConfig::longlive()
    };
    let v2 = CausalConfig {
        block_frames: 2,
        cap_frames: 6,
        sink_frames: 2,
        sampler: Sampler::UniPc {
            steps: 3,
            shift: 5.0,
        },
        shot_rope_offset: 1.5,
        independent_first_frame: true,
        ..CausalConfig::longlive2()
    };
    let image = rng.normal(cfg.in_channels * 4 * 6);
    type Step = (usize, bool, bool);
    // (prompt, switch before the block, scene cut)
    let interactive: Vec<Step> = vec![
        (0, false, false),
        (0, false, false),
        (1, true, false),
        (1, false, false),
        (2, true, false),
        (2, false, false),
    ];
    let shots: Vec<Step> = vec![
        (0, false, false),
        (0, false, false),
        (1, false, true),
        (1, false, false),
        (2, false, true),
        (2, false, false),
    ];
    // TriAttention on the 1.0 window (30 tokens: 5 frames of 6): a budget
    // of 3 frames with the last frame kept, compressed after every block
    // (the released recipe) and every other block (so the window also
    // rolls), per (layer, head) and per head with max offsets.
    let tri = |every: usize, pruning: longlive_core::triattn::Pruning, agg_max: bool| {
        use longlive_core::triattn::{OffsetAgg, TriConfig, TriStats};
        Some(crate::causal::KvCompress {
            cfg: TriConfig {
                budget_tokens: 18,
                every_frames: every,
                keep_last_frames: 1,
                pruning,
                offsets: if agg_max {
                    OffsetAgg::Max
                } else {
                    OffsetAgg::Mean
                },
                offset_max_frames: 128,
                normalize: true,
            },
            stats: std::sync::Arc::new(TriStats::synthetic(
                cfg.layers,
                cfg.heads,
                cfg.head_dim / 2,
                9,
            )),
        })
    };
    let cases: Vec<(String, CausalConfig, &Vec<Step>, bool)> = vec![
        (
            "tiny LongLive 1.0 rollout, prompt switches with recache (latent)".into(),
            v1.clone(),
            &interactive,
            false,
        ),
        (
            "tiny LongLive 1.0 rollout, TriAttention-compressed window, switches (latent)".into(),
            CausalConfig {
                tri: tri(2, longlive_core::triattn::Pruning::LayerPerHead, false),
                ..v1.clone()
            },
            &interactive,
            false,
        ),
        (
            "tiny LongLive 1.0 rollout, TriAttention every other block, per head, max (latent)"
                .into(),
            CausalConfig {
                tri: tri(
                    4,
                    longlive_core::triattn::Pruning::PerHead { layer_max: true },
                    true,
                ),
                ..v1.clone()
            },
            &interactive,
            false,
        ),
        (
            "tiny LongLive 1.0 Infinity-RoPE rollout with switches (latent)".into(),
            CausalConfig {
                memory: Memory::Relative,
                ..v1
            },
            &interactive,
            false,
        ),
        (
            "tiny LongLive 2.0 rollout, UniPC, scene cuts, pinned sinks (latent)".into(),
            v2.clone(),
            &shots,
            false,
        ),
        (
            "tiny LongLive 2.0 I2V rollout, CFG 3 (latent)".into(),
            CausalConfig {
                guidance_scale: 3.0,
                ..v2.clone()
            },
            &shots,
            true,
        ),
    ];
    for (name, ccfg, steps, i2v) in cases {
        let cfg_on = ccfg.guidance_scale != 1.0;
        let mut g = CausalRollout::new(be, &gd, ccfg.clone(), (4, 6), 7, 21).unwrap();
        let mut c = CausalRollout::new(cpu, &cd, ccfg, (4, 6), 7, 21).unwrap();
        if i2v {
            g.set_image(be, &image).unwrap();
            c.set_image(cpu, &image).unwrap();
        }
        let (mut gl, mut cl) = (Vec::new(), Vec::new());
        for &(pi, switch, cut) in steps.iter() {
            if switch {
                g.switch_prompt(be, &gp[pi], None).unwrap();
                c.switch_prompt(cpu, &cp[pi], None).unwrap();
            }
            let nf = g.next_block_frames();
            let n = cfg.in_channels * nf * 4 * 6;
            let x = g
                .next_block_with(
                    be,
                    &BlockInput {
                        prompt: &gp[pi],
                        negative: cfg_on.then_some(&gp[2]),
                        scene_cut: cut,
                    },
                )
                .unwrap();
            gl.extend(&be.download(x)[..n]);
            let x = c
                .next_block_with(
                    cpu,
                    &BlockInput {
                        prompt: &cp[pi],
                        negative: cfg_on.then_some(&cp[2]),
                        scene_cut: cut,
                    },
                )
                .unwrap();
            cl.extend(&cpu.download(x)[..n]);
        }
        p.record(name, gl, cl);
    }

    // Anchor memory (Agentic LongLive's prefill): shot 0 in three blocks,
    // then two cut shots, each after a reset cache refilled with the first
    // full block and a remembered one. Both backends get the CPU's memory
    // latents, so only the prefill path differs.
    let mut g = CausalRollout::new(be, &gd, v2.clone(), (4, 6), 7, 21).unwrap();
    let mut c = CausalRollout::new(cpu, &cd, v2.clone(), (4, 6), 7, 21).unwrap();
    let (mut gl, mut cl): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
    let mut kept: Vec<(Vec<f32>, usize)> = Vec::new();
    // (prompt, memory blocks as indices into `kept`, scene cut)
    let plan: Vec<(usize, Vec<usize>, bool)> = vec![
        (0, vec![], false),
        (0, vec![], false),
        (0, vec![], false),
        (1, vec![0, 1], true),
        (1, vec![], false),
        (2, vec![0, 2], true),
    ];
    for (pi, mem, cut) in plan {
        if !mem.is_empty() {
            let gm: Vec<_> = mem
                .iter()
                .map(|&i| (kept[i].0.as_slice(), &gp[kept[i].1]))
                .collect();
            let cm: Vec<_> = mem
                .iter()
                .map(|&i| (kept[i].0.as_slice(), &cp[kept[i].1]))
                .collect();
            g.prefill(be, &gm, None).unwrap();
            c.prefill(cpu, &cm, None).unwrap();
        }
        let nf = g.next_block_frames();
        let n = cfg.in_channels * nf * 4 * 6;
        let x = g
            .next_block_with(
                be,
                &BlockInput {
                    prompt: &gp[pi],
                    negative: None,
                    scene_cut: cut,
                },
            )
            .unwrap();
        gl.extend(&be.download(x)[..n]);
        let x = c
            .next_block_with(
                cpu,
                &BlockInput {
                    prompt: &cp[pi],
                    negative: None,
                    scene_cut: cut,
                },
            )
            .unwrap();
        let z = cpu.download(x)[..n].to_vec();
        cl.extend(&z);
        if nf == 2 {
            kept.push((z, pi));
        }
    }
    p.record(
        "tiny LongLive 2.0 rollout with anchor-memory prefills (latent)",
        gl,
        cl,
    );
    memory_chain(p, &gd, &cd, &gp, &cp, v2);
}

/// Agentic LongLive's memory chain (`memory_chain`): K/V blocks written
/// with `write_block`, read back out of the cache and loaded into it for
/// four shots (`[G, M0]`, `[G, M0, M1]`, a recall `[G, M0']`, a new place
/// `[G]`), two blocks each; GPU latents vs the CPU's.
fn memory_chain<B: Backend>(
    p: &mut Pair<'_, B>,
    gd: &WanDit<B>,
    cd: &WanDit<Cpu>,
    gp: &[crate::dit::Prompt<B>],
    cp: &[crate::dit::Prompt<Cpu>],
    v2: crate::causal::CausalConfig,
) {
    use crate::causal::{BlockInput, CausalConfig, CausalRollout};
    use crate::memory_chain::{MemoryChain, MemoryPicture, ROPE_FRAMES, ShotRoute};
    use std::sync::Arc;
    let (be, cpu) = (p.be, &Cpu);
    let cfg = &cd.cfg;
    let ccfg = CausalConfig {
        cap_frames: 8,
        independent_first_frame: false,
        ..v2
    };
    let mut rng = Rng::new(9);
    let latents: Vec<Arc<[f32]>> = (0..4)
        .map(|_| rng.normal(cfg.in_channels * 2 * 4 * 6).into())
        .collect();
    fn pictures<X: Backend>(
        latents: &[Arc<[f32]>],
        dit: &WanDit<X>,
        be: &X,
        texts: &[Vec<f32>],
    ) -> Vec<MemoryPicture<X>> {
        latents
            .iter()
            .enumerate()
            .map(|(i, l)| MemoryPicture {
                key: format!("pic{i}"),
                watermark: i as i64 - 1,
                latent: l.clone(),
                prompt: Arc::new(dit.prepare_prompt(be, &texts[i % texts.len()])),
            })
            .collect()
    }
    let mut trng = Rng::new(10);
    let texts: Vec<Vec<f32>> = (0..2)
        .map(|_| trng.normal(cfg.text_len * cfg.text_dim))
        .collect();
    let (gpics, cpics) = (
        pictures(&latents, gd, be, &texts),
        pictures(&latents, cd, cpu, &texts),
    );
    let mut g = CausalRollout::new(be, gd, ccfg.clone(), (4, 6), 7, 23).unwrap();
    let mut c = CausalRollout::new(cpu, cd, ccfg, (4, 6), 7, 23).unwrap();
    let (mut gch, mut cch) = (
        MemoryChain::<B>::new(2, ROPE_FRAMES),
        MemoryChain::<Cpu>::new(2, ROPE_FRAMES),
    );
    let (mut gl, mut cl) = (Vec::new(), Vec::new());
    // (route, Ms as picture indices; picture 0 is G)
    let plan = [
        (ShotRoute::Continue, vec![1]),
        (ShotRoute::Continue, vec![1, 2]),
        (ShotRoute::Recall(0), vec![2, 3]),
        (ShotRoute::NewPlace, vec![3]),
    ];
    for (shot, (route, ms)) in plan.into_iter().enumerate() {
        let gms: Vec<_> = ms.iter().map(|&i| gpics[i].clone()).collect();
        let cms: Vec<_> = ms.iter().map(|&i| cpics[i].clone()).collect();
        gch.start_shot(be, &mut g, route, Some(&gpics[0]), &gms, 6)
            .unwrap();
        cch.start_shot(cpu, &mut c, route, Some(&cpics[0]), &cms, 6)
            .unwrap();
        let n = cfg.in_channels * 2 * 4 * 6;
        for b in 0..2 {
            let pi = if b == 0 && shot > 0 { 1 } else { 0 };
            let x = g
                .next_block_with(
                    be,
                    &BlockInput {
                        prompt: &gp[pi],
                        negative: None,
                        scene_cut: false,
                    },
                )
                .unwrap();
            gl.extend(&be.download(x)[..n]);
            let x = c
                .next_block_with(
                    cpu,
                    &BlockInput {
                        prompt: &cp[pi],
                        negative: None,
                        scene_cut: false,
                    },
                )
                .unwrap();
            cl.extend(&cpu.download(x)[..n]);
        }
    }
    p.record(
        "tiny LongLive 2.0 rollout from a K/V memory chain (latent)",
        gl,
        cl,
    );
}

// ---------------------------------------------------------------- MXFP8 / NVFP4

/// The block-scaled linears against the CPU reference, which dequantizes the
/// weight and rounds the activations with the oracles (`Mxfp8::round_rows`,
/// `Nvfp4::round_rows`): MXFP8 W8A8, NVFP4 W4A16 in both nibble orders and
/// W4A4, odd M and row offsets, bias and tanh-GELU. A backend runs the
/// block-scaled tensor cores or emulates; both must match. Its own RNG, so
/// the cases above keep their inputs.
fn blockfp_linears<B: Backend>(p: &mut Pair<'_, B>) {
    use longlive_core::quant::{Mxfp8, Nvfp4};
    let (be, cpu) = (p.be, &Cpu);
    let mut rng = Rng::new(77);
    let case = |p: &mut Pair<'_, B>,
                name: String,
                x: &[f32],
                (x_row, m, n): (usize, usize, usize),
                gw: &B::Weight,
                cw: &<Cpu as Backend>::Weight,
                b: Option<&[f32]>,
                act: Act| {
        let gx = be.upload(x);
        let gb = b.map(|b| be.upload(b));
        let gy = be.alloc((m + 2) * n);
        be.linear(&gx, x_row, m, gw, gb.as_ref(), act, &gy, 2);
        let cx = cpu.upload(x);
        let cb = b.map(|b| cpu.upload(b));
        let cy = cpu.alloc((m + 2) * n);
        cpu.linear(&cx, x_row, m, cw, cb.as_ref(), act, &cy, 2);
        p.record(name, p.dl(gy), cpu.download(&cy));
    };
    for &(m, k, n, act) in &[
        (1, 32, 16, Act::None),
        (37, 96, 33, Act::GeluTanh),
        (130, 64, 200, Act::None),
        (300, 256, 96, Act::GeluTanh),
        (1100, 1536, 200, Act::None),
    ] {
        let x = rng.normal((m + 3) * k);
        let w = rng.uniform(n * k, 0.2);
        let b = rng.normal(n);
        let mx = Mxfp8::quantize(&w, n, k);
        case(
            p,
            format!("linear mxfp8 {m}x{k}x{n} {act:?}"),
            &x,
            (3, m, n),
            &be.weight_mxfp8(&mx),
            &cpu.weight_mxfp8(&mx),
            Some(&b),
            act,
        );
        case(
            p,
            format!("linear mxfp8 no-bias {m}x{k}x{n}"),
            &x,
            (0, m, n),
            &be.weight_mxfp8(&mx),
            &cpu.weight_mxfp8(&mx),
            None,
            Act::None,
        );
        let nv = Nvfp4::quantize(&w, n, k, false);
        case(
            p,
            format!("linear nvfp4 w4a16 {m}x{k}x{n} {act:?}"),
            &x,
            (3, m, n),
            &be.weight_nvfp4(&nv),
            &cpu.weight_nvfp4(&nv),
            Some(&b),
            act,
        );
        // The same matrix in ComfyUI's nibble order (first code high).
        let nvh = Nvfp4 {
            packed: nv.packed.iter().map(|b| b.rotate_left(4)).collect(),
            first_high: true,
            ..nv.clone()
        };
        case(
            p,
            format!("linear nvfp4 w4a16 first-high {m}x{k}x{n}"),
            &x,
            (3, m, n),
            &be.weight_nvfp4(&nvh),
            &cpu.weight_nvfp4(&nvh),
            None,
            Act::None,
        );
        // W4A4: the activations through NVFP4 too (FP4 tensor cores on
        // sm_100+, emulated elsewhere).
        let nva = Nvfp4 { act4: true, ..nv };
        case(
            p,
            format!("linear nvfp4 w4a4 {m}x{k}x{n} {act:?}"),
            &x,
            (3, m, n),
            &be.weight_nvfp4(&nva),
            &cpu.weight_nvfp4(&nva),
            Some(&b),
            act,
        );
        let nvha = Nvfp4 { act4: true, ..nvh };
        case(
            p,
            format!("linear nvfp4 w4a4 first-high no-bias {m}x{k}x{n}"),
            &x,
            (1, m, n),
            &be.weight_nvfp4(&nvha),
            &cpu.weight_nvfp4(&nvha),
            None,
            Act::None,
        );
    }
    // A shape the CUDA backend's per-shape split decision applies to (n ≥
    // 16384, n % 256 == 0, rows ≥ 1024): its first call times the whole and
    // split plans and must return the chosen plan's output, and a second
    // call must agree with it exactly (h3-rs once returned a timing run's y).
    {
        let (m, k, n) = (1024, 32, 16384);
        let x = rng.normal(m * k);
        let w = rng.uniform(n * k, 0.2);
        let b = rng.normal(n);
        let mx = Mxfp8::quantize(&w, n, k);
        let gw = be.weight_mxfp8(&mx);
        let (gx, gb) = (be.upload(&x), be.upload(&b));
        let run = || {
            let gy = be.alloc(m * n);
            be.linear(&gx, 0, m, &gw, Some(&gb), Act::None, &gy, 0);
            gy
        };
        let (first, second) = (run(), run());
        let cy = cpu.alloc(m * n);
        let (cx, cb) = (cpu.upload(&x), cpu.upload(&b));
        cpu.linear(
            &cx,
            0,
            m,
            &cpu.weight_mxfp8(&mx),
            Some(&cb),
            Act::None,
            &cy,
            0,
        );
        let want = cpu.download(&cy);
        if p.defer {
            p.record(
                format!("linear mxfp8 {m}x{k}x{n} first call (split-decided)"),
                p.dl(first),
                want,
            );
        } else {
            let (f, s) = (be.download(&first), be.download(&second));
            let same = f.iter().zip(&s).all(|(a, b)| a.to_bits() == b.to_bits());
            p.record_now(
                format!("linear mxfp8 {m}x{k}x{n} first call (split-decided)"),
                f,
                want,
            );
            p.out.push(CheckResult {
                name: format!("linear mxfp8 {m}x{k}x{n} second call == first"),
                rel_err: if same { 0.0 } else { f32::INFINITY },
                ok: same,
            });
        }
    }
}

/// The tiny DiT with every block linear in a block-scaled format (FFN 96 so
/// every linear tiles 32): three DMD steps against the CPU on the same
/// quantized weights.
fn blockfp_model<B: Backend>(p: &mut Pair<'_, B>, quant: WeightQuant) {
    let (be, cpu) = (p.be, &Cpu);
    let cfg = WanConfig {
        ffn_dim: 96,
        ..WanConfig::tiny_vsa()
    };
    let src = Synthetic { seed: 21 };
    let g = Geometry {
        width: 64,
        height: 32,
        frames: 9,
    };
    let embeds = Rng::new(22).normal(cfg.text_len * cfg.text_dim);
    let opt = Options {
        geometry: g,
        seed: 23,
        ffn_chunk: usize::MAX,
        tae_chunk: 2,
        attention: Some(crate::dit::Attention::Dense),
    };
    let gp = Pipeline {
        dit: WanDit::load_with(be, cfg.clone(), &src, quant).unwrap(),
        tae: Some(TaeHv::load(be, TaeConfig::tiny(), &src).unwrap()),
        schedule: DmdSchedule::fastwan_1_3b(),
    };
    let cp = Pipeline {
        dit: WanDit::load_with(cpu, cfg.clone(), &src, quant).unwrap(),
        tae: Some(TaeHv::load(cpu, TaeConfig::tiny(), &src).unwrap()),
        schedule: DmdSchedule::fastwan_1_3b(),
    };
    let (mut t1, mut t2) = (Timings::default(), Timings::default());
    let gl = gp.denoise(be, &embeds, &opt, &mut t1).unwrap();
    let cl = cp.denoise(cpu, &embeds, &opt, &mut t2).unwrap();
    // The linears above match the CPU bit for bit on equal inputs; here the
    // activations reach each call with the backend's own rounding, and a
    // value that lands on the other side of an E4M3 / E2M1 boundary moves by
    // a whole code (E2M1 steps are up to a third of the value) and compounds
    // over three steps: lavapipe sits at 1.2e-3 (MXFP8) and 1.1e-2 (W4A4).
    // The tolerance allows those flips, not a wrong kernel.
    let flips = match quant {
        WeightQuant::Mxfp8 => 5e-3,
        WeightQuant::Nvfp4 { act4: true, .. } => 3e-2,
        _ => 0.0,
    };
    p.out.push(result(
        format!("tiny DiT, 3 DMD steps, {quant} (latent)"),
        &gl,
        &cl,
        p.tol.max(flips),
    ));
}
// ---------------------------------------------------------------- end MXFP8 / NVFP4

// ---------------------------------------------------------------- LongLive 2.0 NVFP4 release

/// The LongLive 2.0 NVFP4 release against the CPU: its two rounding recipes
/// (TransformerEngine, FourOverSix) as W4A4 / W4A16 linears whose fused
/// parts keep their own tensor scales (parts on 128-row boundaries take
/// cuBLASLt's per-part FP4 GEMMs on sm_100+, the others the expansion), the
/// tiny DiT under each, the 4-bit K/V cache ops, and a tiny LongLive 2.0
/// rollout on the 4-bit cache. Its own RNG.
fn nvfp4_release<B: Backend>(p: &mut Pair<'_, B>) {
    use longlive_core::quant::{Nvfp4, kv4_words};
    let (be, cpu) = (p.be, &Cpu);
    let mut rng = Rng::new(91);
    for recipe in [Fp4Recipe::Te, Fp4Recipe::FourOverSix] {
        for (m, k, parts, act) in [
            (37usize, 96usize, vec![16usize, 48, 32], Act::None),
            (130, 64, vec![128, 128, 128], Act::None),
            (300, 256, vec![128, 256], Act::GeluTanh),
        ] {
            let n: usize = parts.iter().sum();
            let x = rng.normal((m + 1) * k);
            let b = rng.normal(n);
            // Parts at different magnitudes: distinct tensor scales.
            let q = |act4: bool, rng: &mut Rng| {
                Nvfp4::concat(
                    parts
                        .iter()
                        .enumerate()
                        .map(|(j, &o)| {
                            let w: Vec<f32> = rng
                                .uniform(o * k, 0.2)
                                .into_iter()
                                .map(|v| v * (1.0 + j as f32))
                                .collect();
                            Nvfp4::quantize_with(&w, o, k, act4, recipe)
                        })
                        .collect(),
                )
                .unwrap()
            };
            for act4 in [true, false] {
                let w = q(act4, &mut rng);
                assert_eq!(w.alpha_parts().len(), parts.len());
                let gx = be.upload(&x);
                let gb = be.upload(&b);
                let gy = be.alloc((m + 1) * n);
                be.linear(&gx, 1, m, &be.weight_nvfp4(&w), Some(&gb), act, &gy, 1);
                let cy = cpu.alloc((m + 1) * n);
                cpu.linear(
                    &cpu.upload(&x),
                    1,
                    m,
                    &cpu.weight_nvfp4(&w),
                    Some(&cpu.upload(&b)),
                    act,
                    &cy,
                    1,
                );
                p.record(
                    format!(
                        "linear nvfp4 {} {recipe:?} {m}x{k}x{parts:?} {act:?}",
                        if act4 { "w4a4" } else { "w4a16" }
                    ),
                    p.dl(gy),
                    cpu.download(&cy),
                );
            }
        }
    }
    blockfp_model(p, WeightQuant::nvfp4(true, Fp4Recipe::Te));
    blockfp_model(p, WeightQuant::nvfp4(true, Fp4Recipe::FourOverSix));

    // The 4-bit K/V cache: two blocks stored into a 3-head cache (one with
    // a tiny-valued group whose scale rounds to zero, one split across two
    // runs that share its maximum), then decoded, in place and packed.
    for d in [64usize, 128] {
        let (heads, n, stride) = (3, 10, 14);
        let mut a = rng.normal(heads * n * d);
        a[5] *= 30.0;
        for v in &mut a[d..d + 16] {
            *v *= 1e-6;
        }
        let bb: Vec<f32> = rng.normal(heads * n * d).iter().map(|v| v * 0.1).collect();
        let words = kv4_words(heads, stride, d);
        let (gq, cq) = (be.alloc_words(words), cpu.alloc_words(words));
        let (ga, gbb) = (be.upload(&a), be.upload(&bb));
        let (ca, cbb) = (cpu.upload(&a), cpu.upload(&bb));
        be.kv4_store(&ga, n, (0, n), 0, n, heads, d, &gq, 0, stride);
        cpu.kv4_store(&ca, n, (0, n), 0, n, heads, d, &cq, 0, stride);
        // Rows 2..9 of b as one block written at rows 10..13 and 0..3.
        for (from, len, row) in [(2usize, 4usize, 10usize), (6, 3, 0)] {
            be.kv4_store(&gbb, n, (2, 7), from, len, heads, d, &gq, row, stride);
            cpu.kv4_store(&cbb, n, (2, 7), from, len, heads, d, &cq, row, stride);
        }
        for (row, len, dst_row, ds) in [(0usize, 14usize, 0usize, 14usize), (3, 9, 1, 11)] {
            let gy = be.alloc(heads * ds * d);
            let cy = cpu.alloc(heads * ds * d);
            be.kv4_load(&gq, heads, d, stride, row, len, &gy, dst_row, ds);
            cpu.kv4_load(&cq, heads, d, stride, row, len, &cy, dst_row, ds);
            p.record(
                format!(
                    "kv4 store / load d={d} rows {row}..{} into stride {ds}",
                    row + len
                ),
                p.dl(gy),
                cpu.download(&cy),
            );
        }
    }
    if !p.defer {
        causal_kv4(p);
    }
}

/// A tiny LongLive 2.0 rollout (head_dim 64) on the 4-bit K/V cache, with a
/// scene cut and a pinned shot sink, against the CPU.
fn causal_kv4<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::causal::{BlockInput, CausalConfig, CausalRollout, Sampler};
    let (be, cpu) = (p.be, &Cpu);
    let cfg = WanConfig {
        head_dim: 64,
        ..WanConfig::tiny()
    };
    let src = Synthetic { seed: 31 };
    let mut rng = Rng::new(32);
    let texts: Vec<Vec<f32>> = (0..2)
        .map(|_| rng.normal(cfg.text_len * cfg.text_dim))
        .collect();
    let gd = WanDit::load(be, cfg.clone(), &src).unwrap();
    let cd = WanDit::load(cpu, cfg.clone(), &src).unwrap();
    let gp: Vec<_> = texts.iter().map(|e| gd.prepare_prompt(be, e)).collect();
    let cp: Vec<_> = texts.iter().map(|e| cd.prepare_prompt(cpu, e)).collect();
    let ccfg = CausalConfig {
        block_frames: 2,
        cap_frames: 6,
        sink_frames: 2,
        sampler: Sampler::UniPc {
            steps: 2,
            shift: 5.0,
        },
        shot_rope_offset: 1.5,
        kv_quant: true,
        ..CausalConfig::longlive2()
    };
    let mut g = CausalRollout::new(be, &gd, ccfg.clone(), (4, 6), 7, 21).unwrap();
    let mut c = CausalRollout::new(cpu, &cd, ccfg, (4, 6), 7, 21).unwrap();
    let (mut gl, mut cl) = (Vec::new(), Vec::new());
    for (pi, cut) in [(0, false), (0, false), (0, false), (1, true), (1, false)] {
        let nf = g.next_block_frames();
        let n = cfg.in_channels * nf * 4 * 6;
        let x = g
            .next_block_with(
                be,
                &BlockInput {
                    prompt: &gp[pi],
                    negative: None,
                    scene_cut: cut,
                },
            )
            .unwrap();
        gl.extend(&be.download(x)[..n]);
        let x = c
            .next_block_with(
                cpu,
                &BlockInput {
                    prompt: &cp[pi],
                    negative: None,
                    scene_cut: cut,
                },
            )
            .unwrap();
        cl.extend(&cpu.download(x)[..n]);
    }
    // A decoded value that rounds to the other side of an E2M1 / E4M3
    // boundary on the backend's activations moves by a code; allow those.
    let tol = p.tol.max(2e-2);
    p.out.push(result(
        "tiny LongLive 2.0 rollout, 4-bit K/V cache, cut + shot sink (latent)".into(),
        &gl,
        &cl,
        tol,
    ));
}
// ---------------------------------------------------------------- end LongLive 2.0 NVFP4 release

/// The tiny ×2 upscaler on two noise frames (raw network output, before the
/// host-side shuffle), both backends.
fn upscaler<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::upscale::{UpConfig, Upscaler};
    let (be, cpu) = (p.be, &Cpu);
    let cfg = UpConfig::tiny();
    let src = Synthetic { seed: 11 };
    let (frames, h, w) = (2, 9, 13);
    let mut rng = Rng::new(4);
    let rgb: Vec<u8> = rng
        .uniform(frames * h * w * 3, 1.0)
        .into_iter()
        .map(|v| ((v + 1.0) * 127.5) as u8)
        .collect();
    let g = Upscaler::load(be, cfg, &src).expect("synthetic upscaler");
    let c = Upscaler::load(cpu, cfg, &src).expect("synthetic upscaler");
    let gc = g.launch(be, &rgb, frames, h, w);
    let cc = c.launch(cpu, &rgb, frames, h, w);
    // `out` is packed RGBA: within one 8-bit level (the convs alone are the
    // `conv2d … ep=3` case at f32 precision).
    p.record_rgba8(
        "tiny upscaler, packed RGBA (≤1 level)",
        be.download(&gc.out),
        cpu.download(&cc.out),
    );
    // Output scale below the network's: the box filter in pack_rgba8.
    let (mut g, mut c) = (g, c);
    g.set_output_scale(1).expect("÷2");
    c.set_output_scale(1).expect("÷2");
    let gc = g.launch(be, &rgb, frames, h, w);
    let cc = c.launch(cpu, &rgb, frames, h, w);
    p.record_rgba8(
        "tiny upscaler box-filtered to ×1, packed RGBA (≤1 level)",
        be.download(&gc.out),
        cpu.download(&cc.out),
    );
}

/// The VSA path end to end: a tiny head_dim-32 DiT, 3 DMD steps, 4 tiles at
/// sparsity 0.5, on both backends.
fn model_vsa<B: Backend>(p: &mut Pair<'_, B>, quant: WeightQuant) {
    let (be, cpu) = (p.be, &Cpu);
    let cfg = WanConfig::tiny_vsa();
    let src = Synthetic { seed: 6 };
    let g = Geometry {
        width: 128,
        height: 64,
        frames: 17,
    };
    let embeds = Rng::new(8).normal(cfg.text_len * cfg.text_dim);
    let opt = Options {
        geometry: g,
        seed: 12,
        ffn_chunk: usize::MAX,
        tae_chunk: 2,
        attention: Some(crate::dit::Attention::Vsa { sparsity: 0.5 }),
    };
    let mk = |_: &WanConfig| DmdSchedule::fastwan_1_3b();
    let gp = Pipeline {
        dit: WanDit::load_with(be, cfg.clone(), &src, quant).unwrap(),
        tae: Some(TaeHv::load(be, TaeConfig::tiny(), &src).unwrap()),
        schedule: mk(&cfg),
    };
    let cp = Pipeline {
        dit: WanDit::load_with(cpu, cfg.clone(), &src, quant).unwrap(),
        tae: Some(TaeHv::load(cpu, TaeConfig::tiny(), &src).unwrap()),
        schedule: mk(&cfg),
    };
    let (mut t1, mut t2) = (Timings::default(), Timings::default());
    let gl = gp.denoise(be, &embeds, &opt, &mut t1).unwrap();
    let cl = cp.denoise(cpu, &embeds, &opt, &mut t2).unwrap();
    let tag = match quant {
        WeightQuant::Native => String::new(),
        q => format!(", {q}"),
    };
    p.record(
        format!("tiny DiT, VSA 4 tiles, 3 DMD steps{tag} (latent)"),
        gl,
        cl,
    );
}

// ---------------------------------------------------------------- 8-bit attention

/// [`rel`] with a per-element allowance taken off each difference first: the
/// FP8 P·V cases pass the oracle's rounding-boundary slack.
fn rel_slack(a: &[f32], b: &[f32], slack: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "output lengths differ");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    let worst = a.iter().zip(b).zip(slack).fold(0f32, |m, ((x, y), s)| {
        let d = (x - y).abs() - s;
        if d.is_nan() { f32::INFINITY } else { m.max(d) }
    });
    worst / scale
}

/// `x` with `off` added on channel `c` of every row (rows of `d`): a channel
/// offset the 8-bit recipes' means must take out.
fn shift_channel(x: Vec<f32>, d: usize, c: usize, off: f32) -> Vec<f32> {
    x.into_iter()
        .enumerate()
        .map(|(i, v)| if i % d == c { v + off } else { v })
        .collect()
}

/// The 8-bit attention ops ([`longlive_core::attn8`]): INT8 Q·Kᵀ and FP8
/// P·V, dense and over a K/V cache (strided and 16-bit where the backend
/// reads one in place), against the CPU oracle. K and V carry a channel
/// offset so the means matter. The inputs are bf16-representable (CUDA
/// rounds uploads to bf16, and an E4M3 / INT8 code taken from an f32 value
/// and from its bf16 rounding differ now and then), and the FP8 cases take
/// the oracle's slack for P roundings within a few f32 ulps of an E4M3
/// boundary, so a kernel's own `exp2` is not charged for a flip (h3-rs's
/// checker). Where FP8 P·V does not run natively (CUDA before sm_89) the pv8
/// call is held to the INT8-only oracle.
fn attn8_ops<B: Backend>(p: &mut Pair<'_, B>) {
    use longlive_core::attn8::{attention_pv8_reference_slack, pack_rows};
    let (be, cpu) = (p.be, &Cpu);
    let mut rng = Rng::new(88);
    let slack_case = |p: &mut Pair<'_, B>,
                      name: String,
                      got: Vec<f32>,
                      want: Vec<f32>,
                      slack: Option<Vec<f32>>| {
        let e = match &slack {
            Some(s) => rel_slack(&got, &want, s),
            None => rel(&got, &want),
        };
        p.out.push(CheckResult {
            name,
            rel_err: e,
            ok: e <= p.tol,
        });
    };
    // Dense: odd lengths, one query tile and several, d 16 / 64 / 128.
    for &(heads, sq, sk, d) in &[
        (2, 5, 5, 16),
        (3, 70, 130, 64),
        (2, 100, 13, 128),
        (1, 33, 129, 128),
        (2, 200, 200, 128),
    ] {
        let q = bf(rng.normal(heads * sq * d));
        let k = bf(shift_channel(rng.normal(heads * sk * d), d, 1, 3.0));
        let v = bf(shift_channel(rng.normal(heads * sk * d), d, 2, 2.0));
        for pv8 in [false, true] {
            let (gq, gk, gv, go) = (
                be.upload(&q),
                be.upload(&k),
                be.upload(&v),
                be.alloc(sq * heads * d),
            );
            be.attention_qk8(&gq, &gk, &gv, heads, sq, sk, d, pv8, &go);
            let native = !pv8 || be.pv8_native(d);
            let (want, slack) = if pv8 && native {
                let (w, s) = attention_pv8_reference_slack(&q, &k, &v, heads, sq, sk, d);
                (w, Some(s))
            } else {
                let (cq, ck, cv, co) = (
                    cpu.upload(&q),
                    cpu.upload(&k),
                    cpu.upload(&v),
                    cpu.alloc(sq * heads * d),
                );
                cpu.attention_qk8(&cq, &ck, &cv, heads, sq, sk, d, false, &co);
                (cpu.download(&co), None)
            };
            let name = format!(
                "attention {} h{heads} {sq}x{sk} d{d}{}",
                if pv8 { "qk8+pv8" } else { "qk8" },
                if native { "" } else { " (bf16 P·V here)" }
            );
            slack_case(p, name, be.download(&go), want, slack);
        }
    }
    // K/V cache: two store runs, the valid prefix of a larger cache read in
    // place where the backend can, f32 and 16-bit.
    for &(heads, sq, valid, cap, d, half) in &[
        (3, 70, 130, 200, 128, false),
        (3, 70, 130, 200, 128, true),
        (2, 33, 64, 96, 64, true),
        (2, 40, 190, 190, 64, false),
    ] {
        let (strided, can_half) = be.kv_caps(d);
        let half = half && can_half;
        let cap = if strided { cap } else { valid };
        let n = valid + 7;
        let q = bf(rng.normal(heads * sq * d));
        let k = bf(shift_channel(rng.normal(heads * n * d), d, 1, 3.0));
        let v = bf(shift_channel(rng.normal(heads * n * d), d, 2, 2.0));
        let a = valid / 3;
        for pv8 in [false, true] {
            let (gq, gk, gv, gkc, gvc, go) = (
                be.upload(&q),
                be.upload(&k),
                be.upload(&v),
                be.alloc_kv(heads * cap * d, half),
                be.alloc_kv(heads * cap * d, half),
                be.alloc(sq * heads * d),
            );
            for (src, dst) in [(&gk, &gkc), (&gv, &gvc)] {
                be.kv_store(src, n, 3, a, heads, d, dst, 0, cap, half);
                be.kv_store(src, n, 3 + a, valid - a, heads, d, dst, a, cap, half);
            }
            be.attention_kv_qk8(&gq, &gkc, &gvc, heads, sq, valid, cap, d, half, pv8, &go);
            let (cq, ck, cv, ckc, cvc, co) = (
                cpu.upload(&q),
                cpu.upload(&k),
                cpu.upload(&v),
                cpu.alloc_kv(heads * cap * d, half),
                cpu.alloc_kv(heads * cap * d, half),
                cpu.alloc(sq * heads * d),
            );
            for (src, dst) in [(&ck, &ckc), (&cv, &cvc)] {
                cpu.kv_store(src, n, 3, a, heads, d, dst, 0, cap, half);
                cpu.kv_store(src, n, 3 + a, valid - a, heads, d, dst, a, cap, half);
            }
            let native = !pv8 || be.pv8_native(d);
            let (want, slack) = if pv8 && native {
                // The oracle over the cache's valid rows as the CPU holds them.
                let pk = pack_rows(&cpu.download(&ckc), heads, valid, cap, d);
                let pv = pack_rows(&cpu.download(&cvc), heads, valid, cap, d);
                let (w, s) = attention_pv8_reference_slack(&q, &pk, &pv, heads, sq, valid, d);
                (w, Some(s))
            } else {
                cpu.attention_kv_qk8(&cq, &ckc, &cvc, heads, sq, valid, cap, d, half, false, &co);
                (cpu.download(&co), None)
            };
            let name = format!(
                "kv cache {} h{heads} {sq}x{valid}/{cap} d{d}{}{}",
                if pv8 { "qk8+pv8" } else { "qk8" },
                if half { " f16" } else { "" },
                if native { "" } else { " (bf16 P·V here)" }
            );
            slack_case(p, name, be.download(&go), want, slack);
        }
    }
}

/// The tiny graph at head_dim 64: the 8-bit tensor-core kernels' smallest
/// head size, so the model-level cases below run them on CUDA.
fn tiny_d64() -> WanConfig {
    WanConfig {
        head_dim: 64,
        ..WanConfig::tiny()
    }
}

/// The 8-bit recipes through the model: a dense tiny DiT (3 DMD steps), a
/// rolling-cache rollout (four 2-frame blocks through a 5-frame cache, the
/// cache 16-bit where the backend stores one) and a MemRoPE rollout (keys
/// rotated into the scratch every forward), each with `qk8` and with `pv8`,
/// GPU latents vs the CPU's. The roundings follow the cache as it fills and
/// rolls (means and scales over the keys attended).
fn attn8_models<B: Backend>(p: &mut Pair<'_, B>) {
    use crate::causal::{CausalConfig, CausalRollout, Memory};
    use longlive_core::attn8::Attn8;
    let (be, cpu) = (p.be, &Cpu);
    let cfg = tiny_d64();
    let src = Synthetic { seed: 3 };
    let embeds = Rng::new(5).normal(cfg.text_len * cfg.text_dim);
    for a8 in [Attn8::Qk8, Attn8::Pv8] {
        let tag = match a8 {
            Attn8::Pv8 if !be.pv8_native(cfg.head_dim) => "qk8+pv8 (bf16 P·V here)",
            Attn8::Pv8 => "qk8+pv8",
            _ => "qk8",
        };
        let mut gd = WanDit::load(be, cfg.clone(), &src).unwrap();
        let mut cd = WanDit::load(cpu, cfg.clone(), &src).unwrap();
        gd.set_attn8(a8);
        // The CPU runs the recipe the device runs.
        cd.set_attn8(if be.pv8_native(cfg.head_dim) {
            a8
        } else {
            Attn8::Qk8
        });
        // Dense DiT.
        let opt = Options {
            geometry: Geometry {
                width: 64,
                height: 32,
                frames: 9,
            },
            seed: 11,
            ffn_chunk: 7,
            tae_chunk: 2,
            attention: Some(crate::dit::Attention::Dense),
        };
        let (gp, cp) = (
            Pipeline {
                dit: gd,
                tae: None,
                schedule: DmdSchedule::fastwan_1_3b(),
            },
            Pipeline {
                dit: cd,
                tae: None,
                schedule: DmdSchedule::fastwan_1_3b(),
            },
        );
        let (mut t1, mut t2) = (Timings::default(), Timings::default());
        let gl = gp.denoise(be, &embeds, &opt, &mut t1).unwrap();
        let cl = cp.denoise(cpu, &embeds, &opt, &mut t2).unwrap();
        p.record(format!("tiny DiT d64 {tag}, 3 DMD steps (latent)"), gl, cl);
        let (gpr, cpr) = (
            gp.dit.prepare_prompt(be, &embeds),
            cp.dit.prepare_prompt(cpu, &embeds),
        );
        let base = CausalConfig {
            block_frames: 2,
            cap_frames: 5,
            sink_frames: 1,
            timesteps: CausalConfig::self_forcing().timesteps,
            ..CausalConfig::self_forcing()
        };
        let rolling = CausalConfig {
            half_kv: true,
            memory: Memory::Window,
            ..base.clone()
        };
        let memrope = CausalConfig {
            cap_frames: 7,
            memory: Memory::MemRope {
                alpha_long: 0.01,
                alpha_short: 0.1,
            },
            ..base
        };
        for (ccfg, blocks, what) in [(rolling, 4, "rolling cache"), (memrope, 6, "MemRoPE")] {
            let mut g = CausalRollout::new(be, &gp.dit, ccfg.clone(), (4, 6), 7, 21).unwrap();
            let mut c = CausalRollout::new(cpu, &cp.dit, ccfg, (4, 6), 7, 21).unwrap();
            let (mut gl, mut cl) = (Vec::new(), Vec::new());
            for _ in 0..blocks {
                let x = g.next_block(be, &gpr).unwrap();
                gl.extend(be.download(x));
                let x = c.next_block(cpu, &cpr).unwrap();
                cl.extend(cpu.download(x));
            }
            p.record(
                format!("tiny causal rollout d64 {tag}, {blocks} blocks, {what} (latent)"),
                gl,
                cl,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_matches_itself() {
        for r in run_all(&Cpu, 0.0) {
            assert!(r.ok, "{r:?}");
        }
    }

    /// The pipelined decode (`launch_chunk` → `rgb8`) gives exactly the
    /// bytes of the chunk-by-chunk f32 path, trimming and chunking included.
    #[test]
    fn pipelined_rgb8_decode_equals_f32_path() {
        let cpu = Cpu;
        let src = Synthetic { seed: 9 };
        let cfg = WanConfig::tiny();
        let pipe = Pipeline {
            dit: WanDit::load(&cpu, cfg.clone(), &src).unwrap(),
            tae: Some(TaeHv::load(&cpu, TaeConfig::tiny(), &src).unwrap()),
            schedule: DmdSchedule::fastwan_1_3b(),
        };
        let g = Geometry {
            width: 64,
            height: 32,
            frames: 17,
        };
        let (lt, lh, lw) = g.latent_for(&cfg);
        let tae = pipe.tae.as_ref().unwrap();
        let c = tae.cfg.latent_channels;
        let latent = Rng::new(4).normal(c * lt * lh * lw);
        let mut t = Timings::default();
        let video = pipe.decode(&cpu, &latent, &g, 2, &mut t);
        // Reference: decode_chunk per chunk, then the old f32 → u8 loop.
        let mut st = tae.state();
        let mut want = Vec::new();
        let plane = lh * lw;
        for f0 in (0..lt).step_by(2) {
            let nfr = 2.min(lt - f0);
            let mut z = Vec::new();
            for f in f0..f0 + nfr {
                for ch in 0..c {
                    z.extend_from_slice(&latent[(ch * lt + f) * plane..][..plane]);
                }
            }
            let fr = tae.decode_chunk(&cpu, &mut st, &z, nfr, lh, lw);
            let px = fr.width * fr.height;
            for f in 0..fr.frames {
                for i in 0..px {
                    for ch in 0..3 {
                        let v = fr.data[(f * 3 + ch) * px + i];
                        want.push((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                    }
                }
            }
        }
        assert_eq!(video.frames, g.frames);
        assert_eq!(video.rgb, want);
    }

    #[test]
    fn chunked_decode_equals_one_shot() {
        let tae = TaeConfig::tiny();
        let src = Synthetic { seed: 9 };
        let cpu = Cpu;
        let t = TaeHv::load(&cpu, tae.clone(), &src).unwrap();
        let (lt, h, w) = (5, 3, 4);
        let z = Rng::new(1).normal(lt * tae.latent_channels * h * w);
        let mut s1 = t.state();
        let whole = t.decode_chunk(&cpu, &mut s1, &z, lt, h, w);
        let mut s2 = t.state();
        let per = tae.latent_channels * h * w;
        let mut parts = Vec::new();
        for (f0, n) in [(0, 2), (2, 1), (3, 2)] {
            parts.extend(
                t.decode_chunk(&cpu, &mut s2, &z[f0 * per..(f0 + n) * per], n, h, w)
                    .data,
            );
        }
        assert_eq!(whole.frames, 4 * lt - 3);
        assert!(rel(&parts, &whole.data) < 1e-6);
    }

    /// A quantized checkpoint written by `longlive quantize` loads to the same
    /// model as `--weights` on the original (up to the f16 storage of the
    /// unquantized tensors).
    #[test]
    fn stored_quantized_checkpoint_matches_load_time_quantization() {
        use longlive_core::{
            export,
            quant::WeightQuant,
            weights::{SafetensorsDir, WeightSource, wan_manifest},
        };
        let cfg = WanConfig::tiny_vsa();
        let syn = Synthetic { seed: 4 };
        let mut names = wan_manifest(&cfg);
        for l in 0..cfg.layers {
            let k = format!("blocks.{l}.to_gate_compress");
            names.push((format!("{k}.weight"), vec![cfg.dim(), cfg.dim()]));
            names.push((format!("{k}.bias"), vec![cfg.dim()]));
        }
        let t: Vec<export::Tensor> = names
            .iter()
            .map(|(n, s)| {
                let v = syn.get(n, s).unwrap();
                (
                    n.clone(),
                    safetensors::Dtype::F32,
                    s.clone(),
                    export::f32_bytes(&v),
                )
            })
            .collect();
        let dir = std::env::temp_dir().join(format!("longlive-qload-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (fsrc, fq) = (dir.join("src.safetensors"), dir.join("q.safetensors"));
        export::write(&fsrc, &t, Default::default()).unwrap();
        let src = SafetensorsDir::open(&fsrc).unwrap();
        let quant: WeightQuant = "int4-hqq-g16-ffn".parse().unwrap();
        export::write(
            &fq,
            &export::quantize_dit(&src, &cfg, quant).unwrap(),
            export::metadata(quant),
        )
        .unwrap();
        let stored = SafetensorsDir::open(&fq).unwrap();
        let cpu = Cpu;
        let run = |dit: &WanDit<Cpu>| {
            let prompt = dit.prepare_prompt(&cpu, &Rng::new(2).normal(cfg.text_len * cfg.text_dim));
            let mods = dit.step_mods(&cpu, 757.0);
            let lat = (2, 4, 6);
            let x = cpu.upload(&Rng::new(3).normal(cfg.in_channels * 2 * 4 * 6));
            let ws = dit.workspace(&cpu, lat, usize::MAX, None);
            let out = cpu.alloc(cfg.in_channels * 2 * 4 * 6);
            dit.forward(&cpu, &ws, &x, &mods, &prompt, &out);
            cpu.download(&out)
        };
        let a = run(&WanDit::load_with(&cpu, cfg.clone(), &src, quant).unwrap());
        // The stored file decides its own format: `Native` here is ignored
        // for the block linears.
        let b = run(&WanDit::load_with(&cpu, cfg.clone(), &stored, WeightQuant::Native).unwrap());
        let native = run(&WanDit::load(&cpu, cfg.clone(), &src).unwrap());
        std::fs::remove_dir_all(&dir).ok();
        let e = rel(&b, &a);
        assert!(e < 1e-3, "stored vs load-time: {e}");
        assert!(
            rel(&a, &native) > 10.0 * e,
            "quantization should dominate f16 storage"
        );
    }

    #[test]
    fn ffn_chunking_does_not_change_the_output() {
        let cfg = WanConfig::tiny();
        let src = Synthetic { seed: 4 };
        let cpu = Cpu;
        let dit = WanDit::load(&cpu, cfg.clone(), &src).unwrap();
        let prompt = dit.prepare_prompt(&cpu, &Rng::new(2).normal(cfg.text_len * cfg.text_dim));
        let mods = dit.step_mods(&cpu, 757.0);
        let lat = (2, 4, 6);
        let x = cpu.upload(&Rng::new(3).normal(cfg.in_channels * 2 * 4 * 6));
        let run = |chunk| {
            let ws = dit.workspace(&cpu, lat, chunk, None);
            let out = cpu.alloc(cfg.in_channels * 2 * 4 * 6);
            dit.forward(&cpu, &ws, &x, &mods, &prompt, &out);
            cpu.download(&out)
        };
        assert!(rel(&run(5), &run(usize::MAX)) < 1e-6);
    }
}
