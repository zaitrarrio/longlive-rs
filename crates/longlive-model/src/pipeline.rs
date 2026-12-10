//! Prompt embeddings → DMD or UniPC denoise → TAEHV decode → RGB frames.

use crate::{clock::StepClock, dit::WanDit, taehv::TaeHv};
use longlive_core::{
    Result, backend::Backend, geometry::Geometry, rng::Rng, schedule::DmdSchedule,
};
use std::time::Instant;

pub struct Pipeline<B: Backend> {
    pub dit: WanDit<B>,
    /// The decoder of [`Pipeline::decode`]; `None` when the caller decodes
    /// the latent itself (`longlive plug --decoder vae`).
    pub tae: Option<TaeHv<B>>,
    pub schedule: DmdSchedule,
}

#[derive(Debug, Clone)]
pub struct Options {
    pub geometry: Geometry,
    pub seed: u64,
    /// Tokens per FFN chunk (from `longlive_core::plan`); `usize::MAX` = all.
    pub ffn_chunk: usize,
    /// Latent frames per TAEHV chunk.
    pub tae_chunk: usize,
    /// `None`: VSA on a VSA checkpoint, dense otherwise.
    pub attention: Option<crate::dit::Attention>,
}

#[derive(Debug, Clone, Default)]
pub struct Timings {
    pub prompt_s: f64,
    pub steps_s: Vec<f64>,
    pub decode_s: f64,
}

impl Timings {
    pub fn denoise_s(&self) -> f64 {
        self.steps_s.iter().sum()
    }
}

/// Progress of a generation, in order: `Prepared`, one `Step` per DMD step,
/// then `Frames` once per decoded chunk (8-bit RGB, `count` frames starting
/// at frame `first`).
pub enum Event<'a> {
    Prepared {
        secs: f64,
    },
    Step {
        index: usize,
        total: usize,
        secs: f64,
    },
    Frames {
        first: usize,
        count: usize,
        width: usize,
        height: usize,
        rgb: &'a [u8],
    },
}

/// `frames × height × width × RGB`, 8-bit.
pub struct Video {
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl<B: Backend> Pipeline<B> {
    /// Denoised latent `[C, T, H, W]` on the host.
    pub fn denoise(
        &self,
        be: &B,
        embeds: &[f32],
        opt: &Options,
        t: &mut Timings,
    ) -> Result<Vec<f32>> {
        self.denoise_with(be, embeds, opt, t, &mut |_| {})
    }

    pub fn denoise_with(
        &self,
        be: &B,
        embeds: &[f32],
        opt: &Options,
        t: &mut Timings,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Result<Vec<f32>> {
        let cfg = &self.dit.cfg;
        opt.geometry.validate(cfg)?;
        let n = opt.geometry.latent_len(cfg);
        let mut rng = Rng::new(opt.seed);

        let t0 = Instant::now();
        let prompt = self.dit.prepare_prompt(be, embeds);
        let mods: Vec<_> = self
            .schedule
            .timesteps
            .iter()
            .map(|&ts| self.dit.step_mods(be, ts as f32))
            .collect();
        let ws = self.dit.workspace(
            be,
            opt.geometry.latent_for(&self.dit.cfg),
            opt.ffn_chunk,
            opt.attention,
        );
        be.sync();
        t.prompt_s = t0.elapsed().as_secs_f64();
        on(Event::Prepared { secs: t.prompt_s });

        let x = be.upload(&rng.normal(n));
        let v = be.alloc(n);
        let noise = be.alloc(n);
        // No sync per step (`clock::StepClock`).
        let mut clock = StepClock::start(be);
        let mut report = |done: Vec<(usize, f64)>, t: &mut Timings| {
            for (index, secs) in done {
                t.steps_s.push(secs);
                on(Event::Step {
                    index,
                    total: mods.len(),
                    secs,
                });
            }
        };
        for (i, m) in mods.iter().enumerate() {
            self.dit.forward(be, &ws, &x, m, &prompt, &v);
            let (st, next) = self.schedule.coeffs(i);
            if next.is_some() {
                be.write(&noise, &rng.normal(n));
            }
            be.dmd_step(&x, &v, next.map(|_| &noise), st, next.unwrap_or(0.0), n);
            report(clock.step(be), t);
        }
        report(clock.finish(), t);
        Ok(be.download(&x))
    }

    /// The full-sequence UniPC denoise of LongLive-Plug's `inference.py`:
    /// `steps` sigmas shifted by `shift` (FlowUniPCMultistepScheduler, order
    /// 2, bh2), CFG `u + s(c − u)` against `negative` when `guidance ≠ 1`
    /// (the released recipe merges the CFG LoRA instead and runs at 1).
    /// [`Pipeline::schedule`] (DMD) is not used.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_unipc(
        &self,
        be: &B,
        embeds: &[f32],
        negative: Option<&[f32]>,
        steps: usize,
        shift: f64,
        guidance: f32,
        opt: &Options,
        t: &mut Timings,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Result<Vec<f32>> {
        opt.geometry.validate(&self.dit.cfg)?;
        let noise = Rng::new(opt.seed).normal(opt.geometry.latent_len(&self.dit.cfg));
        self.denoise_unipc_from(
            be, noise, embeds, negative, steps, shift, guidance, opt, t, on,
        )
    }

    /// [`Self::denoise_unipc`] from a given starting noise `[C, F, h, w]`
    /// (a recorded draw, for comparing with another implementation).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_unipc_from(
        &self,
        be: &B,
        noise: Vec<f32>,
        embeds: &[f32],
        negative: Option<&[f32]>,
        steps: usize,
        shift: f64,
        guidance: f32,
        opt: &Options,
        t: &mut Timings,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Result<Vec<f32>> {
        use longlive_core::unipc::{UniPc, UniPcSchedule};
        let cfg = &self.dit.cfg;
        opt.geometry.validate(cfg)?;
        let n = opt.geometry.latent_len(cfg);
        if noise.len() != n {
            return Err(longlive_core::Error::Geometry(format!(
                "starting noise has {} values, the latent {n}",
                noise.len()
            )));
        }
        let cfg_on = guidance != 1.0;
        if cfg_on && negative.is_none() {
            return Err(longlive_core::Error::Geometry(
                "CFG needs a negative prompt".into(),
            ));
        }
        let t0 = Instant::now();
        let prompt = self.dit.prepare_prompt(be, embeds);
        let neg = negative
            .filter(|_| cfg_on)
            .map(|e| self.dit.prepare_prompt(be, e));
        let sched = UniPcSchedule::new(steps, shift);
        let mods: Vec<_> = sched
            .timesteps
            .iter()
            .map(|&ts| self.dit.step_mods(be, ts))
            .collect();
        let ws = self.dit.workspace(
            be,
            opt.geometry.latent_for(cfg),
            opt.ffn_chunk,
            opt.attention,
        );
        let mut u = UniPc::new(be, sched, n);
        be.sync();
        t.prompt_s = t0.elapsed().as_secs_f64();
        on(Event::Prepared { secs: t.prompt_s });

        let x = be.upload(&noise);
        let v = be.alloc(n);
        let (vn, mix) = if cfg_on {
            (be.alloc(n), be.alloc(n))
        } else {
            (be.alloc(1), be.alloc(1))
        };
        let mut clock = StepClock::start(be);
        let mut report = |done: Vec<(usize, f64)>, t: &mut Timings| {
            for (index, secs) in done {
                t.steps_s.push(secs);
                on(Event::Step {
                    index,
                    total: mods.len(),
                    secs,
                });
            }
        };
        let mut i = 0;
        while !u.done() {
            self.dit.forward(be, &ws, &x, &mods[i], &prompt, &v);
            let flow = if let Some(np) = &neg {
                self.dit.forward(be, &ws, &x, &mods[i], np, &vn);
                be.lincomb(&mix, &[(1.0 - guidance, &vn), (guidance, &v)], n);
                &mix
            } else {
                &v
            };
            u.step_n(be, flow, &x, n);
            report(clock.step(be), t);
            i += 1;
        }
        report(clock.finish(), t);
        Ok(be.download(&x))
    }

    /// TAEHV decode of a `[C, T, H, W]` latent.
    pub fn decode(
        &self,
        be: &B,
        latent: &[f32],
        g: &Geometry,
        chunk: usize,
        t: &mut Timings,
    ) -> Video {
        self.decode_with(be, latent, g, chunk, t, &mut |_| {})
    }

    pub fn decode_with(
        &self,
        be: &B,
        latent: &[f32],
        g: &Geometry,
        chunk: usize,
        t: &mut Timings,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Video {
        let t0 = Instant::now();
        let (lt, lh, lw) = g.latent_for(&self.dit.cfg);
        let tae = self
            .tae
            .as_ref()
            .expect("Pipeline::decode needs a TAEHV decoder");
        let c = tae.cfg.latent_channels;
        let mut st = tae.state();
        let mut out = Vec::new();
        let (mut width, mut height, mut frames) = (0, 0, 0);
        let chunk = chunk.max(1);
        let plane = lh * lw;
        // [C, T, h, w] → frame-major [nfr, C, h, w] for one chunk.
        let gather = |f0: usize, nfr: usize| {
            let mut z = Vec::with_capacity(nfr * c * plane);
            for f in f0..f0 + nfr {
                for ch in 0..c {
                    z.extend_from_slice(&latent[(ch * lt + f) * plane..][..plane]);
                }
            }
            z
        };
        // Pipelined: chunk i+1 is queued on the device before chunk i is
        // handed out, so the host side overlaps GPU work. The device packs
        // each chunk to 8-bit RGBA (`Chunk::pack`); the host only drops alpha.
        let starts: Vec<usize> = (0..lt).step_by(chunk).collect();
        let launch = |st: &mut crate::taehv::DecodeState<B>, f0: usize| {
            let nfr = chunk.min(lt - f0);
            let c = tae.launch_chunk(be, st, &gather(f0, nfr), nfr, lh, lw);
            let packed = c.pack(be);
            (c, packed)
        };
        let (mut cur, packed) = launch(&mut st, starts[0]);
        let mut raw = be.download_rgba8(&packed);
        for i in 0..starts.len() {
            let next = (i + 1 < starts.len()).then(|| launch(&mut st, starts[i + 1]));
            let (count, h, w) = cur.dims();
            let rgba = &raw[..count * h * w * 4];
            let rgb = longlive_core::backend::rgba_to_rgb(rgba);
            (width, height) = (w, h);
            frames += count;
            let start = out.len();
            out.extend_from_slice(&rgb);
            on(Event::Frames {
                first: frames - count,
                count,
                width,
                height,
                rgb: &out[start..],
            });
            if let Some((n, packed)) = next {
                raw = be.download_rgba8(&packed);
                cur = n;
            }
        }
        t.decode_s = t0.elapsed().as_secs_f64();
        Video {
            frames,
            width,
            height,
            rgb: out,
        }
    }

    pub fn generate(&self, be: &B, embeds: &[f32], opt: &Options) -> Result<(Video, Timings)> {
        self.generate_with(be, embeds, opt, &mut |_| {})
    }

    /// [`Pipeline::generate`], reporting progress to `on` as it goes.
    pub fn generate_with(
        &self,
        be: &B,
        embeds: &[f32],
        opt: &Options,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Result<(Video, Timings)> {
        let mut t = Timings::default();
        let latent = self.denoise_with(be, embeds, opt, &mut t, on)?;
        let video = self.decode_with(be, &latent, &opt.geometry, opt.tae_chunk, &mut t, on);
        Ok((video, t))
    }
}
