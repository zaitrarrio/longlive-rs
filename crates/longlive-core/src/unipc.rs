//! LongLive 2.0's sampler: Wan's `FlowUniPCMultistepScheduler` (UniPC,
//! order 2, `predict_x0`, B(h) = `bh2`, `lower_order_final`, final σ 0),
//! driven as `pipeline/causal_diffusion_inference.py` drives it: a fresh
//! scheduler per block, `set_timesteps(steps, shift)` on a `shift = 1`
//! training table.
//!
//! Every update is a linear combination of at most four buffers (the
//! sample, the previous sample and two converted model outputs), so the
//! coefficients are computed on the host and the device runs one
//! [`Backend::lincomb`] per update: three per step, no reductions, no
//! host round trip. Held to the release's own scheduler file
//! (`scripts/reference/make_unipc_fixture.py`,
//! `crates/longlive-model/tests/unipc.rs`).

use crate::backend::Backend;

/// The timesteps fed to the DiT and the step sigmas (then a trailing 0).
#[derive(Debug, Clone, PartialEq)]
pub struct UniPcSchedule {
    /// `int64` timesteps as the scheduler hands them to the model.
    pub timesteps: Vec<f32>,
    /// f32 sigmas, `steps + 1` long, the last one 0.
    pub sigmas: Vec<f32>,
}

impl UniPcSchedule {
    /// `FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1)`
    /// followed by `set_timesteps(steps, shift=shift)`: σ from
    /// `linspace(σ_max, σ_min, steps + 1)[:-1]` of the training table
    /// (σ_max = f32(0.999), σ_min = 0), shifted `s·σ / (1 + (s − 1)·σ)`;
    /// timesteps `int64(1000·σ)`.
    pub fn new(steps: usize, shift: f64) -> Self {
        assert!(steps > 0, "UniPC needs at least one step");
        let n_train = 1000.0f64;
        // sigmas = 1 − linspace(1, 1/1000, 1000)[::-1], stored as f32.
        let sigma_max = (1.0 - 1.0 / n_train) as f32 as f64;
        let sigma_min = 0.0f64;
        let mut sig = Vec::with_capacity(steps + 1);
        let mut ts = Vec::with_capacity(steps);
        for i in 0..steps {
            // np.linspace(a, b, steps + 1)[i]
            let s = sigma_max + (sigma_min - sigma_max) * i as f64 / steps as f64;
            let s = shift * s / (1.0 + (shift - 1.0) * s);
            ts.push((s * n_train).trunc() as f32);
            sig.push(s as f32);
        }
        sig.push(0.0);
        Self {
            timesteps: ts,
            sigmas: sig,
        }
    }

    pub fn len(&self) -> usize {
        self.timesteps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.timesteps.is_empty()
    }
}

/// `λ = ln α − ln σ` with `α = 1 − σ` (f32 like the reference's tensors).
fn lambda(s: f32) -> f64 {
    let (a, s) = ((1.0 - s) as f64, s as f64);
    a.ln() - s.ln()
}

/// Which buffer a coefficient multiplies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Term {
    /// The sample the update starts from (`last_sample`).
    Last,
    /// The newest converted model output (`x0` prediction).
    M0,
    /// The one before it.
    M1,
    /// The output just converted at this step (corrector only).
    MNew,
}

/// Coefficients of one update.
pub type Update = Vec<(f32, Term)>;

/// Host-side UniPC state: the order bookkeeping and the coefficients.
#[derive(Debug, Clone)]
pub struct UniPcPlan {
    pub schedule: UniPcSchedule,
    step: usize,
    lower_order_nums: usize,
    this_order: usize,
}

impl UniPcPlan {
    pub fn new(schedule: UniPcSchedule) -> Self {
        Self {
            schedule,
            step: 0,
            lower_order_nums: 0,
            this_order: 0,
        }
    }

    /// The step about to run.
    pub fn step_index(&self) -> usize {
        self.step
    }

    /// The corrector (UniC) of step `step > 0`, applied to the converted
    /// output of this step, with the previous step's order: returns the
    /// corrected sample as a combination of `Last` (the previous sample),
    /// `M0` / `M1` (the previous outputs) and `MNew`.
    fn corrector(&self) -> Update {
        let s = &self.schedule.sigmas;
        let (i, order) = (self.step, self.this_order);
        let (st, s0) = (s[i], s[i - 1]);
        let at = (1.0 - st) as f64;
        let h = lambda(st) - lambda(s0);
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = hh.exp_m1();
        let last = st as f64 / s0 as f64;
        // x_t = last·x − α h_φ1 m0 − α B_h (Σ ρ_k D1_k + ρ_last (m − m0)).
        let mut c_m0 = -at * h_phi_1;
        let (rho_d, rho_t, rk) = if order == 1 {
            (0.0, 0.5, 1.0)
        } else {
            let rk = (lambda(s[i - 2]) - lambda(s0)) / h;
            let k0 = h_phi_1 / hh - 1.0;
            let b0 = k0 / b_h;
            let k1 = k0 / hh - 0.5;
            let b1 = k1 * 2.0 / b_h;
            // [[1, 1], [rk, 1]] ρ = [b0, b1]
            let r0 = (b0 - b1) / (1.0 - rk);
            (r0, b0 - r0, rk)
        };
        let g = at * b_h;
        // D1 = (m1 − m0) / rk
        let c_m1 = -g * rho_d / rk;
        c_m0 += g * rho_d / rk + g * rho_t;
        let c_new = -g * rho_t;
        let mut u = vec![(last as f32, Term::Last), (c_m0 as f32, Term::M0)];
        if order > 1 {
            u.push((c_m1 as f32, Term::M1));
        }
        u.push((c_new as f32, Term::MNew));
        u
    }

    /// The predictor (UniP) from step `step` to `step + 1` with
    /// `this_order`: `Last` is the (corrected) sample, `M0` this step's
    /// output, `M1` the previous one.
    fn predictor(&self) -> Update {
        let s = &self.schedule.sigmas;
        let (i, order) = (self.step, self.this_order);
        let (st, s0) = (s[i + 1], s[i]);
        let at = (1.0 - st) as f64;
        let h = lambda(st) - lambda(s0);
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = hh.exp_m1();
        let last = st as f64 / s0 as f64;
        let mut u = vec![(last as f32, Term::Last)];
        let mut c_m0 = -at * h_phi_1;
        if order == 2 {
            let rk = (lambda(s[i - 1]) - lambda(s0)) / h;
            // − α B_h · 0.5 · (m1 − m0) / rk
            let g = at * b_h * 0.5 / rk;
            c_m0 += g;
            u.push((c_m0 as f32, Term::M0));
            u.push((-g as f32, Term::M1));
        } else {
            u.push((c_m0 as f32, Term::M0));
        }
        u
    }

    /// Advance the bookkeeping for one `scheduler.step` and return
    /// `(corrector, predictor)` (the corrector from the second step on).
    pub fn next(&mut self) -> (Option<Update>, Update) {
        assert!(
            self.step < self.schedule.len(),
            "UniPC ran past its last step"
        );
        let corr = (self.step > 0).then(|| self.corrector());
        let steps = self.schedule.len();
        self.this_order = 2.min(steps - self.step).min(self.lower_order_nums + 1);
        let pred = self.predictor();
        if self.lower_order_nums < 2 {
            self.lower_order_nums += 1;
        }
        self.step += 1;
        (corr, pred)
    }
}

/// UniPC on the device for one block: the plan plus three converted-output
/// slots and the previous sample.
pub struct UniPc<B: Backend> {
    plan: UniPcPlan,
    /// Converted outputs: `slots[hist[0]]` is M1, `slots[hist[1]]` M0.
    slots: [B::Buf; 3],
    hist: Vec<usize>,
    last: B::Buf,
    tmp: B::Buf,
    n: usize,
}

impl<B: Backend> UniPc<B> {
    /// Buffers for `n`-element samples.
    pub fn new(be: &B, schedule: UniPcSchedule, n: usize) -> Self {
        Self {
            plan: UniPcPlan::new(schedule),
            slots: [be.alloc(n), be.alloc(n), be.alloc(n)],
            hist: Vec::new(),
            last: be.alloc(n),
            tmp: be.alloc(n),
            n,
        }
    }

    pub fn schedule(&self) -> &UniPcSchedule {
        &self.plan.schedule
    }

    /// Restart for the next block (same schedule, same buffers).
    pub fn reset(&mut self) {
        self.plan = UniPcPlan::new(self.plan.schedule.clone());
        self.hist.clear();
    }

    /// The DiT timestep of the step about to run.
    pub fn timestep(&self) -> f32 {
        self.plan.schedule.timesteps[self.plan.step_index()]
    }

    /// σ of the step about to run.
    pub fn sigma(&self) -> f32 {
        self.plan.schedule.sigmas[self.plan.step_index()]
    }

    /// Whether every step has run.
    pub fn done(&self) -> bool {
        self.plan.step_index() == self.plan.schedule.len()
    }

    /// `scheduler.step(flow, t, x)`: `x` (the sample the flow was predicted
    /// at) becomes the next sample, in place.
    pub fn step(&mut self, be: &B, flow: &B::Buf, x: &B::Buf) {
        self.step_n(be, flow, x, self.n);
    }

    /// [`UniPc::step`] on the first `n` elements (a shorter block in the
    /// same buffers: LongLive 2.0's one-frame first block).
    pub fn step_n(&mut self, be: &B, flow: &B::Buf, x: &B::Buf, n: usize) {
        assert!(n <= self.n, "UniPC buffers hold {} values, not {n}", self.n);
        let sigma = self.sigma();
        // The converted output x0 = x − σ·flow into a free slot.
        let new = (0..3)
            .find(|s| !self.hist.contains(s))
            .expect("a free slot");
        be.lincomb(&self.slots[new], &[(1.0, x), (-sigma, flow)], n);
        let (corr, pred) = self.plan.next();
        let pick = |t: Term, hist: &[usize], new: usize| -> usize {
            match t {
                Term::M0 => hist[hist.len() - 1],
                Term::M1 => hist[hist.len() - 2],
                Term::MNew => new,
                Term::Last => unreachable!(),
            }
        };
        match corr {
            Some(c) => {
                let terms: Vec<(f32, &B::Buf)> = c
                    .iter()
                    .map(|&(k, t)| match t {
                        Term::Last => (k, &self.last),
                        _ => (k, &self.slots[pick(t, &self.hist, new)]),
                    })
                    .collect();
                be.lincomb(&self.tmp, &terms, n);
                std::mem::swap(&mut self.last, &mut self.tmp);
            }
            None => be.copy(x, 0, &self.last, 0, n),
        }
        self.hist.push(new);
        if self.hist.len() > 2 {
            self.hist.remove(0);
        }
        let terms: Vec<(f32, &B::Buf)> = pred
            .iter()
            .map(|&(k, t)| match t {
                Term::Last => (k, &self.last),
                _ => (k, &self.slots[pick(t, &self.hist, usize::MAX)]),
            })
            .collect();
        be.lincomb(x, &terms, n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longlive2_schedule() {
        // LongLive 2.0's inference.yaml: 4 steps, shift 5.
        let s = UniPcSchedule::new(4, 5.0);
        assert_eq!(s.timesteps, vec![999.0, 937.0, 833.0, 624.0]);
        assert!((s.sigmas[1] - 0.937_265_46).abs() < 1e-6);
        assert_eq!(*s.sigmas.last().unwrap(), 0.0);
    }

    #[test]
    fn orders_follow_lower_order_final() {
        let mut p = UniPcPlan::new(UniPcSchedule::new(4, 5.0));
        let mut orders = Vec::new();
        for _ in 0..4 {
            let (c, pr) = p.next();
            orders.push((c.map(|c| c.len()), pr.len()));
        }
        // Step 0: order 1, no corrector; 1 and 2: order 2; 3: order 1 to σ = 0.
        assert_eq!(
            orders,
            vec![(None, 2), (Some(3), 3), (Some(4), 3), (Some(4), 2)]
        );
    }

    #[test]
    fn the_last_step_lands_on_the_prediction() {
        // σ_next = 0: x_next = x0 (the converted output) exactly.
        let mut p = UniPcPlan::new(UniPcSchedule::new(2, 5.0));
        p.next();
        let (_, pred) = p.next();
        assert_eq!(pred, vec![(0.0, Term::Last), (1.0, Term::M0)]);
    }
}
