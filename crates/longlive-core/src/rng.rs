//! Deterministic standard-normal noise: the same seed gives the same latents on
//! every backend and every platform (wasm included), so backend parity can be
//! checked end to end. SplitMix64 → Box–Muller.

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `(0, 1]`.
    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n + 1);
        while out.len() < n {
            let (u1, u2) = (self.unit(), self.unit());
            let r = (-2.0 * u1.ln()).sqrt();
            let th = std::f64::consts::TAU * u2;
            out.push((r * th.cos()) as f32);
            out.push((r * th.sin()) as f32);
        }
        out.truncate(n);
        out
    }

    /// Uniform in `[-a, a)`; for synthetic weights.
    pub fn uniform(&mut self, n: usize, a: f32) -> Vec<f32> {
        (0..n)
            .map(|_| ((self.unit() * 2.0 - 1.0) as f32) * a)
            .collect()
    }
}

/// Where a rollout's noise comes from: the seeded [`Rng`], or draws
/// recorded elsewhere (the PyTorch release's `torch.randn` calls, see
/// `scripts/reference/release_side_by_side.py`), replayed in order so the
/// two pipelines can be compared tensor by tensor.
pub enum Noise {
    Rng(Rng),
    Replay { draws: Vec<Vec<f32>>, next: usize },
}

impl Noise {
    /// Draws stored as `noise.00000`, `noise.00001`, … (any shape, f32 /
    /// bf16 / f16), consumed in index order.
    pub fn replay(path: &std::path::Path) -> crate::Result<Self> {
        use crate::weights::{SafetensorsDir, WeightSource};
        let st = SafetensorsDir::open(path)?;
        let mut names: Vec<&str> = st.names().filter(|n| n.starts_with("noise.")).collect();
        names.sort_unstable();
        if names.is_empty() {
            return Err(crate::Error::Weights(format!(
                "{}: no `noise.NNNNN` tensors",
                path.display()
            )));
        }
        let draws = names
            .iter()
            .map(|n| {
                let (_, shape, _) = st.raw(n)?;
                st.get(n, &shape)
            })
            .collect::<crate::Result<Vec<_>>>()?;
        Ok(Self::Replay { draws, next: 0 })
    }

    /// `n` standard-normal values. A replayed draw must have exactly `n`.
    pub fn normal(&mut self, n: usize) -> crate::Result<Vec<f32>> {
        match self {
            Noise::Rng(r) => Ok(r.normal(n)),
            Noise::Replay { draws, next } => {
                let (i, recorded) = (*next, draws.len());
                let d = draws.get_mut(i).ok_or_else(|| {
                    crate::Error::Geometry(format!(
                        "noise replay: draw {i} asked for, only {recorded} recorded"
                    ))
                })?;
                if d.len() != n {
                    return Err(crate::Error::Geometry(format!(
                        "noise replay: draw {i} has {} values, the rollout needs {n}",
                        d.len()
                    )));
                }
                *next += 1;
                Ok(std::mem::take(d))
            }
        }
    }

    /// Replayed draws not consumed yet (0 for the seeded generator).
    pub fn remaining(&self) -> usize {
        match self {
            Noise::Rng(_) => 0,
            Noise::Replay { draws, next } => draws.len() - next,
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn normal_moments() {
        let v = super::Rng::new(7).normal(200_000);
        let m = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / v.len() as f64;
        assert!(m.abs() < 0.01 && (var - 1.0).abs() < 0.02, "{m} {var}");
    }

    #[test]
    fn replay_hands_back_the_draws_in_order() {
        use crate::export::{f32_bytes, write};
        use safetensors::Dtype;
        let p =
            std::env::temp_dir().join(format!("longlive-noise-{}.safetensors", std::process::id()));
        let t = |i: usize, v: &[f32]| {
            (
                format!("noise.{i:05}"),
                Dtype::F32,
                vec![v.len()],
                f32_bytes(v),
            )
        };
        // Written out of order: the index decides.
        write(
            &p,
            &[t(1, &[3.0, 4.0, 5.0]), t(0, &[1.0, 2.0])],
            Default::default(),
        )
        .unwrap();
        let mut n = super::Noise::replay(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!(n.remaining(), 2);
        assert_eq!(n.normal(2).unwrap(), vec![1.0, 2.0]);
        assert!(n.normal(2).is_err(), "a size mismatch is an error");
        assert_eq!(n.normal(3).unwrap(), vec![3.0, 4.0, 5.0]);
        assert!(n.normal(1).is_err(), "past the last draw is an error");
    }
}
