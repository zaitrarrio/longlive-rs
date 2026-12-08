//! A checkpoint that stores its block linears the way the LongLive 2.0 NVFP4
//! release's `model_4o6.pt` does (FourOverSix codes per `nn.Linear`, no
//! `.weight`; `Stored::Nvfp4`) loads into the same DiT as the bf16 weights
//! quantized at load with `--weights nvfp4-4o6`, and with `--weights native`
//! keeps the release's W4A4 (FourOverSix activations).

use longlive_core::{
    Backend, Result,
    config::WanConfig,
    quant::{Fp4Recipe, Nvfp4, Stored, WeightQuant},
    rng::Rng,
    weights::{Synthetic, WeightSource},
};
use longlive_cpu::Cpu;
use longlive_model::WanDit;

/// Synthetic weights with every block linear served as stored FourOverSix.
struct Release(Synthetic, WanConfig);

impl Release {
    fn block_linear(key: &str) -> bool {
        key.starts_with("blocks.")
            && ["attn1.", "attn2.", "ffn."].iter().any(|m| key.contains(m))
            && !key.contains("norm")
    }
}

impl WeightSource for Release {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.0.get(name, shape)
    }

    fn contains(&self, name: &str) -> bool {
        match name.strip_suffix(".weight") {
            Some(k) if Self::block_linear(k) => false,
            _ => name.ends_with(".weight.nvfp4") || self.0.contains(name),
        }
    }

    fn stored(&self, key: &str) -> Result<Option<Stored>> {
        if !Self::block_linear(key) {
            return Ok(None);
        }
        let d = self.1.dim();
        let (o, i) = match key {
            k if k.ends_with("ffn.net.0.proj") => (self.1.ffn_dim, d),
            k if k.ends_with("ffn.net.2") => (d, self.1.ffn_dim),
            _ => (d, d),
        };
        let w = self.0.get(&format!("{key}.weight"), &[o, i])?;
        // The release quantizes bf16 weights; `quantize_with` rounds them.
        Ok(Some(Stored::Nvfp4(Nvfp4::quantize_with(
            &w,
            o,
            i,
            true,
            Fp4Recipe::FourOverSix,
        ))))
    }
}

#[test]
fn stored_fouroversix_equals_load_time_fouroversix() {
    let cfg = WanConfig {
        head_dim: 64,
        ffn_dim: 96,
        ..WanConfig::tiny()
    };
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
    let syn = Synthetic { seed: 6 };
    let fos: WeightQuant = "nvfp4-4o6".parse().unwrap();
    let load_time = run(&WanDit::load_with(&cpu, cfg.clone(), &syn, fos).unwrap());
    let stored = Release(Synthetic { seed: 6 }, cfg.clone());
    let a = run(&WanDit::load_with(&cpu, cfg.clone(), &stored, WeightQuant::Native).unwrap());
    let b = run(&WanDit::load_with(&cpu, cfg.clone(), &stored, fos).unwrap());
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a), bits(&load_time));
    assert_eq!(bits(&b), bits(&load_time));
    // W4A16 on the stored codes moves the output: the activation side is real.
    let a16: WeightQuant = "nvfp4-4o6-a16".parse().unwrap();
    let c = run(&WanDit::load_with(&cpu, cfg.clone(), &stored, a16).unwrap());
    assert_ne!(bits(&c), bits(&load_time));
    let native = run(&WanDit::load(&cpu, cfg.clone(), &syn).unwrap());
    assert_ne!(bits(&native), bits(&load_time));
}
