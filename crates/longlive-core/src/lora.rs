//! LoRA adapters merged into the base weights at load time.
//!
//! Every LongLive release trains a PEFT LoRA on top of a causal Wan
//! generator: LongLive 1.0's `lora.pt` (rank 256, alpha 256, every linear of
//! every attention block of Wan2.1-T2V-1.3B), LongLive 2.0's training-layout
//! adapter (rank 128 / 128, Wan2.2-TI2V-5B) and LongLive-Plug's few-step and
//! CFG adapters (applied at weights 1.0 and 0.5). `scripts/convert_longlive.py`
//! writes them as `<diffusers module>.lora_A.weight [r, in]` /
//! `.lora_B.weight [out, r]`; other common layouts are read as they are:
//! PEFT's `.default` infix and `base_model.model.` prefix, `transformer.` /
//! `diffusion_model.` prefixes, `lora_down` / `lora_up`, a per-module
//! `.alpha` tensor, original Wan module names.
//!
//! `W += strength · (alpha / r) · B·A`, exact in f32, before the weight is
//! quantized or uploaded, so an adapter costs nothing per step. A pair whose
//! module is not a linear of the model is an error, never ignored.

use crate::{
    Error, Result,
    weights::{SafetensorsDir, WeightSource},
};
use std::collections::{HashMap, HashSet};

/// Original Wan module names -> Diffusers', in order, as substring
/// replacements (`scripts/convert_self_forcing.py`'s table).
const RENAMES: &[(&str, &str)] = &[
    (
        "time_embedding.0",
        "condition_embedder.time_embedder.linear_1",
    ),
    (
        "time_embedding.2",
        "condition_embedder.time_embedder.linear_2",
    ),
    (
        "text_embedding.0",
        "condition_embedder.text_embedder.linear_1",
    ),
    (
        "text_embedding.2",
        "condition_embedder.text_embedder.linear_2",
    ),
    ("time_projection.1", "condition_embedder.time_proj"),
    ("head.head", "proj_out"),
    ("ffn.0", "ffn.net.0.proj"),
    ("ffn.2", "ffn.net.2"),
    ("self_attn.q", "attn1.to_q"),
    ("self_attn.k", "attn1.to_k"),
    ("self_attn.v", "attn1.to_v"),
    ("self_attn.o", "attn1.to_out.0"),
    ("cross_attn.q", "attn2.to_q"),
    ("cross_attn.k", "attn2.to_k"),
    ("cross_attn.v", "attn2.to_v"),
    ("cross_attn.o", "attn2.to_out.0"),
];

/// Wrapper prefixes stripped from adapter keys.
const PREFIXES: &[&str] = &[
    "base_model.model.",
    "generator.model.",
    "transformer.",
    "diffusion_model.",
    "model.",
];

/// A module name in Diffusers form.
pub fn diffusers_module(name: &str) -> String {
    let mut n = name;
    let mut again = true;
    while again {
        again = false;
        for p in PREFIXES {
            if let Some(r) = n.strip_prefix(p) {
                n = r;
                again = true;
            }
        }
    }
    let mut n = n.to_string();
    // Already Diffusers: `attn1.to_q` must not match `self_attn.q`.
    if !n.contains("attn1.") && !n.contains("attn2.") && !n.contains("ffn.net.") {
        for (old, new) in RENAMES {
            if n.contains(old) {
                n = n.replace(old, new);
            }
        }
    }
    n
}

/// One LoRA pair: tensor names in the file.
#[derive(Debug, Clone)]
struct Pair {
    a: String,
    b: String,
    alpha: Option<String>,
}

/// One adapter file.
pub struct Adapter {
    src: SafetensorsDir,
    /// Diffusers module (no `.weight`) -> its pair.
    pairs: HashMap<String, Pair>,
    /// `alpha / rank` from the variant's config, when it gives both.
    config_scale: Option<f32>,
    /// The file's `alpha` metadata.
    file_alpha: Option<f32>,
    /// Multiplier on every pair (LongLive-Plug's CFG adapter: 0.5).
    pub strength: f32,
    pub name: String,
}

impl Adapter {
    /// Open an adapter at `strength`; `alpha` / `rank` from the variant's
    /// config when known. The scale of a pair is, first match wins, a
    /// per-module `.alpha` tensor over the pair's rank, the file's `alpha`
    /// metadata over the pair's rank, the config's `alpha / rank`, 1.
    pub fn open(
        path: &std::path::Path,
        alpha: Option<f32>,
        rank: Option<usize>,
        strength: f32,
    ) -> Result<Self> {
        let src = SafetensorsDir::open(path)?;
        let mut pairs: HashMap<String, Pair> = HashMap::new();
        let names: Vec<String> = src.names().map(str::to_string).collect();
        for n in &names {
            let (module, b) = if let Some(p) = n.find(".lora_A") {
                (&n[..p], n.replacen(".lora_A", ".lora_B", 1))
            } else if let Some(p) = n.find(".lora_down") {
                (&n[..p], n.replacen(".lora_down", ".lora_up", 1))
            } else {
                continue;
            };
            if !src.contains_raw(&b) {
                return Err(Error::Weights(format!(
                    "{}: `{n}` has no `{b}`",
                    path.display()
                )));
            }
            let alpha = format!("{module}.alpha");
            let key = diffusers_module(module);
            let pair = Pair {
                a: n.clone(),
                b,
                alpha: src.contains_raw(&alpha).then_some(alpha),
            };
            if pairs.insert(key.clone(), pair).is_some() {
                return Err(Error::Weights(format!(
                    "{}: two LoRA pairs for `{key}`",
                    path.display()
                )));
            }
        }
        if pairs.is_empty() {
            return Err(Error::Weights(format!(
                "{}: no LoRA pairs (`<module>.lora_A.weight` / `.lora_B.weight`)",
                path.display()
            )));
        }
        let file_alpha = src
            .metadata("alpha")
            .and_then(|v| v.trim().parse::<f32>().ok());
        let config_scale = match (alpha, rank) {
            (Some(a), Some(r)) if r > 0 => Some(a / r as f32),
            _ => None,
        };
        Ok(Self {
            src,
            pairs,
            config_scale,
            file_alpha,
            strength,
            name: path.display().to_string(),
        })
    }

    /// Diffusers modules this adapter changes, sorted.
    pub fn modules(&self) -> Vec<String> {
        let mut v: Vec<String> = self.pairs.keys().cloned().collect();
        v.sort();
        v
    }

    pub fn touches(&self, module: &str) -> bool {
        self.pairs.contains_key(module)
    }

    /// The factor on `B·A` for `module`'s rank-`r` pair.
    pub fn pair_scale(&self, module: &str, r: usize) -> Result<f32> {
        let p = &self.pairs[module];
        let base = if let Some(a) = &p.alpha {
            self.src.get(a, &[])?[0] / r as f32
        } else if let Some(a) = self.file_alpha {
            a / r as f32
        } else {
            self.config_scale.unwrap_or(1.0)
        };
        Ok(base * self.strength)
    }

    /// `w += scale · B·A` for `module` (`w` row-major `[out, inp]`).
    pub fn apply(&self, module: &str, w: &mut [f32], out: usize, inp: usize) -> Result<()> {
        let p = &self.pairs[module];
        let (_, ashape, _) = self.src.raw(&p.a)?;
        if ashape.len() != 2 || ashape[1] != inp {
            return Err(Error::Weights(format!(
                "`{}` is {ashape:?}, expected [r, {inp}]",
                p.a
            )));
        }
        let r = ashape[0];
        let a = self.src.get(&p.a, &[r, inp])?;
        let b = self.src.get(&p.b, &[out, r])?;
        merge_lora(w, &a, &b, out, inp, r, self.pair_scale(module, r)?);
        Ok(())
    }
}

/// A [`WeightSource`] whose linears carry every adapter's delta.
pub struct Merged<S: WeightSource> {
    base: S,
    adapters: Vec<Adapter>,
}

impl<S: WeightSource> Merged<S> {
    /// `linears` are the model's linear modules (no `.weight`): every pair of
    /// every adapter must land on one of them.
    pub fn new(base: S, adapters: Vec<Adapter>, linears: &HashSet<String>) -> Result<Self> {
        for a in &adapters {
            let unknown: Vec<String> = a
                .modules()
                .into_iter()
                .filter(|m| !linears.contains(m))
                .collect();
            if !unknown.is_empty() {
                return Err(Error::Weights(format!(
                    "{}: {} LoRA module(s) are not linears of this model, e.g. {:?}",
                    a.name,
                    unknown.len(),
                    &unknown[..unknown.len().min(3)]
                )));
            }
        }
        Ok(Self { base, adapters })
    }

    pub fn adapters(&self) -> &[Adapter] {
        &self.adapters
    }

    fn touched(&self, module: &str) -> bool {
        self.adapters.iter().any(|a| a.touches(module))
    }
}

impl<S: WeightSource> WeightSource for Merged<S> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let Some(module) = name.strip_suffix(".weight").filter(|m| self.touched(m)) else {
            return self.base.get(name, shape);
        };
        if shape.len() != 2 {
            return Err(Error::Weights(format!(
                "LoRA on `{name}` of shape {shape:?}: only linears take adapters"
            )));
        }
        let mut w = if self.base.contains(name) {
            self.base.get(name, shape)?
        } else {
            match self.base.stored(module)? {
                Some(s) => s.dequantize(),
                None => return self.base.get(name, shape),
            }
        };
        for a in self.adapters.iter().filter(|a| a.touches(module)) {
            a.apply(module, &mut w, shape[0], shape[1])?;
        }
        Ok(w)
    }

    fn contains(&self, name: &str) -> bool {
        self.base.contains(name)
            || name
                .strip_suffix(".weight")
                .is_some_and(|m| self.touched(m) && self.base.has_linear(m))
    }

    fn stored(&self, key: &str) -> Result<Option<crate::quant::Stored>> {
        // A merged linear is rebuilt in f32 (and re-quantized by the loader).
        if self.touched(key) {
            return Ok(None);
        }
        self.base.stored(key)
    }

    fn has_linear(&self, key: &str) -> bool {
        self.base.has_linear(key)
    }
}

/// `w += scale · B·A` with `a` `[r, inp]`, `b` `[out, r]`, blocked over rows
/// across threads.
pub fn merge_lora(
    w: &mut [f32],
    a: &[f32],
    b: &[f32],
    out: usize,
    inp: usize,
    r: usize,
    scale: f32,
) {
    assert_eq!(w.len(), out * inp);
    assert_eq!(a.len(), r * inp);
    assert_eq!(b.len(), out * r);
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    let per = out.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (ci, wc) in w.chunks_mut(per * inp).enumerate() {
            sc.spawn(move || {
                let row0 = ci * per;
                for (i, wr) in wc.chunks_mut(inp).enumerate() {
                    let brow = &b[(row0 + i) * r..][..r];
                    for (k, &bk) in brow.iter().enumerate() {
                        if bk == 0.0 {
                            continue;
                        }
                        let s = bk * scale;
                        for (x, &av) in wr.iter_mut().zip(&a[k * inp..][..inp]) {
                            *x += s * av;
                        }
                    }
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::{Tensor, f32_bytes, write};
    use safetensors::Dtype;

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("longlive-lora-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn t(name: &str, shape: &[usize], v: &[f32]) -> Tensor {
        (name.into(), Dtype::F32, shape.to_vec(), f32_bytes(v))
    }

    #[test]
    fn module_names_normalise() {
        assert_eq!(
            diffusers_module("base_model.model.blocks.3.self_attn.q"),
            "blocks.3.attn1.to_q"
        );
        assert_eq!(
            diffusers_module("diffusion_model.blocks.0.ffn.2"),
            "blocks.0.ffn.net.2"
        );
        assert_eq!(
            diffusers_module("blocks.0.ffn.0"),
            "blocks.0.ffn.net.0.proj"
        );
        assert_eq!(
            diffusers_module("transformer.blocks.1.attn2.to_out.0"),
            "blocks.1.attn2.to_out.0"
        );
        assert_eq!(
            diffusers_module("blocks.1.cross_attn.o"),
            "blocks.1.attn2.to_out.0"
        );
    }

    #[test]
    fn merge_matches_naive() {
        let (out, inp, r) = (5, 7, 3);
        let a: Vec<f32> = (0..r * inp).map(|i| i as f32 * 0.1).collect();
        let b: Vec<f32> = (0..out * r).map(|i| 1.0 - i as f32 * 0.05).collect();
        let mut w = vec![0.5f32; out * inp];
        merge_lora(&mut w, &a, &b, out, inp, r, 2.0);
        for i in 0..out {
            for j in 0..inp {
                let s: f32 = 0.5
                    + (0..r)
                        .map(|k| 2.0 * b[i * r + k] * a[k * inp + j])
                        .sum::<f32>();
                assert!((w[i * inp + j] - s).abs() < 1e-5);
            }
        }
    }

    /// Two adapters stacked (LongLive-Plug: few-step at 1.0, CFG at 0.5) on
    /// one base, PEFT and native names, alpha precedence, unknown modules.
    #[test]
    fn stacked_adapters_merge_and_unknown_modules_fail() {
        let d = tmp("stack");
        write(
            &d.join("base.safetensors"),
            &[
                t("blocks.0.attn1.to_q.weight", &[2, 2], &[1., 0., 0., 1.]),
                t("blocks.0.attn1.to_q.bias", &[2], &[0., 0.]),
            ],
            HashMap::new(),
        )
        .unwrap();
        // PEFT, native names, `.default`: B·A = [[1, 2], [0, 0]], alpha/r from config = 2.
        write(
            &d.join("steps.safetensors"),
            &[
                t(
                    "base_model.model.blocks.0.self_attn.q.lora_A.default.weight",
                    &[1, 2],
                    &[1., 2.],
                ),
                t(
                    "base_model.model.blocks.0.self_attn.q.lora_B.default.weight",
                    &[2, 1],
                    &[1., 0.],
                ),
            ],
            HashMap::new(),
        )
        .unwrap();
        // Diffusers names, a per-module alpha of 2 over rank 1, strength 0.5.
        write(
            &d.join("cfg.safetensors"),
            &[
                t("blocks.0.attn1.to_q.lora_down.weight", &[1, 2], &[0., 1.]),
                t("blocks.0.attn1.to_q.lora_up.weight", &[2, 1], &[0., 1.]),
                t("blocks.0.attn1.to_q.alpha", &[], &[2.]),
            ],
            HashMap::new(),
        )
        .unwrap();
        let base = SafetensorsDir::open(&d.join("base.safetensors")).unwrap();
        let a1 = Adapter::open(&d.join("steps.safetensors"), Some(4.0), Some(2), 1.0).unwrap();
        let a2 = Adapter::open(&d.join("cfg.safetensors"), None, None, 0.5).unwrap();
        let linears: HashSet<String> = ["blocks.0.attn1.to_q".to_string()].into();
        let m = Merged::new(base, vec![a1, a2], &linears).unwrap();
        let w = m.get("blocks.0.attn1.to_q.weight", &[2, 2]).unwrap();
        // I + 2·[[1, 2], [0, 0]] + 0.5·2·[[0, 0], [0, 1]]
        assert_eq!(w, vec![3., 4., 0., 2.]);
        assert_eq!(
            m.get("blocks.0.attn1.to_q.bias", &[2]).unwrap(),
            vec![0., 0.]
        );
        assert!(m.stored("blocks.0.attn1.to_q").unwrap().is_none());

        let base = SafetensorsDir::open(&d.join("base.safetensors")).unwrap();
        let a = Adapter::open(&d.join("steps.safetensors"), None, None, 1.0).unwrap();
        let none: HashSet<String> = HashSet::new();
        assert!(Merged::new(base, vec![a], &none).is_err());
        std::fs::remove_dir_all(&d).ok();
    }
}
