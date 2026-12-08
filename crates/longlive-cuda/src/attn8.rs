//! 8-bit self-attention on CUDA (`longlive_core::attn8`; h3-rs's `--qk8` /
//! `--pv8` kernels in `attn8.cu`): INT8 Q·Kᵀ on `mma.s8` (sm_80+) and FP8
//! P·V on `mma.e4m3` (sm_89+) for head dims 64 and 128. Other head dims,
//! and cards before sm_80, run the host oracle (INT8 Q·Kᵀ rounded on the
//! host then the exact kernel; FP8 P·V entirely on the host). A pv8 call on
//! sm_80 – sm_86 warns once and runs INT8 Q·Kᵀ with bf16 P·V.

use crate::{Arg, CuBuf, Cuda, CudaError, err};
use cudarc::driver::{CudaFunction, CudaModule};
use longlive_core::Backend;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Token chunks of the two-stage per-head mean (`fw_attn_kmean{,2}`).
const KMEAN_CHUNKS: usize = 128;

/// (heads, sq, sk, d) → (q8, k8, qsc, ksc, kmean, kpart).
type QkScratch = ((usize, usize, usize, usize), [CuBuf; 6]);
/// (heads, sk, d) → (v8t, vmean, vpart, vsc).
type VScratch = ((usize, usize, usize), [CuBuf; 4]);

pub(crate) struct A8Kernels {
    /// `fw_attention_qk8_{64,128}`.
    qk8: [CudaFunction; 2],
    /// `fw_attention_pv8_{64,128}`.
    pv8: [CudaFunction; 2],
    kmean: CudaFunction,
    kmean2: CudaFunction,
    quant: CudaFunction,
    v8_max: CudaFunction,
    v8: CudaFunction,
    /// sm_80+: `mma.s8`.
    int8: bool,
    /// sm_89+: `mma.e4m3` and `cvt.rn.satfinite.e4m3x2`.
    fp8: bool,
    warned: AtomicBool,
    qk: std::sync::Mutex<Option<QkScratch>>,
    vs: std::sync::Mutex<Option<VScratch>>,
}

impl A8Kernels {
    pub(crate) fn load(module: &Arc<CudaModule>, maj: i32, min: i32) -> Result<Self, CudaError> {
        let get = |n: &str| module.load_function(n).map_err(err);
        Ok(Self {
            qk8: [get("fw_attention_qk8_64")?, get("fw_attention_qk8_128")?],
            pv8: [get("fw_attention_pv8_64")?, get("fw_attention_pv8_128")?],
            kmean: get("fw_attn_kmean")?,
            kmean2: get("fw_attn_kmean2")?,
            quant: get("fw_attn_qk8_quant")?,
            v8_max: get("fw_attn_v8_max")?,
            v8: get("fw_attn_v8")?,
            int8: maj >= 8,
            fp8: maj > 8 || (maj == 8 && min >= 9),
            warned: AtomicBool::new(false),
            qk: std::sync::Mutex::new(None),
            vs: std::sync::Mutex::new(None),
        })
    }
}

impl Cuda {
    /// Whether this head dim has the tensor-core kernels here.
    fn a8_kernel(&self, d: usize) -> Option<usize> {
        let scalar = std::env::var("LONGLIVE_CUDA_SCALAR_ATTN").is_ok();
        match d {
            64 if self.a8.int8 && !scalar => Some(0),
            128 if self.a8.int8 && !scalar => Some(1),
            _ => None,
        }
    }

    /// [`Backend::pv8_native`]: FP8 P·V runs as specified unless the int8
    /// kernel runs here without FP8 tensor cores.
    pub(crate) fn a8_pv8_native(&self, d: usize) -> bool {
        self.a8_kernel(d).is_none() || self.a8.fp8
    }

    /// `q` `[heads, sq, d]`, `k` / `v` `[heads, sk, d]` bf16; `out` `[sq, heads·d]`.
    pub(crate) fn attention8(
        &self,
        q: &CuBuf,
        k: &CuBuf,
        v: &CuBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        pv8: bool,
        out: &CuBuf,
    ) {
        assert!(
            heads * sq * d <= q.len
                && heads * sk * d <= k.len
                && heads * sk * d <= v.len
                && sq * heads * d <= out.len
        );
        let Some(ki) = self.a8_kernel(d) else {
            // No tensor-core kernel for this shape: the oracle's roundings on
            // the host (a conformance path).
            let (qh, kh) = (self.download(q), self.download(k));
            let (qh, kh) = (&qh[..heads * sq * d], &kh[..heads * sk * d]);
            if pv8 {
                let vh = self.download(v);
                let o = longlive_core::attn8::attention_pv8_reference(
                    qh,
                    kh,
                    &vh[..heads * sk * d],
                    heads,
                    sq,
                    sk,
                    d,
                );
                self.write(out, &o);
            } else {
                let (q8, k8) = longlive_core::attn8::attn_qk8_round(qh, kh, heads, sq, sk, d);
                let (qb, kb) = (self.upload(&q8), self.upload(&k8));
                self.attention(&qb, &kb, v, heads, sq, sk, d, out);
            }
            return;
        };
        let pv8 = pv8
            && (self.a8.fp8
                || {
                    if !self.a8.warned.swap(true, Ordering::Relaxed) {
                        eprintln!(
                            "cuda: no FP8 tensor cores before sm_89; --attn8 pv8 runs INT8 Q·Kᵀ with bf16 P·V"
                        );
                    }
                    false
                });
        let key = (heads, sq, sk, d);
        let mut guard = self.a8.qk.lock().unwrap();
        if guard.as_ref().is_none_or(|(k, _)| *k != key) {
            let (nqt, nkt) = (sq.div_ceil(64), sk.div_ceil(64));
            *guard = Some((
                key,
                [
                    self.alloc((heads * sq * d).div_ceil(2)),
                    self.alloc((heads * sk * d).div_ceil(2)),
                    Backend::upload_table(self, &vec![0.0; heads * nqt]),
                    Backend::upload_table(self, &vec![0.0; heads * nkt]),
                    Backend::upload_table(self, &vec![0.0; heads * d]),
                    Backend::upload_table(self, &vec![0.0; heads * KMEAN_CHUNKS * d]),
                ],
            ));
        }
        let (_, [q8, k8, qsc, ksc, kmean, kpart]) = guard.as_ref().unwrap();
        // Per-head channel mean of `x` into `mean` (two fixed-order stages).
        let mean = |x: &CuBuf, mean: &CuBuf| {
            let nch = KMEAN_CHUNKS as i32;
            self.launch(
                &self.a8.kmean,
                (KMEAN_CHUNKS as u32, heads as u32, 1),
                (128, 1, 1),
                &[
                    Arg::P(self.ptr(x)),
                    Arg::P(self.ptr(kpart)),
                    Arg::I(sk as i32),
                    Arg::I(d as i32),
                    Arg::I(nch),
                ],
            );
            self.launch(
                &self.a8.kmean2,
                (heads as u32, 1, 1),
                (128, 1, 1),
                &[
                    Arg::P(self.ptr(kpart)),
                    Arg::P(self.ptr(mean)),
                    Arg::I(sk as i32),
                    Arg::I(d as i32),
                    Arg::I(nch),
                ],
            );
        };
        mean(k, kmean);
        for (x, rows, x8, sc, has_mean) in [(q, sq, q8, qsc, 0), (k, sk, k8, ksc, 1)] {
            self.launch(
                &self.a8.quant,
                (rows.div_ceil(64) as u32, heads as u32, 1),
                (256, 1, 1),
                &[
                    Arg::P(self.ptr(x)),
                    Arg::P(self.ptr(kmean)),
                    Arg::P(self.ptr(x8)),
                    Arg::P(self.ptr(sc)),
                    Arg::I(rows as i32),
                    Arg::I(d as i32),
                    Arg::I(has_mean),
                ],
            );
        }
        let scale = 1.0 / (d as f32).sqrt();
        let grid = (sq.div_ceil(128) as u32, heads as u32, 1);
        if !pv8 {
            self.launch(
                &self.a8.qk8[ki],
                grid,
                (128, 1, 1),
                &[
                    Arg::P(self.ptr(v)),
                    Arg::P(self.ptr(out)),
                    Arg::I(heads as i32),
                    Arg::I(sq as i32),
                    Arg::I(sk as i32),
                    Arg::F(scale),
                    Arg::P(self.ptr(q8)),
                    Arg::P(self.ptr(k8)),
                    Arg::P(self.ptr(qsc)),
                    Arg::P(self.ptr(ksc)),
                ],
            );
            return;
        }
        // V: mean, chunk maxima, then the transposed E4M3 codes in mma
        // fragment order (fw_attn_v8).
        let vkey = (heads, sk, d);
        let skp = sk.div_ceil(32) * 32;
        let nparts = sk.div_ceil(64);
        let mut vg = self.a8.vs.lock().unwrap();
        if vg.as_ref().is_none_or(|(k, _)| *k != vkey) {
            *vg = Some((
                vkey,
                [
                    self.alloc((heads * d * skp).div_ceil(2)),
                    Backend::upload_table(self, &vec![0.0; heads * d]),
                    Backend::upload_table(self, &vec![0.0; heads * nparts]),
                    Backend::upload_table(self, &vec![0.0; heads]),
                ],
            ));
        }
        let (_, [v8t, vmean, vpart, vsc]) = vg.as_ref().unwrap();
        mean(v, vmean);
        self.launch(
            &self.a8.v8_max,
            (nparts as u32, heads as u32, 1),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(v)),
                Arg::P(self.ptr(vmean)),
                Arg::P(self.ptr(vpart)),
                Arg::I(sk as i32),
                Arg::I(d as i32),
            ],
        );
        self.launch(
            &self.a8.v8,
            ((skp / 32) as u32, heads as u32, 1),
            (128, 1, 1),
            &[
                Arg::P(self.ptr(v)),
                Arg::P(self.ptr(vmean)),
                Arg::P(self.ptr(vpart)),
                Arg::I(nparts as i32),
                Arg::P(self.ptr(vsc)),
                Arg::P(self.ptr(v8t)),
                Arg::I(sk as i32),
                Arg::I(d as i32),
            ],
        );
        self.launch(
            &self.a8.pv8[ki],
            grid,
            (128, 1, 1),
            &[
                Arg::P(self.ptr(out)),
                Arg::I(heads as i32),
                Arg::I(sq as i32),
                Arg::I(sk as i32),
                Arg::F(scale),
                Arg::P(self.ptr(q8)),
                Arg::P(self.ptr(k8)),
                Arg::P(self.ptr(qsc)),
                Arg::P(self.ptr(ksc)),
                Arg::P(self.ptr(v8t)),
                Arg::P(self.ptr(vmean)),
                Arg::P(self.ptr(vsc)),
            ],
        );
    }
}

#[cfg(test)]
mod tests {
    /// Needs libnvrtc only (see `kernels_compile_for_ampere_ada_and_blackwell`).
    #[test]
    fn attn8_kernels_are_in_the_module() {
        for arch in ["compute_80", "compute_89", "compute_120"] {
            let ptx = match std::panic::catch_unwind(|| crate::compile_kernels(arch)) {
                Ok(Ok(p)) => p.to_src(),
                Ok(Err(e)) => panic!("{arch}: {e}"),
                Err(_) => {
                    eprintln!("skipping: libnvrtc not loadable");
                    return;
                }
            };
            for k in [
                "fw_attention_qk8_64",
                "fw_attention_qk8_128",
                "fw_attention_pv8_64",
                "fw_attention_pv8_128",
                "fw_attn_kmean",
                "fw_attn_kmean2",
                "fw_attn_qk8_quant",
                "fw_attn_v8_max",
                "fw_attn_v8",
            ] {
                assert!(ptx.contains(&format!(".entry {k}(")), "{arch}: {k} missing");
            }
            // FP8 mma only where the hardware has it.
            assert_eq!(ptx.contains("e4m3.e4m3"), arch != "compute_80", "{arch}");
        }
    }
}
