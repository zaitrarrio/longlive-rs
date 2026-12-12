//! CUDA backend: cudarc (driver loaded at run time, so this builds on a
//! machine without CUDA), kernels compiled by NVRTC at start-up for the
//! device's own SM, GEMMs on cuBLAS in bf16 with f32 accumulation (tensor
//! cores on every RTX card since Turing… bf16 needs Ampere, sm_80+).
//!
//! Activations and weights are bf16; RoPE tables stay f32
//! ([`Backend::upload_table`]). The non-GEMM kernels are line-for-line twins
//! of the WGSL kernels that `longlive-model::check` verifies on every CI run;
//! run `longlive check --backend cuda` on a GPU before trusting a number.

#![allow(clippy::too_many_arguments)]

use cudarc::cublas::{CudaBlas, sys as blas_sys};
use cudarc::cublaslt::{result as lt_result, sys as lt_sys};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
    PushKernelArg,
};
use half::bf16;
use longlive_core::backend::{
    Act, Backend, Conv3dShape, ConvEpilogue, ConvShape, ModLayout, NormKind, PackShape,
    avg_down_pad, dup_up_dims,
};
use std::sync::Arc;

/// `kernels.cu`, then the 8-bit attention kernels (`attn8.cu`).
const KERNELS: &str = concat!(include_str!("kernels.cu"), include_str!("attn8.cu"));

mod attn8;

#[derive(Clone)]
pub struct CuBuf {
    s: Arc<CudaSlice<u16>>,
    len: usize,
    /// Stored as f32 (2 u16 words per element) — RoPE tables only.
    f32: bool,
}

/// VSA state: tile tables (u32), f32 pooled means / coarse output, u32 picks.
pub struct CuVsa {
    slot: CuBuf,
    bsz: CuBuf,
    pooled: CuBuf,
    coarse: CuBuf,
    sel: CuBuf,
    nb: usize,
    topk: usize,
    heads: usize,
    d: usize,
    seq: usize,
    scale: f32,
}

pub struct CuWeight {
    buf: CuBuf,
    rows: usize,
    cols: usize,
    /// Weight-only quantized: `buf` holds the codes (int8: 2 per word, int4:
    /// 4 per word), this table the f32 per-group scales (int8) or (scale,
    /// zero) pairs (int4), then the group. [`Backend::linear`] expands them
    /// into the shared bf16 scratch before the GEMM.
    quant: Option<(Quant, CuBuf, usize)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Quant {
    Q8,
    Q4,
    /// [`longlive_core::quant::Mxfp8`]: E4M3 codes (one per byte) and the
    /// E8M0 scales in cuBLASLt's `VEC32_UE8M0` swizzle.
    Mxfp8,
    /// [`longlive_core::quant::Nvfp4`]: E2M1 codes two per byte and E4M3
    /// scales; a W4A4 weight (`act4`) goes up in cuBLASLt's FP4 layout (even
    /// column low, `VEC16_UE4M3` scales), a W4A16 one as given.
    Nvfp4 {
        nv: NvParts,
        first_high: bool,
        act4: bool,
    },
}

/// An NVFP4 weight's tensor scales: `(first row, alpha)` per part (one part
/// unless a fused matrix keeps one per `nn.Linear`, at most four), and the
/// activation recipe (`Fp4Recipe::id`).
#[derive(Clone, Copy, PartialEq)]
struct NvParts {
    parts_buf: [(usize, f32); 4],
    count: usize,
    recipe: u32,
}

impl NvParts {
    fn new(q: &longlive_core::quant::Nvfp4) -> Self {
        let p = q.alpha_parts();
        assert!(
            p.len() <= 4,
            "an NVFP4 weight of {} parts (at most 4)",
            p.len()
        );
        let mut parts_buf = [(0, 0.0); 4];
        for (j, &(s, _, a)) in p.iter().enumerate() {
            parts_buf[j] = (s, a);
        }
        Self {
            parts_buf,
            count: p.len(),
            recipe: q.recipe.id(),
        }
    }

    fn parts(&self) -> &[(usize, f32)] {
        &self.parts_buf[..self.count]
    }
}

pub struct Cuda {
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    /// cuBLASLt with the bias / GELU epilogue fused into the GEMM; `None`
    /// when unavailable or `LONGLIVE_CUDA_NO_LT=1` (then GEMM + `fw_bias_act`).
    lt: Option<Lt>,
    #[allow(dead_code)]
    module: Arc<CudaModule>,
    f: Kernels,
    /// The 8-bit attention kernels and their scratch ([`attn8`]).
    a8: attn8::A8Kernels,
    name: String,
    /// Compute capability major ≥ 8: bf16 mma.sync is available.
    ampere: bool,
    /// bf16 scratch for the int8 weight being multiplied (grown on demand;
    /// one stream, so consecutive GEMMs reuse it safely).
    q8_scratch: std::sync::Mutex<Option<CuBuf>>,
    /// Pinned staging for small uploads and writes (no stream sync each).
    ring: UploadRing,
    /// The im2col column block of the conv GEMM path (grown on demand).
    conv_scratch: std::sync::Mutex<Option<CuBuf>>,
    /// MXFP8 W8A8 per call: (activation codes, swizzled scales, the
    /// emulation's rounded activations).
    mx_scratch: std::sync::Mutex<Option<(CuBuf, CuBuf, CuBuf)>>,
    /// NVFP4 W4A4 per call: (state: maximum / alpha / beta, codes, scales,
    /// the emulation's rounded activations).
    nv_scratch: std::sync::Mutex<Option<(CuBuf, CuBuf, CuBuf, CuBuf)>>,
    /// The 4-bit K/V cache's per-call maximum (one word, `fw_kv4_amax`).
    kv4_state: std::sync::Mutex<Option<CuBuf>>,
    /// Compute capability major; block-scaled FP8 / FP4 GEMMs need 10+.
    sm_major: u32,
    /// `LONGLIVE_CUDA_NO_FP8=1`: emulate MXFP8 / NVFP4 in bf16 even on sm_100+.
    no_fp8: bool,
    /// `LONGLIVE_CUDA_LT_NTH=i`: use cuBLASLt's i-th heuristic candidate for
    /// the block-scaled GEMMs instead of timing them.
    lt_nth: Option<usize>,
    /// MXFP8 GEMMs may run as `mx_split` GEMMs over row slices of the weight
    /// (`LONGLIVE_CUDA_MX_SPLIT=p`, default 2): h3-rs measured cuBLASLt's FP8
    /// kernels running some large shapes at half speed whole. The slices
    /// round like the whole GEMM, so the choice is speed only.
    mx_split: usize,
    /// `LONGLIVE_CUDA_MX_SPLIT_MIN=n`: split every shape with `n ≥` this
    /// instead of timing whole against split on the first call.
    mx_split_min: Option<usize>,
    /// (n, k, rows) → parts, decided on a shape's first call.
    mx_choice: std::sync::Mutex<std::collections::HashMap<(usize, usize, usize), usize>>,
    /// `LONGLIVE_CUDA_SCALAR_CONV=1`: the pre-tensor-core conv, for A/B.
    scalar_conv: bool,
    /// `LONGLIVE_CUDA_ATTN_VARIANT` = 0 | 1 | 2: which MMA attention kernels
    /// run (see `attn_mma_v` in kernels.cu). Default 2 on sm_120+ (measured
    /// and checked on an RTX PRO 6000: 3% faster VSA fine), 0 elsewhere until
    /// a run checks it there.
    attn_variant: usize,
    /// `LONGLIVE_PROFILE=1`: seconds and calls per kernel / GEMM shape. Each
    /// timed op synchronises the stream before and after (≈10 µs each), so a
    /// profiled run is a little slower than a plain one.
    prof: Option<std::sync::Mutex<Prof>>,
    /// Frame-major conv3d (and the upsampling conv2d) through chunked im2col
    /// + cuBLAS where the shape suits it (off: `LONGLIVE_CUDA_CONV=mma`).
    conv_gemm: bool,
    /// Column-buffer elements per im2col chunk (`LONGLIVE_CUDA_CONV_CHUNK_MB`,
    /// default 512, ltx-rs's default).
    conv_chunk_elems: usize,
}

/// `LONGLIVE_PROFILE=1`'s tables: (seconds, calls) per tag, one table per
/// phase ([`Backend::profile_phase`]) in first-use order.
#[derive(Default)]
struct Prof {
    phase: String,
    phases: Vec<(String, ProfTable)>,
}

/// (seconds, calls) per tag.
type ProfTable = std::collections::HashMap<String, (f64, usize)>;

impl Prof {
    fn cur(&mut self) -> &mut ProfTable {
        let i = match self.phases.iter().position(|(p, _)| *p == self.phase) {
            Some(i) => i,
            None => {
                self.phases.push((self.phase.clone(), Default::default()));
                self.phases.len() - 1
            }
        };
        &mut self.phases[i].1
    }
}

struct Kernels {
    bias_act: CudaFunction,
    norm: CudaFunction,
    head_split: CudaFunction,
    attention: CudaFunction,
    attention_mma: CudaFunction,
    attention_mma_v: [CudaFunction; 2],
    vsa_pool: CudaFunction,
    vsa_coarse: CudaFunction,
    vsa_fine: CudaFunction,
    vsa_fine_mma: CudaFunction,
    vsa_fine_mma_v: [CudaFunction; 2],
    gate_residual: CudaFunction,
    dmd_step: CudaFunction,
    lincomb: CudaFunction,
    tanh_clamp: CudaFunction,
    rope_heads: CudaFunction,
    kv_ema: CudaFunction,
    pack_rgba8: CudaFunction,
    unpack_rgba8: CudaFunction,
    patch: CudaFunction,
    conv2d: CudaFunction,
    conv2d_mma: CudaFunction,
    dequant_q8: CudaFunction,
    dequant_q4: CudaFunction,
    conv3d: CudaFunction,
    conv3d_mma: CudaFunction,
    im2col_fm: CudaFunction,
    conv_epilogue_fm: CudaFunction,
    channel_norm: CudaFunction,
    avg_down3d: CudaFunction,
    dup_up3d: CudaFunction,
    attn_wide: CudaFunction,
    // MXFP8 / NVFP4
    mx_quant: CudaFunction,
    mx_quant8: CudaFunction,
    dequant_mxfp8: CudaFunction,
    dequant_nvfp4: CudaFunction,
    nv_prep: CudaFunction,
    nv_amax: CudaFunction,
    nv_quant: CudaFunction,
    kv4_amax: CudaFunction,
    kv4_store: CudaFunction,
    kv4_load: CudaFunction,
    kv_tri_scores: CudaFunction,
    kv_gather: CudaFunction,
}

#[derive(Debug)]
pub struct CudaError(pub String);
impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for CudaError {}

fn err(e: impl std::fmt::Debug) -> CudaError {
    CudaError(format!("{e:?}"))
}

/// Compile the kernels to PTX for `arch` (e.g. `compute_89`). Needs only
/// libnvrtc, not a GPU — CI uses this to keep `kernels.cu` compiling.
pub fn compile_kernels(arch: &'static str) -> Result<cudarc::nvrtc::Ptx, CudaError> {
    cudarc::nvrtc::compile_ptx_with_opts(
        KERNELS,
        cudarc::nvrtc::CompileOptions {
            arch: Some(arch),
            options: vec!["--std=c++17".into()],
            ..Default::default()
        },
    )
    .map_err(err)
}

/// Compile the kernels to a CUBIN for the real architecture `sm` (e.g.
/// `sm_120`). The driver loads SASS as is; PTX from a newer NVRTC than the
/// driver (a CUDA 13.4 NVRTC on a CUDA 13.2 driver, R595) is refused with
/// `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`, a CUBIN is not (CUDA's minor-version
/// compatibility covers SASS, not the PTX JIT). Needs only libnvrtc.
pub fn compile_kernels_cubin(sm: &str) -> Result<cudarc::nvrtc::Ptx, CudaError> {
    use cudarc::nvrtc::{result, sys};
    let src = std::ffi::CString::new(KERNELS).map_err(err)?;
    let prog = result::create_program(&src, None).map_err(err)?;
    let opts = [
        format!("--gpu-architecture={sm}"),
        "--std=c++17".to_string(),
    ];
    // SAFETY: `prog` comes from `create_program` and is destroyed once below.
    let out = unsafe {
        let r = result::compile_program(prog, &opts).map_err(|e| {
            let log = result::get_program_log(prog)
                .map(|l| {
                    std::ffi::CStr::from_ptr(l.as_ptr())
                        .to_string_lossy()
                        .into_owned()
                })
                .unwrap_or_default();
            CudaError(format!("nvrtc {sm}: {e:?}: {log}"))
        });
        let r = r.and_then(|()| {
            let mut n = 0usize;
            sys::nvrtcGetCUBINSize(prog, &mut n).result().map_err(err)?;
            if n == 0 {
                return Err(CudaError(format!("nvrtc {sm}: empty cubin")));
            }
            let mut bin = vec![0u8; n];
            sys::nvrtcGetCUBIN(prog, bin.as_mut_ptr() as *mut _)
                .result()
                .map_err(err)?;
            Ok(cudarc::nvrtc::Ptx::from_binary(bin))
        });
        let _ = result::destroy_program(prog);
        r
    };
    out
}

/// One cached cuBLASLt plan per (n, k, rows, epilogue).
struct LtPlan {
    desc: lt_sys::cublasLtMatmulDesc_t,
    a: lt_sys::cublasLtMatrixLayout_t,
    b: lt_sys::cublasLtMatrixLayout_t,
    c: lt_sys::cublasLtMatrixLayout_t,
    algo: lt_sys::cublasLtMatmulAlgo_t,
    /// The heuristic's candidates (block-scaled plans): the first use of the
    /// shape times each once and keeps the fastest in `algo`.
    candidates: Vec<lt_sys::cublasLtMatmulAlgo_t>,
    tuned: bool,
}

/// (n, k, rows, epilogue) → plan, `None` when cuBLASLt declined the shape.
type PlanCache = std::collections::HashMap<(usize, usize, usize, u8), Option<LtPlan>>;
/// MXFP8 plans: (n, k, rows, ldc, epilogue 0 none / 1 bias / 2 bias + tanh-GELU).
type MxPlanCache = std::collections::HashMap<(usize, usize, usize, usize, u8), Option<LtPlan>>;

struct Lt {
    handle: lt_sys::cublasLtHandle_t,
    workspace: CudaSlice<u8>,
    plans: std::sync::Mutex<PlanCache>,
    mx_plans: std::sync::Mutex<MxPlanCache>,
    /// NVFP4 W4A4 plans by `(n, k, rows, ldc, epi)` (a fused matrix's parts
    /// write their columns of y).
    fp4_plans: std::sync::Mutex<MxPlanCache>,
}

// SAFETY: the handles are only used from the thread that owns the backend,
// on its one stream; the Mutex serialises the plan cache.
unsafe impl Send for Lt {}
unsafe impl Sync for Lt {}

const LT_WORKSPACE: usize = 32 << 20;

impl Lt {
    fn new(stream: &Arc<CudaStream>) -> Result<Self, CudaError> {
        let handle = lt_result::create_handle().map_err(err)?;
        let workspace = stream.alloc_zeros::<u8>(LT_WORKSPACE).map_err(err)?;
        Ok(Self {
            handle,
            workspace,
            plans: Default::default(),
            mx_plans: Default::default(),
            fp4_plans: Default::default(),
        })
    }

    /// Column-major yᵀ[n, rows] = Wᵀ… as in the cuBLAS path: A = W (op T,
    /// stored k × n), B = x (k × rows), C = D = y (n × rows), all bf16, f32
    /// accumulate. `epi` 0 = bias, 1 = GELU(·+bias). `None` = not supported.
    fn plan(&self, n: usize, k: usize, rows: usize, epi: u8) -> Option<LtPlan> {
        use lt_sys::cudaDataType_t::{CUDA_R_16BF, CUDA_R_32F};
        let a = lt_result::create_matrix_layout(CUDA_R_16BF, k as u64, n as u64, k as i64).ok()?;
        let b =
            lt_result::create_matrix_layout(CUDA_R_16BF, k as u64, rows as u64, k as i64).ok()?;
        let c =
            lt_result::create_matrix_layout(CUDA_R_16BF, n as u64, rows as u64, n as i64).ok()?;
        let desc = lt_result::create_matmul_desc(
            lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        )
        .ok()?;
        let t: i32 = 1;
        let epilogue = if epi == 1 {
            lt_sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU_BIAS
        } else {
            lt_sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS
        };
        let pref = lt_result::create_matmul_pref().ok()?;
        let ws = LT_WORKSPACE as u64;
        // SAFETY: freshly created descriptors; attribute buffers outlive the calls.
        unsafe {
            lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                (&t) as *const i32 as *const _,
                4,
            )
            .ok()?;
            lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                (&epilogue) as *const _ as *const _,
                std::mem::size_of::<lt_sys::cublasLtEpilogue_t>(),
            )
            .ok()?;
            lt_result::set_matmul_pref_attribute(
                pref,
                lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&ws) as *const u64 as *const _,
                8,
            )
            .ok()?;
            // A placeholder bias pointer for the heuristic; set per call.
            let dummy: u64 = self.workspace_ptr();
            lt_result::set_matmul_desc_attribute(
                desc,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                (&dummy) as *const u64 as *const _,
                8,
            )
            .ok()?;
            let h = lt_result::get_matmul_algo_heuristic(self.handle, desc, a, b, c, c, pref);
            let _ = lt_result::destroy_matmul_pref(pref);
            Some(LtPlan {
                desc,
                a,
                b,
                c,
                algo: h.ok()?.algo,
                candidates: Vec::new(),
                tuned: true,
            })
        }
    }

    /// The block-scaled twin of [`Lt::plan`] for MXFP8 (`fp4` false: E4M3
    /// operands, one E8M0 scale per 32 of K, `VEC32_UE8M0`) and NVFP4 W4A4
    /// (`fp4` true: E2M1 operands two per byte, one E4M3 scale per 16 of K,
    /// `VEC16_UE4M3`, alpha / beta as device pointers since the activations'
    /// tensor scale is computed on the device). A = weight codes (`k × n`, op
    /// T), B = activation codes (`k × rows`), C = D = y (bf16, `n × rows`,
    /// leading dimension `ldc`). `epi` 0 = none, 1 = bias, 2 = bias +
    /// tanh-GELU. `None` when cuBLASLt has no kernel (pre-Blackwell, or a
    /// shape it declines).
    fn plan_block(
        &self,
        fp4: bool,
        n: usize,
        k: usize,
        rows: usize,
        ldc: usize,
        epi: u8,
    ) -> Option<LtPlan> {
        use lt_sys::cudaDataType_t::{CUDA_R_4F_E2M1, CUDA_R_8F_E4M3, CUDA_R_16BF, CUDA_R_32F};
        let ty = if fp4 { CUDA_R_4F_E2M1 } else { CUDA_R_8F_E4M3 };
        let a = lt_result::create_matrix_layout(ty, k as u64, n as u64, k as i64).ok()?;
        let b = lt_result::create_matrix_layout(ty, k as u64, rows as u64, k as i64).ok()?;
        let c =
            lt_result::create_matrix_layout(CUDA_R_16BF, n as u64, rows as u64, ldc as i64).ok()?;
        let desc = lt_result::create_matmul_desc(
            lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        )
        .ok()?;
        let t: i32 = 1;
        let epilogue = match epi {
            0 => lt_sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_DEFAULT,
            1 => lt_sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS,
            _ => lt_sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU_BIAS,
        };
        let mode = if fp4 {
            lt_sys::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
        } else {
            lt_sys::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0
        };
        let bias_ty = CUDA_R_16BF;
        let pref = lt_result::create_matmul_pref().ok()?;
        let ws = LT_WORKSPACE as u64;
        use lt_sys::cublasLtMatmulDescAttributes_t as A;
        // SAFETY: freshly created descriptors; attribute buffers outlive the calls.
        unsafe {
            let set = |attr: A, p: *const std::ffi::c_void, sz: usize| {
                lt_result::set_matmul_desc_attribute(desc, attr, p, sz).ok()
            };
            set(
                A::CUBLASLT_MATMUL_DESC_TRANSA,
                (&t) as *const i32 as *const _,
                4,
            )?;
            if fp4 {
                let pm = lt_sys::cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_DEVICE;
                set(
                    A::CUBLASLT_MATMUL_DESC_POINTER_MODE,
                    (&pm) as *const _ as *const _,
                    std::mem::size_of_val(&pm),
                )?;
            }
            set(
                A::CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                (&mode) as *const _ as *const _,
                std::mem::size_of_val(&mode),
            )?;
            set(
                A::CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                (&mode) as *const _ as *const _,
                std::mem::size_of_val(&mode),
            )?;
            let dummy: u64 = self.workspace_ptr();
            set(
                A::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                (&dummy) as *const u64 as *const _,
                8,
            )?;
            set(
                A::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                (&dummy) as *const u64 as *const _,
                8,
            )?;
            if epi > 0 {
                set(
                    A::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    (&epilogue) as *const _ as *const _,
                    std::mem::size_of_val(&epilogue),
                )?;
                set(
                    A::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                    (&bias_ty) as *const _ as *const _,
                    std::mem::size_of_val(&bias_ty),
                )?;
                set(
                    A::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    (&dummy) as *const u64 as *const _,
                    8,
                )?;
            }
            lt_result::set_matmul_pref_attribute(
                pref,
                lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&ws) as *const u64 as *const _,
                8,
            )
            .ok()?;
            // Up to 8 candidates; the first call on the shape times them.
            let mut hs: Vec<lt_sys::cublasLtMatmulHeuristicResult_t> = vec![std::mem::zeroed(); 8];
            let mut found: i32 = 0;
            let st = lt_sys::cublasLtMatmulAlgoGetHeuristic(
                self.handle,
                desc,
                a,
                b,
                c,
                c,
                pref,
                8,
                hs.as_mut_ptr(),
                &mut found,
            );
            let _ = lt_result::destroy_matmul_pref(pref);
            if st != lt_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS || found <= 0 {
                return None;
            }
            hs.truncate(found as usize);
            let candidates: Vec<_> = hs.iter().map(|h| h.algo).collect();
            Some(LtPlan {
                desc,
                a,
                b,
                c,
                algo: candidates[0],
                tuned: candidates.len() == 1,
                candidates,
            })
        }
    }

    fn workspace_ptr(&self) -> u64 {
        // The workspace lives as long as `self`; no stream ordering is needed
        // for a pointer value.
        let (p, _sync) = self.workspace.device_ptr(self.workspace.stream());
        p
    }
}

enum Arg {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

impl Cuda {
    pub fn new(ordinal: usize) -> Result<Self, CudaError> {
        let ctx = CudaContext::new(ordinal).map_err(err)?;
        let (maj, min) = ctx.compute_capability().map_err(err)?;
        // SASS for this card first (no driver JIT, so a newer NVRTC than the
        // driver works); PTX when NVRTC cannot target the card's `sm_XX` or
        // `LONGLIVE_CUDA_PTX=1` asks for it.
        let force_ptx = std::env::var("LONGLIVE_CUDA_PTX").is_ok_and(|v| v == "1");
        let cubin = if force_ptx {
            None
        } else {
            compile_kernels_cubin(&format!("sm_{maj}{min}"))
                .inspect_err(|e| {
                    eprintln!("longlive-cuda: no cubin for sm_{maj}{min} ({e}); loading PTX")
                })
                .ok()
        };
        let module = match cubin {
            Some(bin) => ctx.load_module(bin).map_err(err)?,
            None => {
                let arch: &'static str = Box::leak(format!("compute_{maj}{min}").into_boxed_str());
                ctx.load_module(compile_kernels(arch)?).map_err(err)?
            }
        };
        let get = |n: &str| module.load_function(n).map_err(err);
        let f = Kernels {
            bias_act: get("fw_bias_act")?,
            norm: get("fw_norm")?,
            head_split: get("fw_head_split")?,
            attention: get("fw_attention")?,
            attention_mma: get("fw_attention_mma")?,
            attention_mma_v: [get("fw_attention_mma_v1")?, get("fw_attention_mma_v2")?],
            vsa_pool: get("fw_vsa_pool")?,
            vsa_coarse: get("fw_vsa_coarse")?,
            vsa_fine: get("fw_vsa_fine")?,
            vsa_fine_mma: get("fw_vsa_fine_mma")?,
            vsa_fine_mma_v: [get("fw_vsa_fine_mma_v1")?, get("fw_vsa_fine_mma_v2")?],
            gate_residual: get("fw_gate_residual")?,
            dmd_step: get("fw_dmd_step")?,
            lincomb: get("fw_lincomb")?,
            tanh_clamp: get("fw_tanh_clamp")?,
            rope_heads: get("fw_rope_heads")?,
            kv_ema: get("fw_kv_ema")?,
            pack_rgba8: get("fw_pack_rgba8")?,
            unpack_rgba8: get("fw_unpack_rgba8")?,
            patch: get("fw_patch")?,
            conv2d: get("fw_conv2d")?,
            conv2d_mma: get("fw_conv2d_mma")?,
            dequant_q8: get("fw_dequant_q8")?,
            dequant_q4: get("fw_dequant_q4")?,
            conv3d: get("fw_conv3d")?,
            conv3d_mma: get("fw_conv3d_mma")?,
            im2col_fm: get("fw_im2col_fm")?,
            conv_epilogue_fm: get("fw_conv_epilogue_fm")?,
            channel_norm: get("fw_channel_norm")?,
            avg_down3d: get("fw_avg_down3d")?,
            dup_up3d: get("fw_dup_up3d")?,
            attn_wide: get("fw_attn_wide")?,
            mx_quant: get("fw_mx_quant")?,
            mx_quant8: get("fw_mx_quant8")?,
            dequant_mxfp8: get("fw_dequant_mxfp8")?,
            dequant_nvfp4: get("fw_dequant_nvfp4")?,
            nv_prep: get("fw_nv_prep")?,
            nv_amax: get("fw_nv_amax")?,
            nv_quant: get("fw_nv_quant")?,
            kv4_amax: get("fw_kv4_amax")?,
            kv4_store: get("fw_kv4_store")?,
            kv4_load: get("fw_kv4_load")?,
            kv_tri_scores: get("fw_kv_tri_scores")?,
            kv_gather: get("fw_kv_gather")?,
        };
        let a8 = attn8::A8Kernels::load(&module, maj, min)?;
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream.clone()).map_err(err)?;
        let lt = if std::env::var("LONGLIVE_CUDA_NO_LT").is_ok_and(|v| v == "1") {
            None
        } else {
            Lt::new(&stream).ok()
        };
        let name = format!("cuda {} (sm_{maj}{min})", ctx.name().unwrap_or_default());
        Ok(Self {
            ctx,
            stream,
            blas,
            lt,
            module,
            f,
            a8,
            name,
            ampere: maj >= 8,
            q8_scratch: std::sync::Mutex::new(None),
            ring: UploadRing::new(),
            conv_scratch: std::sync::Mutex::new(None),
            mx_scratch: std::sync::Mutex::new(None),
            nv_scratch: std::sync::Mutex::new(None),
            kv4_state: std::sync::Mutex::new(None),
            sm_major: maj as u32,
            no_fp8: std::env::var("LONGLIVE_CUDA_NO_FP8").is_ok_and(|v| v == "1"),
            lt_nth: std::env::var("LONGLIVE_CUDA_LT_NTH")
                .ok()
                .and_then(|v| v.parse().ok()),
            mx_split: std::env::var("LONGLIVE_CUDA_MX_SPLIT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2)
                .max(1),
            mx_split_min: std::env::var("LONGLIVE_CUDA_MX_SPLIT_MIN")
                .ok()
                .and_then(|v| v.parse().ok()),
            mx_choice: std::sync::Mutex::new(std::collections::HashMap::new()),
            scalar_conv: std::env::var("LONGLIVE_CUDA_SCALAR_CONV").is_ok_and(|v| v == "1"),
            attn_variant: std::env::var("LONGLIVE_CUDA_ATTN_VARIANT")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|v| *v <= 2)
                .unwrap_or(if maj >= 12 { 2 } else { 0 }),
            prof: std::env::var("LONGLIVE_PROFILE")
                .is_ok_and(|v| v == "1")
                .then(Default::default),
            conv_gemm: std::env::var("LONGLIVE_CUDA_CONV").map_or(true, |v| v != "mma"),
            conv_chunk_elems: std::env::var("LONGLIVE_CUDA_CONV_CHUNK_MB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(512)
                .max(1)
                << 19,
        })
    }

    fn ptr(&self, b: &CuBuf) -> u64 {
        let (p, _sync) = b.s.device_ptr(&self.stream);
        p
    }

    fn opt(&self, b: Option<&CuBuf>) -> u64 {
        b.map_or(0, |b| self.ptr(b))
    }

    fn launch(
        &self,
        f: &CudaFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[Arg],
    ) {
        let mut lb = self.stream.launch_builder(f);
        for a in args {
            match a {
                Arg::P(v) => lb.arg(v),
                Arg::I(v) => lb.arg(v),
                Arg::L(v) => lb.arg(v),
                Arg::F(v) => lb.arg(v),
            };
        }
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: block,
            shared_mem_bytes: 0,
        };
        // SAFETY: every kernel's parameter list is matched by the `args`
        // built next to its launch, and every pointer is a live allocation of
        // at least the extent the kernel indexes (lengths asserted by callers).
        self.timed(
            || self.kernel_name(f).to_string(),
            || unsafe { lb.launch(cfg) }.expect("kernel launch"),
        );
    }

    /// Run `op`; with profiling on, wall time between stream syncs under `tag`.
    fn timed<R>(&self, tag: impl FnOnce() -> String, op: impl FnOnce() -> R) -> R {
        let Some(prof) = &self.prof else {
            return op();
        };
        self.stream.synchronize().expect("sync");
        let t = std::time::Instant::now();
        let r = op();
        self.stream.synchronize().expect("sync");
        let dt = t.elapsed().as_secs_f64();
        let mut m = prof.lock().unwrap();
        let e = m.cur().entry(tag()).or_default();
        e.0 += dt;
        e.1 += 1;
        r
    }

    fn kernel_name(&self, f: &CudaFunction) -> &'static str {
        let k = &self.f;
        let all: [(&CudaFunction, &'static str); 44] = [
            (&k.mx_quant, "mxfp8 quant (act)"),
            (&k.mx_quant8, "mxfp8 quant (act, ×8)"),
            (&k.dequant_mxfp8, "dequant mxfp8"),
            (&k.dequant_nvfp4, "dequant nvfp4"),
            (&k.nv_prep, "nvfp4 prep"),
            (&k.nv_amax, "nvfp4 amax (act)"),
            (&k.nv_quant, "nvfp4 quant (act)"),
            (&k.kv4_amax, "kv4 amax"),
            (&k.kv4_store, "kv4 store"),
            (&k.kv4_load, "kv4 load"),
            (&k.kv_tri_scores, "kv tri scores"),
            (&k.kv_gather, "kv gather"),
            (&k.attention_mma_v[0], "attention (mma v1)"),
            (&k.attention_mma_v[1], "attention (mma v2)"),
            (&k.vsa_fine_mma_v[0], "vsa fine (mma v1)"),
            (&k.vsa_fine_mma_v[1], "vsa fine (mma v2)"),
            (&k.bias_act, "bias_act"),
            (&k.norm, "norm"),
            (&k.head_split, "head_split (qk-norm + rope)"),
            (&k.attention, "attention (scalar)"),
            (&k.attention_mma, "attention (mma)"),
            (&k.vsa_pool, "vsa pool"),
            (&k.vsa_coarse, "vsa coarse + top-k"),
            (&k.vsa_fine, "vsa fine (scalar)"),
            (&k.vsa_fine_mma, "vsa fine (mma)"),
            (&k.gate_residual, "gate_residual"),
            (&k.dmd_step, "dmd_step"),
            (&k.tanh_clamp, "tanh_clamp"),
            (&k.rope_heads, "rope_heads"),
            (&k.kv_ema, "kv_ema"),
            (&k.patch, "patchify"),
            (&k.conv2d, "conv2d (scalar)"),
            (&k.conv2d_mma, "conv2d (mma)"),
            (&k.dequant_q8, "dequant int8"),
            (&k.dequant_q4, "dequant int4"),
            (&k.bias_act, "bias_act"),
            (&k.conv3d, "conv3d (scalar)"),
            (&k.conv3d_mma, "conv3d (mma)"),
            (&k.im2col_fm, "conv im2col (frame-major)"),
            (&k.conv_epilogue_fm, "conv bias / epilogue"),
            (&k.channel_norm, "channel_norm"),
            (&k.avg_down3d, "avg_down3d"),
            (&k.dup_up3d, "dup_up3d"),
            (&k.attn_wide, "attention (wide heads)"),
        ];
        all.iter()
            .find(|(g, _)| std::ptr::eq(*g, f))
            .map_or("kernel", |(_, n)| n)
    }

    fn elems(n: usize) -> (u32, u32, u32) {
        ((n.div_ceil(256)) as u32, 1, 1)
    }
}

impl Cuda {
    /// `(free, total)` device memory in bytes.
    pub fn mem_info(&self) -> Option<(usize, usize)> {
        self.ctx.mem_get_info().ok()
    }

    /// 32-bit words (u32 tables or f32 scratch), via the f32 table path.
    /// A buffer of `data` (u16 words; `len` elements of the buffer's kind),
    /// uploaded through the ring.
    fn upload_u16(&self, data: &[u16], f32: bool, len: usize) -> CuBuf {
        let n = data.len().max(1);
        // SAFETY: fully overwritten below (or a one-word pad nothing reads).
        let s = unsafe { self.stream.alloc::<u16>(n) }.expect("cuda alloc");
        let buf = CuBuf {
            s: Arc::new(s),
            len,
            f32,
        };
        self.htod_u16(self.ptr(&buf), data);
        buf
    }

    fn htod_u16(&self, dst: u64, data: &[u16]) {
        // SAFETY: `u16` reinterpreted as its bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
        self.ring.htod(&self.ctx, &self.stream, dst, bytes);
    }

    fn words(&self, bits: &[u32]) -> CuBuf {
        let v: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
        Backend::upload_table(self, if v.is_empty() { &[0.0][..] } else { &v })
    }
}

/// A frame-major convolution for [`Cuda::conv_gemm_fm`]: `frames × [cin_a
/// (+ cin_b), h, w]` read through a nearest ×`up` upsample, kernel / stride /
/// leading padding per (t, h, w) axis, output `[ot, cout, oh, ow]`.
struct FmConv {
    cin_a: usize,
    cin_b: usize,
    cout: usize,
    t: usize,
    h: usize,
    w: usize,
    up: usize,
    k: (usize, usize, usize),
    stride: (usize, usize, usize),
    pad: (usize, usize, usize),
    out: (usize, usize, usize),
}

impl FmConv {
    fn k_len(&self) -> usize {
        (self.cin_a + self.cin_b) * self.k.0 * self.k.1 * self.k.2
    }
    fn voxels(&self) -> usize {
        self.out.0 * self.out.1 * self.out.2
    }
    /// ltx-rs's gate for im2col + cuBLAS: wide inputs (cin ≥ 64), a
    /// reduction whose rows are 16-byte multiples, grid-sized k, and enough
    /// output voxels to fill a GEMM (1024: a Wan 2.2 decode's latent-sized
    /// stage is 3520 voxels a frame, under ltx's 4096).
    fn suits_gemm(&self) -> bool {
        let kk = self.k_len();
        self.cin_a + self.cin_b >= 64
            && kk.is_multiple_of(8)
            && kk <= 65535
            && self.voxels() >= 1024
    }
}

impl Cuda {
    /// `out[f, co, p] = epilogue(Σ_k W[co, k]·col_f[k, p] + bias[co])` for a
    /// frame-major conv (ltx-rs's im2col + cuBLAS path, `fw_conv3d_mma`
    /// measured ~40 TFLOP/s there). The column block is built a chunk at a
    /// time (`conv_chunk_elems`): whole output frames, `nf` of them per
    /// strided-batched GEMM (A = the frames' columns, B = W with stride 0,
    /// C = `out` frame f with stride `cout · plane`), or, when one frame's
    /// columns exceed the chunk, pixel ranges of one frame per GEMM (ldc =
    /// plane). Column rows are padded to a multiple of 8 (16-byte stores).
    /// A 1×1×1 conv reads its input as the column block. Then one bias /
    /// epilogue pass in place (the GEMM's bf16 output is rounded once more
    /// there, as in ltx-rs).
    #[allow(clippy::too_many_arguments)]
    fn conv_gemm_fm(
        &self,
        tag: &str,
        a: &CuBuf,
        b: Option<&CuBuf>,
        g: &FmConv,
        w: &CuWeight,
        bias: Option<&CuBuf>,
        epc: i32,
        res: Option<&CuBuf>,
        out: &CuBuf,
    ) {
        let (ot, oh, ow) = g.out;
        let plane = oh * ow;
        let (cin, cout, kk) = (g.cin_a + g.cin_b, g.cout, g.k_len());
        let op = self.ptr(out);
        if epc == 2 || epc == 4 {
            // The GEMM writes `out` before the epilogue reads the residual.
            assert!(
                res.is_some_and(|r| self.ptr(r) != op),
                "conv residual must not alias the output"
            );
        }
        let wp = self.ptr(&w.buf);
        let (alpha, beta) = (1.0f32, 0.0f32);
        // C (column-major plane × cout per frame, ld plane) = A (mc × kk,
        // ld lda) · W (kk × cout, ld kk): C[p, co] lands at out[f][co][p].
        let gemm =
            |ap: u64, lda: usize, stride_a: usize, f0: usize, nf: usize, p0: usize, mc: usize| {
                let cp = op + 2 * (f0 * cout * plane + p0) as u64;
                // SAFETY: the column block / input holds nf frames of kk rows of
                // lda ≥ mc elements, W is cout × kk, out holds ot frames of cout
                // × plane; alpha / beta outlive the call.
                self.timed(
                    || format!("gemm {tag} cin={cin} cout={cout} k={kk}"),
                    || unsafe {
                        cudarc::cublas::result::gemm_strided_batched_ex(
                            *self.blas.handle(),
                            blas_sys::cublasOperation_t::CUBLAS_OP_N,
                            blas_sys::cublasOperation_t::CUBLAS_OP_N,
                            mc as i32,
                            cout as i32,
                            kk as i32,
                            (&alpha) as *const f32 as *const _,
                            ap as *const _,
                            blas_sys::cudaDataType_t::CUDA_R_16BF,
                            lda as i32,
                            stride_a as i64,
                            wp as *const _,
                            blas_sys::cudaDataType_t::CUDA_R_16BF,
                            kk as i32,
                            0,
                            (&beta) as *const f32 as *const _,
                            cp as *mut _,
                            blas_sys::cudaDataType_t::CUDA_R_16BF,
                            plane as i32,
                            (cout * plane) as i64,
                            nf as i32,
                            blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                        )
                        .expect("cublas conv gemm");
                    },
                );
                self.count_flops(nf * mc, cout, kk);
            };
        let pointwise = g.k == (1, 1, 1)
            && g.stride == (1, 1, 1)
            && g.pad == (0, 0, 0)
            && g.up == 1
            && g.cin_b == 0;
        if pointwise {
            // The input frames are already [cin][plane] column blocks.
            for f0 in (0..ot).step_by(65535) {
                let nf = (ot - f0).min(65535);
                gemm(
                    self.ptr(a) + 2 * (f0 * cin * plane) as u64,
                    plane,
                    cin * plane,
                    f0,
                    nf,
                    0,
                    plane,
                );
            }
        } else {
            let whole = plane.next_multiple_of(8);
            let chunk = self.conv_chunk_elems;
            // (pixels per chunk, column row stride, frames per chunk)
            let (mc_max, ld, nf_max) = if kk * whole <= chunk {
                (plane, whole, (chunk / (kk * whole)).clamp(1, ot.min(65535)))
            } else {
                let mc = ((chunk / kk) / 8 * 8).max(256).min(whole);
                (mc.min(plane), mc, 1)
            };
            let need = kk * ld * nf_max;
            let mut scratch = self.conv_scratch.lock().unwrap();
            if scratch.as_ref().is_none_or(|c| c.len < need) {
                *scratch = None;
                *scratch = Some(self.alloc(need));
            }
            let col = self.ptr(scratch.as_ref().unwrap());
            let (ap, bp) = (self.ptr(a), self.opt(b));
            let mut f0 = 0;
            while f0 < ot {
                let nf = nf_max.min(ot - f0);
                let mut p0 = 0;
                while p0 < plane {
                    let mc = mc_max.min(plane - p0);
                    self.launch(
                        &self.f.im2col_fm,
                        (mc.div_ceil(8 * 256).min(1024) as u32, kk as u32, nf as u32),
                        (256, 1, 1),
                        &[
                            Arg::P(ap),
                            Arg::P(bp),
                            Arg::P(col),
                            Arg::I(mc as i32),
                            Arg::I(ld as i32),
                            Arg::L((kk * ld) as i64),
                            Arg::I(p0 as i32),
                            Arg::I(f0 as i32),
                            Arg::I(g.cin_a as i32),
                            Arg::I(g.cin_b as i32),
                            Arg::I(g.t as i32),
                            Arg::I(g.h as i32),
                            Arg::I(g.w as i32),
                            Arg::I(g.up as i32),
                            Arg::I(g.k.0 as i32),
                            Arg::I(g.k.1 as i32),
                            Arg::I(g.k.2 as i32),
                            Arg::I(g.stride.0 as i32),
                            Arg::I(g.stride.1 as i32),
                            Arg::I(g.stride.2 as i32),
                            Arg::I(g.pad.0 as i32),
                            Arg::I(g.pad.1 as i32),
                            Arg::I(g.pad.2 as i32),
                            Arg::I(oh as i32),
                            Arg::I(ow as i32),
                        ],
                    );
                    gemm(col, ld, kk * ld, f0, nf, p0, mc);
                    p0 += mc;
                }
                f0 += nf;
            }
        }
        if bias.is_some() || epc != 0 {
            let n = ot * cout * plane;
            self.launch(
                &self.f.conv_epilogue_fm,
                Self::elems(n),
                (256, 1, 1),
                &[
                    Arg::P(op),
                    Arg::P(self.opt(bias)),
                    Arg::P(self.opt(res)),
                    Arg::L(n as i64),
                    Arg::L(plane as i64),
                    Arg::I(cout as i32),
                    Arg::I(bias.is_some() as i32),
                    Arg::I(epc),
                ],
            );
        }
    }
}

// ---------------------------------------------------------------- MXFP8 / NVFP4 linears
impl Cuda {
    /// Bytes as u16 words (zero padded).
    fn upload_bytes(&self, bytes: &[u8]) -> CuBuf {
        let mut words: Vec<u16> = bytes
            .chunks(2)
            .map(|c| c[0] as u16 | (c.get(1).map_or(0, |&v| v as u16) << 8))
            .collect();
        if words.is_empty() {
            words.push(0);
        }
        CuBuf {
            s: Arc::new(self.stream.clone_htod(&words).expect("upload")),
            len: words.len(),
            f32: false,
        }
    }

    fn count_flops(&self, rows: usize, n: usize, k: usize) {
        if let Some(p) = &self.prof {
            let mut m = p.lock().unwrap();
            let e = m.cur().entry("gemm FLOP (total)".into()).or_default();
            e.0 += 2.0 * rows as f64 * n as f64 * k as f64;
            e.1 += 1;
        }
    }

    /// What a block-scaled GEMM's epilogue left undone: the bias when the
    /// plan had none, the tanh-GELU when it fell back to bias only.
    fn finish_epilogue(
        &self,
        yp: u64,
        rows: usize,
        n: usize,
        bias: Option<&CuBuf>,
        act: Act,
        epi: u8,
    ) {
        let gelu = act == Act::GeluTanh && epi != 2;
        let add_bias = bias.is_some() && epi == 0;
        if gelu || add_bias {
            let total = rows * n;
            self.launch(
                &self.f.bias_act,
                Self::elems(total),
                (256, 1, 1),
                &[
                    Arg::P(yp),
                    Arg::P(if add_bias { self.opt(bias) } else { 0 }),
                    Arg::L(total as i64),
                    Arg::I(n as i32),
                    Arg::I(add_bias as i32),
                    Arg::I(gelu as i32),
                ],
            );
        }
    }

    /// MXFP8 activation quantization of `total` bf16 values at `xp` (`k`
    /// columns per row): `codes` = (E4M3 codes, swizzled E8M0 scales) for the
    /// FP8 GEMM, else the decoded bf16 copy into `out` (emulation). The
    /// eight-per-thread kernel needs a 16-byte-aligned `xp`.
    fn mx_quantize(&self, xp: u64, total: usize, k: usize, codes: Option<(u64, u64)>, out: u64) {
        let (cp, sp, mode) = match codes {
            Some((c, s)) => (c, s, 0),
            None => (0, 0, 1),
        };
        let vec = xp.is_multiple_of(16) && total.is_multiple_of(8);
        let f = if vec {
            &self.f.mx_quant8
        } else {
            &self.f.mx_quant
        };
        let threads = if vec { total / 8 } else { total };
        self.launch(
            f,
            Self::elems(threads),
            (256, 1, 1),
            &[
                Arg::P(xp),
                Arg::L(if vec { total } else { total / 32 } as i64),
                Arg::I(k as i32),
                Arg::P(cp),
                Arg::P(sp),
                Arg::P(out),
                Arg::I(mode),
            ],
        );
    }

    /// Time every heuristic candidate of a block-scaled plan once on the real
    /// operands and keep the fastest; `LONGLIVE_CUDA_LT_NTH=i` picks
    /// candidate i instead. `dev_ab` = device pointers to alpha / beta for a
    /// plan in `POINTER_MODE_DEVICE` (FP4). The timing runs overwrite y: the
    /// caller recomputes it with the chosen candidate.
    fn tune_lt(
        &self,
        lt: &Lt,
        p: &mut LtPlan,
        ap: u64,
        bp: u64,
        yp: u64,
        dev_ab: Option<(u64, u64)>,
    ) {
        p.tuned = true;
        if let Some(i) = self.lt_nth {
            if let Some(a) = p.candidates.get(i) {
                p.algo = *a;
            }
            return;
        }
        let (alpha, beta) = (1.0f32, 0.0f32);
        let (pa, pb): (*const std::ffi::c_void, *const std::ffi::c_void) = match dev_ab {
            Some((a, b)) => (a as *const _, b as *const _),
            None => (
                (&alpha) as *const f32 as *const _,
                (&beta) as *const f32 as *const _,
            ),
        };
        let ws = lt.workspace_ptr();
        let mut best: Option<(f64, usize)> = None;
        for (i, algo) in p.candidates.iter().enumerate() {
            self.stream.synchronize().expect("sync");
            let t = std::time::Instant::now();
            // SAFETY: the same pointers and layouts the caller just ran.
            let ok = unsafe {
                lt_result::matmul(
                    lt.handle,
                    p.desc,
                    pa as *const _,
                    pb as *const _,
                    ap as *const _,
                    p.a,
                    bp as *const _,
                    p.b,
                    yp as *const _,
                    p.c,
                    yp as *mut _,
                    p.c,
                    algo,
                    ws as *mut _,
                    LT_WORKSPACE,
                    self.stream.cu_stream() as *mut _,
                )
                .is_ok()
            };
            self.stream.synchronize().expect("sync");
            let dt = t.elapsed().as_secs_f64();
            if ok && best.is_none_or(|(b, _)| dt < b) {
                best = Some((dt, i));
            }
        }
        if let Some((_, i)) = best {
            p.algo = p.candidates[i];
        }
    }

    /// Set a block-scaled plan's operand scale pointers (and its bias).
    ///
    /// # Safety
    /// `p` is a live plan; the pointers are device allocations the GEMM may read.
    unsafe fn set_block_ptrs(p: &LtPlan, asp: u64, bsp: u64, bias: Option<u64>) {
        use lt_sys::cublasLtMatmulDescAttributes_t as A;
        let mut attrs = vec![
            (A::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, asp),
            (A::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, bsp),
        ];
        if let Some(b) = bias {
            attrs.push((A::CUBLASLT_MATMUL_DESC_BIAS_POINTER, b));
        }
        for (attr, v) in attrs {
            // SAFETY: per the function's contract; `v` outlives the call.
            unsafe {
                lt_result::set_matmul_desc_attribute(
                    p.desc,
                    attr,
                    (&v) as *const u64 as *const _,
                    8,
                )
                .expect("lt block-scaled pointer");
            }
        }
    }

    /// NVFP4 W4A4's activation side, and on sm_100+ the FP4 tensor-core GEMM:
    /// the call's maximum (`fw_nv_amax`), then `fw_nv_quant` to E2M1 codes +
    /// `VEC16_UE4M3` scales under the weight's recipe, with each part's
    /// tensor scale times the activations' decode as a device-side alpha
    /// (one GEMM per part of a fused matrix whose parts keep their own scale,
    /// into its columns of y). Returns `None` when y is done, else the
    /// activations rounded into bf16 (`Nvfp4::round_rows_with`) for the
    /// emulation GEMM on the expanded weight.
    fn linear_nvfp4(
        &self,
        xp: u64,
        rows: usize,
        w: &CuWeight,
        nv: &NvParts,
        wscales: &CuBuf,
        bias: Option<&CuBuf>,
        act: Act,
        yp: u64,
        y_row: usize,
    ) -> Option<u64> {
        let (n, k) = (w.rows, w.cols);
        let mut nv_scratch = self.nv_scratch.lock().unwrap();
        let codes_len = (rows * k).div_ceil(2);
        let sc_len = longlive_core::quant::nvfp4_scale_len(rows, k);
        if nv_scratch.as_ref().is_none_or(|(_, c, s, a)| {
            c.len < codes_len.div_ceil(2) || s.len < sc_len.div_ceil(2) || a.len < rows * k
        }) {
            *nv_scratch = Some((
                // 16 words: amax, alpha, beta, -, the parts' alphas.
                self.alloc(32),
                self.alloc(codes_len.div_ceil(2)),
                self.alloc(sc_len.div_ceil(2)),
                self.alloc(rows * k),
            ));
        }
        let (state, codes, ascales, xround) = nv_scratch.as_ref().unwrap();
        let stp = self.ptr(state);
        self.launch(&self.f.nv_prep, (1, 1, 1), (1, 1, 1), &[Arg::P(stp)]);
        let total = rows * k;
        self.launch(
            &self.f.nv_amax,
            ((total.div_ceil(256)).clamp(1, 1024) as u32, 1, 1),
            (256, 1, 1),
            &[Arg::P(xp), Arg::L(total as i64), Arg::P(stp)],
        );
        let blocks = total / 16;
        let a = |j: usize| nv.parts().get(j).map_or(0.0, |p| p.1);
        let quant = |mode: i32, out: u64| {
            self.launch(
                &self.f.nv_quant,
                Self::elems(blocks),
                (256, 1, 1),
                &[
                    Arg::P(xp),
                    Arg::L(blocks as i64),
                    Arg::I(k as i32),
                    Arg::P(stp),
                    Arg::I(nv.recipe as i32),
                    Arg::F(a(0)),
                    Arg::F(a(1)),
                    Arg::F(a(2)),
                    Arg::F(a(3)),
                    Arg::P(self.ptr(codes)),
                    Arg::P(self.ptr(ascales)),
                    Arg::P(out),
                    Arg::I(mode),
                ],
            )
        };
        // Parts: (first row, rows, alpha pointer). A part's weight scales
        // start at a 128-row tile, so later parts need 128-aligned starts.
        let np = nv.parts();
        let parts: Vec<(usize, usize, u64)> = if np.len() == 1 {
            vec![(0, n, stp + 4)]
        } else {
            (0..np.len())
                .map(|j| {
                    let s = np[j].0;
                    let e = np.get(j + 1).map_or(n, |p| p.0);
                    (s, e - s, stp + 16 + 4 * j as u64)
                })
                .collect()
        };
        let aligned = (y_row * n).is_multiple_of(8)
            && k.is_multiple_of(32)
            && parts
                .iter()
                .all(|&(s, len, _)| s.is_multiple_of(128) && len.is_multiple_of(32));
        if let (Some(lt), true) = (&self.lt, self.sm_major >= 10 && !self.no_fp8 && aligned) {
            let epi: u8 = match (bias.is_some(), act) {
                (false, _) => 0,
                (true, Act::GeluTanh) => 2,
                (true, _) => 1,
            };
            let mut plans = lt.fp4_plans.lock().unwrap();
            let mut plan = |len: usize, epi: u8| {
                plans
                    .entry((len, k, rows, n, epi))
                    .or_insert_with(|| lt.plan_block(true, len, k, rows, n, epi))
                    .is_some()
            };
            // A GELU epilogue cuBLASLt declines falls back to bias only + a pass.
            let epi = if epi == 2 && !parts.iter().all(|p| plan(p.1, 2)) {
                1
            } else {
                epi
            };
            if parts.iter().all(|p| plan(p.1, epi)) {
                quant(0, 0);
                let cb = (k / 16).div_ceil(4);
                let bp = self.ptr(codes);
                let bsp = self.ptr(ascales);
                let beta_p = stp + 8;
                let ws = lt.workspace_ptr();
                for &(s, len, alpha_p) in &parts {
                    let p = plans
                        .get_mut(&(len, k, rows, n, epi))
                        .and_then(Option::as_mut)
                        .expect("planned above");
                    let ap = self.ptr(&w.buf) + (s * k / 2) as u64;
                    let asp = self.ptr(wscales) + ((s / 128) * cb * 512) as u64;
                    let biasp = bias.map(|b| self.ptr(b) + (s * 2) as u64);
                    let ypp = yp + (s * 2) as u64;
                    // SAFETY: the plan's layouts match these extents (len
                    // weight rows from row s, ldc = n); the scale tensors are
                    // VEC16_UE4M3 tiles of the two operands (s a multiple of
                    // 128); alpha / beta are f32 in the state buffer
                    // (POINTER_MODE_DEVICE); bias holds len bf16 values from
                    // s; workspace is LT_WORKSPACE.
                    let run = |p: &LtPlan| unsafe {
                        Self::set_block_ptrs(p, asp, bsp, biasp);
                        lt_result::matmul(
                            lt.handle,
                            p.desc,
                            alpha_p as *const _,
                            beta_p as *const _,
                            ap as *const _,
                            p.a,
                            bp as *const _,
                            p.b,
                            ypp as *const _,
                            p.c,
                            ypp as *mut _,
                            p.c,
                            &p.algo,
                            ws as *mut _,
                            LT_WORKSPACE,
                            self.stream.cu_stream() as *mut _,
                        )
                        .expect("cublasLt fp4 matmul");
                    };
                    self.timed(
                        || {
                            format!(
                                "gemm nvfp4 w4a4{} n={len} k={k}{}",
                                if epi == 2 { "+gelu" } else { "" },
                                if rows < 1024 { " (text)" } else { "" }
                            )
                        },
                        || run(p),
                    );
                    self.count_flops(rows, len, k);
                    if !p.tuned {
                        // The first call on a shape times every candidate, then
                        // y is recomputed with the winner: the timing runs left
                        // their own.
                        self.tune_lt(lt, p, ap, bp, ypp, Some((alpha_p, beta_p)));
                        run(p);
                    }
                }
                self.finish_epilogue(yp, rows, n, bias, act, epi);
                return None;
            }
        }
        quant(1, self.ptr(xround));
        Some(self.ptr(xround))
    }

    /// MXFP8 W8A8 on the FP8 tensor cores (sm_100+): the activation rows to
    /// E4M3 codes + swizzled E8M0 scales, then cuBLASLt with `VEC32_UE8M0`
    /// block scaling, a large shape possibly as row slices of the weight
    /// (`mx_choice`). Returns `None` when y is done, else the activations
    /// rounded through E4M3 / E8M0 into bf16 (exact) for the emulation GEMM.
    fn linear_mxfp8(
        &self,
        xp: u64,
        x_row: usize,
        rows: usize,
        w: &CuWeight,
        wscales: &CuBuf,
        bias: Option<&CuBuf>,
        act: Act,
        yp: u64,
        y_row: usize,
    ) -> Option<u64> {
        use longlive_core::quant::mx_scale_len;
        let (n, k) = (w.rows, w.cols);
        let mut mx_scratch = self.mx_scratch.lock().unwrap();
        if mx_scratch.as_ref().is_none_or(|(c, s, a)| {
            c.len < (rows * k).div_ceil(2)
                || s.len < mx_scale_len(rows, k).div_ceil(2)
                || a.len < rows * k
        }) {
            *mx_scratch = Some((
                self.alloc((rows * k).div_ceil(2)),
                self.alloc(mx_scale_len(rows, k).div_ceil(2)),
                self.alloc(rows * k),
            ));
        }
        let (codes, ascales, xround) = mx_scratch.as_ref().unwrap();
        let aligned = (y_row * n).is_multiple_of(8)
            && (x_row * k).is_multiple_of(8)
            && n.is_multiple_of(8)
            && k.is_multiple_of(32);
        let lt = match &self.lt {
            Some(lt) if self.sm_major >= 10 && !self.no_fp8 && aligned => lt,
            _ => {
                self.mx_quantize(xp, rows * k, k, None, self.ptr(xround));
                return Some(self.ptr(xround));
            }
        };
        let epi: u8 = match (bias.is_some(), act) {
            (false, _) => 0,
            (true, Act::GeluTanh) => 2,
            (true, _) => 1,
        };
        let mut plans = lt.mx_plans.lock().unwrap();
        // Row slices of the weight when the shape is one cuBLASLt runs badly
        // whole. `LONGLIVE_CUDA_MX_SPLIT_MIN=n` forces the rule; by default
        // each large shape times whole against split once, on its first
        // call, and keeps the faster (`mx_choice`).
        let splittable = n.is_multiple_of(128 * self.mx_split) && n >= 16384 && rows >= 1024;
        let key = (n, k, rows);
        let parts = match self.mx_split_min {
            Some(min) if n >= min && n.is_multiple_of(128 * self.mx_split) => self.mx_split,
            Some(_) => 1,
            None => self
                .mx_choice
                .lock()
                .unwrap()
                .get(&key)
                .copied()
                .unwrap_or(1),
        };
        let np = n / parts;
        let epi = if epi == 2
            && plans
                .entry((np, k, rows, n, 2))
                .or_insert_with(|| lt.plan_block(false, np, k, rows, n, 2))
                .is_none()
        {
            1
        } else {
            epi
        };
        if plans
            .entry((np, k, rows, n, epi))
            .or_insert_with(|| lt.plan_block(false, np, k, rows, n, epi))
            .is_none()
        {
            drop(plans);
            self.mx_quantize(xp, rows * k, k, None, self.ptr(xround));
            return Some(self.ptr(xround));
        }
        self.mx_quantize(
            xp,
            rows * k,
            k,
            Some((self.ptr(codes), self.ptr(ascales))),
            0,
        );
        let (ap0, bp) = (self.ptr(&w.buf), self.ptr(codes));
        let (asp0, bsp) = (self.ptr(wscales), self.ptr(ascales));
        let biasp0 = bias.map(|b| self.ptr(b));
        let ws = lt.workspace_ptr();
        let (alpha, beta) = (1.0f32, 0.0f32);
        // Part i of `parts`: weight rows [i·np, (i+1)·np) (codes contiguous,
        // scales whole 128-row tiles), output columns i·np.. of the n-wide y.
        let slice = |i: usize, np: usize| {
            (
                ap0 + (i * np * k) as u64,
                asp0 + (i * mx_scale_len(np, k)) as u64,
                yp + (i * np * 2) as u64,
                biasp0.map(|b| b + (i * np * 2) as u64),
            )
        };
        // SAFETY (the closure): the plan's layouts match these extents; the
        // scale tensors are VEC32_UE8M0 of the two operands; bias holds n bf16
        // values; workspace is LT_WORKSPACE.
        let run = |p: &LtPlan, parts: usize| unsafe {
            let np = n / parts;
            for i in 0..parts {
                let (ap, asp, dp, bias_p) = slice(i, np);
                Self::set_block_ptrs(p, asp, bsp, bias_p);
                lt_result::matmul(
                    lt.handle,
                    p.desc,
                    (&alpha) as *const f32 as *const _,
                    (&beta) as *const f32 as *const _,
                    ap as *const _,
                    p.a,
                    bp as *const _,
                    p.b,
                    dp as *const _,
                    p.c,
                    dp as *mut _,
                    p.c,
                    &p.algo,
                    ws as *mut _,
                    LT_WORKSPACE,
                    self.stream.cu_stream() as *mut _,
                )
                .expect("cublasLt fp8 matmul");
            }
        };
        // Tune a plan's candidates on part 0 of its own slicing.
        let tune = |p: &mut LtPlan, parts: usize| {
            let (ap, asp, dp, bias_p) = slice(0, n / parts);
            // SAFETY: the pointers of part 0, as `run` uses them.
            unsafe { Self::set_block_ptrs(p, asp, bsp, bias_p) };
            self.tune_lt(lt, p, ap, bp, dp, None);
        };
        {
            let p = plans
                .get_mut(&(np, k, rows, n, epi))
                .and_then(|p| p.as_mut())
                .expect("plan checked above");
            self.timed(
                || {
                    format!(
                        "gemm mxfp8{} n={n} k={k}{}{}",
                        if epi == 2 { "+gelu" } else { "" },
                        if parts > 1 {
                            format!(" (×{parts})")
                        } else {
                            String::new()
                        },
                        if rows < 1024 { " (text)" } else { "" }
                    )
                },
                || run(p, parts),
            );
            self.count_flops(rows, n, k);
            if !p.tuned {
                tune(p, parts);
            }
        }
        if self.mx_split_min.is_none()
            && splittable
            && !self.mx_choice.lock().unwrap().contains_key(&key)
        {
            // First call on this shape: the split plan, tuned, against the whole one.
            let sp = self.mx_split;
            let sk = (n / sp, k, rows, n, epi);
            if let Some(p) = plans
                .entry(sk)
                .or_insert_with(|| lt.plan_block(false, n / sp, k, rows, n, epi))
                .as_mut()
                && !p.tuned
            {
                tune(p, sp);
            }
            let mut choice = 1;
            if let (Some(Some(whole)), Some(Some(split))) =
                (plans.get(&(n, k, rows, n, epi)), plans.get(&sk))
            {
                let time = |p: &LtPlan, parts: usize| {
                    self.stream.synchronize().expect("sync");
                    let t = std::time::Instant::now();
                    run(p, parts);
                    self.stream.synchronize().expect("sync");
                    t.elapsed().as_secs_f64()
                };
                let (tw, ts) = (time(whole, 1), time(split, sp));
                // Only a clear win: h3-rs saw a shape that measured the same
                // either way split in one run and not in another.
                if ts < tw * 0.9 {
                    choice = sp;
                }
                if self.prof.is_some() {
                    eprintln!(
                        "mxfp8 n={n} k={k} rows={rows}: whole {:.2} ms, ×{sp} {:.2} ms → {}",
                        tw * 1e3,
                        ts * 1e3,
                        if choice > 1 {
                            format!("×{sp}")
                        } else {
                            "whole".into()
                        },
                    );
                }
            }
            self.mx_choice.lock().unwrap().insert(key, choice);
            // y must come from the chosen plan: the timing runs left the split's output.
            if let Some(Some(p)) = plans.get(&(n / choice, k, rows, n, epi)) {
                run(p, choice);
            }
        }
        self.finish_epilogue(yp, rows, n, bias, act, epi);
        None
    }
}

impl Cuda {
    fn profile_table(&self) -> Option<String> {
        let prof = self.prof.as_ref()?;
        let p = prof.lock().unwrap();
        let mut out = String::new();
        for (phase, m) in &p.phases {
            let flops = m.get("gemm FLOP (total)").map_or(0.0, |e| e.0);
            let mut rows: Vec<(&String, &(f64, usize))> = m
                .iter()
                .filter(|(k, _)| k.as_str() != "gemm FLOP (total)")
                .collect();
            rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            let total: f64 = rows.iter().map(|r| r.1.0).sum();
            let gemm: f64 = rows
                .iter()
                .filter(|r| r.0.starts_with("gemm"))
                .map(|r| r.1.0)
                .sum();
            out += &format!(
                "profile{} (CUDA, synced per op): {:.1} ms in ops; GEMMs {:.1} ms at {:.1} TFLOP/s\n",
                if phase.is_empty() {
                    String::new()
                } else {
                    format!(" [{phase}]")
                },
                total * 1e3,
                gemm * 1e3,
                if gemm > 0.0 { flops / gemm / 1e12 } else { 0.0 }
            );
            for (k, (t, n)) in rows {
                out += &format!(
                    "  {k:40} {:9.1} ms {:5.1}%  {n:6} calls  {:8.3} ms/call\n",
                    t * 1e3,
                    100.0 * t / total.max(1e-12),
                    t * 1e3 / *n as f64
                );
            }
        }
        Some(out)
    }
}

impl Backend for Cuda {
    type Buf = CuBuf;
    type Vsa = CuVsa;
    type Weight = CuWeight;

    fn name(&self) -> String {
        self.name.clone()
    }

    fn alloc(&self, len: usize) -> CuBuf {
        let s = self.timed(
            || "alloc (zeroed)".into(),
            || {
                self.stream
                    .alloc_zeros::<u16>(len.max(1))
                    .expect("cuda alloc")
            },
        );
        CuBuf {
            s: Arc::new(s),
            len,
            f32: false,
        }
    }

    fn upload(&self, data: &[f32]) -> CuBuf {
        let h: Vec<u16> = data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        self.upload_u16(&h, false, data.len())
    }

    fn upload_table(&self, data: &[f32]) -> CuBuf {
        let h: Vec<u16> = data
            .iter()
            .flat_map(|v| {
                let b = v.to_bits();
                [(b & 0xffff) as u16, (b >> 16) as u16]
            })
            .collect();
        self.upload_u16(&h, true, data.len())
    }

    fn write(&self, buf: &CuBuf, data: &[f32]) {
        assert!(!buf.f32 && data.len() <= buf.len);
        let h: Vec<u16> = data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        self.htod_u16(self.ptr(buf), &h);
    }

    fn download(&self, buf: &CuBuf) -> Vec<f32> {
        let h = self.stream.clone_dtoh(&*buf.s).expect("download");
        if buf.f32 {
            h.chunks_exact(2)
                .map(|p| f32::from_bits(p[0] as u32 | (p[1] as u32) << 16))
                .collect()
        } else {
            // bf16 → f32 is a 16-bit shift; split big buffers (decoded frames)
            // across the cores.
            let src = &h[..buf.len];
            let mut out = vec![0.0f32; src.len()];
            let threads = std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16);
            let conv = |s: &[u16], d: &mut [f32]| {
                for (o, &b) in d.iter_mut().zip(s) {
                    *o = f32::from_bits((b as u32) << 16);
                }
            };
            if threads <= 1 || src.len() < 1 << 20 {
                conv(src, &mut out);
            } else {
                let per = src.len().div_ceil(threads);
                std::thread::scope(|sc| {
                    for (s, d) in src.chunks(per).zip(out.chunks_mut(per)) {
                        sc.spawn(move || conv(s, d));
                    }
                });
            }
            out
        }
    }

    fn buf_len(&self, buf: &CuBuf) -> usize {
        buf.len
    }

    fn copy(&self, src: &CuBuf, so: usize, dst: &CuBuf, d: usize, len: usize) {
        if len == 0 {
            return;
        }
        // bf16 activations (2 bytes) or f32-flagged buffers such as packed
        // RGBA words (4 bytes); both sides must be the same kind.
        assert!(
            src.f32 == dst.f32 && so + len <= src.len && d + len <= dst.len,
            "copy: mixed bf16 / f32 buffers or out of range"
        );
        let e = if src.f32 { 4 } else { 2 };
        // SAFETY: both ranges are inside their allocations (asserted above).
        self.timed(
            || "copy (dtod)".into(),
            || unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    self.ptr(dst) + (d * e) as u64,
                    self.ptr(src) + (so * e) as u64,
                    len * e,
                    self.stream.cu_stream(),
                )
                .expect("dtod");
            },
        );
    }

    /// One 2-D device copy for every head instead of one copy per head (the
    /// trait default): the cache's stores and prefix packing were ~50k
    /// copies per LongLive clip. Same bytes moved, so the cache is identical.
    #[allow(clippy::too_many_arguments)]
    fn kv_store(
        &self,
        src: &CuBuf,
        n: usize,
        from: usize,
        len: usize,
        heads: usize,
        d: usize,
        dst: &CuBuf,
        dst_row: usize,
        stride: usize,
        _half: bool,
    ) {
        if len == 0 || heads == 0 {
            return;
        }
        assert!(
            src.f32 == dst.f32
                && from + len <= n
                && dst_row + len <= stride
                && ((heads - 1) * n + from + len) * d <= src.len
                && ((heads - 1) * stride + dst_row + len) * d <= dst.len,
            "kv_store: mixed bf16 / f32 buffers or out of range"
        );
        let e = if src.f32 { 4 } else { 2 };
        let (spitch, dpitch) = (n * d * e, stride * d * e);
        // cuMemcpy2D takes pitches below 2 GiB (CU_DEVICE_ATTRIBUTE_MAX_PITCH).
        if heads == 1 || spitch.max(dpitch) >= 1 << 31 {
            for h in 0..heads {
                self.copy(
                    src,
                    (h * n + from) * d,
                    dst,
                    (h * stride + dst_row) * d,
                    len * d,
                );
            }
            return;
        }
        use cudarc::driver::sys;
        let p = sys::CUDA_MEMCPY2D_st {
            srcXInBytes: from * d * e,
            srcY: 0,
            srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
            srcHost: std::ptr::null(),
            srcDevice: self.ptr(src),
            srcArray: std::ptr::null_mut(),
            srcPitch: spitch,
            dstXInBytes: dst_row * d * e,
            dstY: 0,
            dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
            dstHost: std::ptr::null_mut(),
            dstDevice: self.ptr(dst),
            dstArray: std::ptr::null_mut(),
            dstPitch: dpitch,
            WidthInBytes: len * d * e,
            Height: heads,
        };
        // SAFETY: every row of both rectangles is inside its allocation
        // (asserted above); the copy is queued on the compute stream.
        self.timed(
            || "kv_store (2d copy)".into(),
            || unsafe {
                sys::cuMemcpy2DAsync_v2(&p, self.stream.cu_stream())
                    .result()
                    .expect("kv_store 2d copy");
            },
        );
    }

    fn weight(&self, data: &[f32], rows: usize, cols: usize) -> CuWeight {
        assert_eq!(data.len(), rows * cols);
        CuWeight {
            buf: self.upload(data),
            rows,
            cols,
            quant: None,
        }
    }

    fn weight_q8(&self, q: &longlive_core::quant::Q8) -> CuWeight {
        let mut words: Vec<u16> =
            q.q.chunks(2)
                .map(|c| c[0] as u8 as u16 | (c.get(1).map_or(0, |&v| v as u8 as u16) << 8))
                .collect();
        if words.is_empty() {
            words.push(0);
        }
        CuWeight {
            buf: CuBuf {
                s: Arc::new(self.stream.clone_htod(&words).expect("upload")),
                len: words.len(),
                f32: false,
            },
            rows: q.rows,
            cols: q.cols,
            quant: Some((Quant::Q8, Backend::upload_table(self, &q.scales), q.group)),
        }
    }

    fn weight_q4(&self, q: &longlive_core::quant::Q4) -> CuWeight {
        let bytes = q.packed();
        let mut words: Vec<u16> = bytes
            .chunks(2)
            .map(|c| c[0] as u16 | (c.get(1).map_or(0, |&v| v as u16) << 8))
            .collect();
        if words.is_empty() {
            words.push(0);
        }
        let sz: Vec<f32> = q
            .scales
            .iter()
            .zip(&q.zeros)
            .flat_map(|(&s, &z)| [s, z])
            .collect();
        CuWeight {
            buf: CuBuf {
                s: Arc::new(self.stream.clone_htod(&words).expect("upload")),
                len: words.len(),
                f32: false,
            },
            rows: q.rows,
            cols: q.cols,
            quant: Some((Quant::Q4, Backend::upload_table(self, &sz), q.group)),
        }
    }

    /// MXFP8 stays 8-bit on the device: E4M3 codes and swizzled E8M0 scales,
    /// the FP8 GEMM's operand on sm_100+, expanded per GEMM elsewhere.
    fn weight_mxfp8(&self, q: &longlive_core::quant::Mxfp8) -> CuWeight {
        CuWeight {
            buf: self.upload_bytes(&q.codes),
            rows: q.rows,
            cols: q.cols,
            quant: Some((Quant::Mxfp8, self.upload_bytes(&q.scales), 32)),
        }
    }

    /// NVFP4 stays 4-bit on the device (codes + E4M3 scales). W4A4 weights go
    /// up in cuBLASLt's FP4 layout (the expansion reads it too); W4A16 ones
    /// as given.
    fn weight_nvfp4(&self, q: &longlive_core::quant::Nvfp4) -> CuWeight {
        let (codes, scales, first_high) = if q.act4 {
            let (packed, scales) = q.cublas_layout();
            (
                self.upload_bytes(&packed),
                self.upload_bytes(&scales),
                false,
            )
        } else {
            (
                self.upload_bytes(&q.packed),
                self.upload_bytes(&q.scales),
                q.first_high,
            )
        };
        CuWeight {
            buf: codes,
            rows: q.rows,
            cols: q.cols,
            quant: Some((
                Quant::Nvfp4 {
                    nv: NvParts::new(q),
                    first_high,
                    act4: q.act4,
                },
                scales,
                16,
            )),
        }
    }

    fn sync(&self) {
        self.stream.synchronize().expect("sync");
    }

    fn mark(&self) -> Option<Box<dyn longlive_core::backend::Mark>> {
        CuMark::record(&self.stream).map(|m| Box::new(m) as Box<dyn longlive_core::backend::Mark>)
    }

    fn profile_report(&self) -> Option<String> {
        self.profile_table()
    }

    fn profile_phase(&self, phase: &str) {
        if let Some(p) = &self.prof {
            self.stream.synchronize().expect("sync");
            phase.clone_into(&mut p.lock().unwrap().phase);
        }
    }

    fn profile_reset(&self) {
        if let Some(p) = &self.prof {
            self.stream.synchronize().expect("sync");
            *p.lock().unwrap() = Prof::default();
        }
    }

    fn linear(
        &self,
        x: &CuBuf,
        x_row: usize,
        rows: usize,
        w: &CuWeight,
        bias: Option<&CuBuf>,
        act: Act,
        y: &CuBuf,
        y_row: usize,
    ) {
        let (n, k) = (w.rows, w.cols);
        assert!((x_row + rows) * k <= x.len && (y_row + rows) * n <= y.len);
        if rows == 0 {
            return;
        }
        let yp = self.ptr(y) + (y_row * n * 2) as u64;
        let mut xp = self.ptr(x) + (x_row * k * 2) as u64;
        // MXFP8 W8A8 / NVFP4 W4A4: the block-scaled GEMM on sm_100+ (done
        // here), else the activations rounded into bf16 for the GEMM below.
        match &w.quant {
            Some((Quant::Mxfp8, wscales, _)) => {
                match self.linear_mxfp8(xp, x_row, rows, w, wscales, bias, act, yp, y_row) {
                    None => return,
                    Some(p) => xp = p,
                }
            }
            Some((Quant::Nvfp4 { nv, act4: true, .. }, wscales, _)) => {
                match self.linear_nvfp4(xp, rows, w, nv, wscales, bias, act, yp, y_row) {
                    None => return,
                    Some(p) => xp = p,
                }
            }
            _ => {}
        }
        let mut scratch = self.q8_scratch.lock().unwrap();
        let wp = match &w.quant {
            None => self.ptr(&w.buf),
            Some((kind, scales, group)) => {
                if scratch.as_ref().is_none_or(|b| b.len < n * k) {
                    *scratch = Some(self.alloc(n * k));
                }
                let dst = scratch.as_ref().unwrap();
                let (dp, cp, sp) = (self.ptr(dst), self.ptr(&w.buf), self.ptr(scales));
                match kind {
                    Quant::Q8 | Quant::Q4 => self.launch(
                        if *kind == Quant::Q8 {
                            &self.f.dequant_q8
                        } else {
                            &self.f.dequant_q4
                        },
                        Self::elems(n * k),
                        (256, 1, 1),
                        &[
                            Arg::P(dp),
                            Arg::P(cp),
                            Arg::P(sp),
                            Arg::L((n * k) as i64),
                            Arg::I(*group as i32),
                        ],
                    ),
                    Quant::Mxfp8 => self.launch(
                        &self.f.dequant_mxfp8,
                        Self::elems(n * k),
                        (256, 1, 1),
                        &[
                            Arg::P(dp),
                            Arg::P(cp),
                            Arg::P(sp),
                            Arg::L((n * k) as i64),
                            Arg::I(k as i32),
                        ],
                    ),
                    Quant::Nvfp4 {
                        nv,
                        first_high,
                        act4,
                    } => {
                        // One expansion per part, each with its tensor scale.
                        let np = nv.parts();
                        for (j, &(r0, alpha)) in np.iter().enumerate() {
                            let r1 = np.get(j + 1).map_or(n, |p| p.0);
                            let len = (r1 - r0) * k;
                            self.launch(
                                &self.f.dequant_nvfp4,
                                Self::elems(len),
                                (256, 1, 1),
                                &[
                                    Arg::P(dp + (r0 * k * 2) as u64),
                                    Arg::P(cp),
                                    Arg::P(sp),
                                    Arg::L(len as i64),
                                    Arg::I(k as i32),
                                    Arg::F(alpha),
                                    Arg::I(*first_high as i32),
                                    Arg::I(*act4 as i32),
                                    Arg::L(r0 as i64),
                                ],
                            );
                        }
                    }
                }
                dp
            }
        };
        let (alpha, beta) = (1.0f32, 0.0f32);
        // cuBLASLt with the bias (+ GELU) in the epilogue: no second pass.
        if let (Some(lt), Some(b)) = (&self.lt, bias) {
            let epi = (act == Act::GeluTanh) as u8;
            let mut plans = lt.plans.lock().unwrap();
            let plan = plans
                .entry((n, k, rows, epi))
                .or_insert_with(|| lt.plan(n, k, rows, epi));
            if let Some(p) = plan {
                let bp = self.ptr(b);
                let ws = lt.workspace_ptr();
                self.timed(
                    || {
                        format!(
                            "gemm+bias{} n={n} k={k}{}",
                            if epi == 1 { "+gelu" } else { "" },
                            if rows < 1024 { " (text)" } else { "" }
                        )
                    },
                    // SAFETY: the plan's layouts match these extents (checked
                    // above); bias holds n values; workspace is LT_WORKSPACE.
                    || unsafe {
                        lt_result::set_matmul_desc_attribute(
                            p.desc,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                            (&bp) as *const u64 as *const _,
                            8,
                        )
                        .expect("lt bias pointer");
                        lt_result::matmul(
                            lt.handle,
                            p.desc,
                            (&alpha) as *const f32 as *const _,
                            (&beta) as *const f32 as *const _,
                            wp as *const _,
                            p.a,
                            xp as *const _,
                            p.b,
                            yp as *const _,
                            p.c,
                            yp as *mut _,
                            p.c,
                            &p.algo,
                            ws as *mut _,
                            LT_WORKSPACE,
                            self.stream.cu_stream() as *mut _,
                        )
                        .expect("cublasLt matmul");
                    },
                );
                self.count_flops(rows, n, k);
                return;
            }
        }
        // Row-major y[m,n] = x[m,k]·W[n,k]ᵀ is column-major yᵀ = W·xᵀ:
        // A = W (transposed), B = x, C = y, all with leading dims k, k, n.
        // SAFETY: pointers and extents checked above; alpha/beta outlive the call.
        self.timed(
            || {
                format!(
                    "gemm n={n} k={k}{}",
                    if rows < 1024 { " (text)" } else { "" }
                )
            },
            || unsafe {
                cudarc::cublas::result::gemm_ex(
                    *self.blas.handle(),
                    blas_sys::cublasOperation_t::CUBLAS_OP_T,
                    blas_sys::cublasOperation_t::CUBLAS_OP_N,
                    n as i32,
                    rows as i32,
                    k as i32,
                    (&alpha) as *const f32 as *const _,
                    wp as *const _,
                    blas_sys::cudaDataType_t::CUDA_R_16BF,
                    k as i32,
                    xp as *const _,
                    blas_sys::cudaDataType_t::CUDA_R_16BF,
                    k as i32,
                    (&beta) as *const f32 as *const _,
                    yp as *mut _,
                    blas_sys::cudaDataType_t::CUDA_R_16BF,
                    n as i32,
                    blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
                .expect("cublas gemm");
            },
        );
        self.count_flops(rows, n, k);
        if bias.is_some() || act != Act::None {
            let total = rows * n;
            self.launch(
                &self.f.bias_act,
                Self::elems(total),
                (256, 1, 1),
                &[
                    Arg::P(yp),
                    Arg::P(self.opt(bias)),
                    Arg::L(total as i64),
                    Arg::I(n as i32),
                    Arg::I(bias.is_some() as i32),
                    Arg::I((act == Act::GeluTanh) as i32),
                ],
            );
        }
    }

    fn layer_norm(
        &self,
        x: &CuBuf,
        rows: usize,
        dim: usize,
        norm: NormKind<'_, CuBuf>,
        mods: &CuBuf,
        layout: ModLayout,
        eps: f32,
        out: &CuBuf,
    ) {
        self.norm_impl(x, None, rows, dim, mods, layout, None, norm, eps, out);
    }

    fn residual_norm(
        &self,
        h: &CuBuf,
        a: &CuBuf,
        rows: usize,
        dim: usize,
        mods: &CuBuf,
        layout: ModLayout,
        gate: Option<usize>,
        norm: NormKind<'_, CuBuf>,
        eps: f32,
        normed: &CuBuf,
    ) {
        self.norm_impl(h, Some(a), rows, dim, mods, layout, gate, norm, eps, normed);
    }

    fn gate_residual(
        &self,
        h: &CuBuf,
        a: &CuBuf,
        rows: usize,
        dim: usize,
        mods: &CuBuf,
        layout: ModLayout,
        gate: usize,
    ) {
        let n = rows * dim;
        self.launch(
            &self.f.gate_residual,
            Self::elems(n),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(h)),
                Arg::P(self.ptr(a)),
                Arg::P(self.ptr(mods)),
                Arg::L(n as i64),
                Arg::I(dim as i32),
                Arg::I(gate as i32),
                Arg::I(layout.period as i32),
                Arg::I(layout.slots as i32),
            ],
        );
    }

    fn lincomb(&self, out: &CuBuf, terms: &[(f32, &CuBuf)], n: usize) {
        assert!(
            !terms.is_empty() && terms.len() <= 4,
            "lincomb takes 1 to 4 terms"
        );
        let t = |k: usize| terms.get(k).map_or((0.0, 0u64), |(c, b)| (*c, self.ptr(b)));
        let (c0, a) = t(0);
        let (c1, b) = t(1);
        let (c2, c) = t(2);
        let (c3, d) = t(3);
        self.launch(
            &self.f.lincomb,
            Self::elems(n),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(out)),
                Arg::P(a),
                Arg::P(b),
                Arg::P(c),
                Arg::P(d),
                Arg::L(n as i64),
                Arg::I(terms.len() as i32),
                Arg::F(c0),
                Arg::F(c1),
                Arg::F(c2),
                Arg::F(c3),
            ],
        );
    }

    fn head_split(
        &self,
        src: &CuBuf,
        rows: usize,
        stride: usize,
        col_off: usize,
        heads: usize,
        hd: usize,
        rms_w: Option<&CuBuf>,
        rope: Option<(&CuBuf, &CuBuf)>,
        eps: f32,
        out: &CuBuf,
    ) {
        if let Some((c, s)) = rope {
            assert!(c.f32 && s.f32, "RoPE tables must come from upload_table");
        }
        self.launch(
            &self.f.head_split,
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(src)),
                Arg::P(self.opt(rms_w)),
                Arg::P(self.opt(rope.map(|r| r.0))),
                Arg::P(self.opt(rope.map(|r| r.1))),
                Arg::P(self.ptr(out)),
                Arg::I(rows as i32),
                Arg::I(stride as i32),
                Arg::I(col_off as i32),
                Arg::I(heads as i32),
                Arg::I(hd as i32),
                Arg::I(rms_w.is_some() as i32),
                Arg::I(rope.is_some() as i32),
                Arg::F(eps),
            ],
        );
    }

    fn attention(
        &self,
        q: &CuBuf,
        k: &CuBuf,
        v: &CuBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        out: &CuBuf,
    ) {
        let scale = 1.0 / (d as f32).sqrt();
        if d > 128 {
            // The Wan VAE's single-head mid-block attention.
            assert!(
                d <= 1024 && d.is_multiple_of(4),
                "attention: head dim {d} (wide heads need d ≤ 1024, d % 4 == 0)"
            );
            let rows = sq.max(1) as u32;
            let (gx, gz) = if rows <= 65535 {
                (rows, 1)
            } else {
                let z = rows.div_ceil(65535);
                (rows.div_ceil(z), z)
            };
            self.launch(
                &self.f.attn_wide,
                (gx, heads as u32, gz),
                (128, 1, 1),
                &[
                    Arg::P(self.ptr(q)),
                    Arg::P(self.ptr(k)),
                    Arg::P(self.ptr(v)),
                    Arg::P(self.ptr(out)),
                    Arg::I(heads as i32),
                    Arg::I(sq as i32),
                    Arg::I(sk as i32),
                    Arg::I(d as i32),
                    Arg::F(scale),
                ],
            );
            return;
        }
        if d == 128 && self.ampere && std::env::var("LONGLIVE_CUDA_SCALAR_ATTN").is_err() {
            self.launch(
                match self.attn_variant {
                    0 => &self.f.attention_mma,
                    v => &self.f.attention_mma_v[v - 1],
                },
                (sq.div_ceil(64) as u32, heads as u32, 1),
                (128, 1, 1),
                &[
                    Arg::P(self.ptr(q)),
                    Arg::P(self.ptr(k)),
                    Arg::P(self.ptr(v)),
                    Arg::P(self.ptr(out)),
                    Arg::I(heads as i32),
                    Arg::I(sq as i32),
                    Arg::I(sk as i32),
                    Arg::F(scale),
                ],
            );
            return;
        }
        self.launch(
            &self.f.attention,
            (sq.div_ceil(64) as u32, heads as u32, 1),
            (64, 1, 1),
            &[
                Arg::P(self.ptr(q)),
                Arg::P(self.ptr(k)),
                Arg::P(self.ptr(v)),
                Arg::P(self.ptr(out)),
                Arg::I(heads as i32),
                Arg::I(sq as i32),
                Arg::I(sk as i32),
                Arg::I(d as i32),
                Arg::F(scale),
            ],
        );
    }

    fn attention_qk8(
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
        self.attention8(q, k, v, heads, sq, sk, d, pv8, out);
    }

    fn pv8_native(&self, head_dim: usize) -> bool {
        self.a8_pv8_native(head_dim)
    }

    fn vsa_prepare(&self, spec: &longlive_core::vsa::VsaSpec) -> CuVsa {
        let (nb, h, d) = (spec.plan.num_tiles(), spec.heads, spec.head_dim);
        assert!(
            nb <= 2048,
            "VSA coarse stage holds at most 2048 tiles per block"
        );
        CuVsa {
            slot: self.words(&spec.plan.slot_src),
            bsz: self.words(&spec.plan.block_sizes),
            pooled: self.words(&vec![0; 3 * h * nb * d]),
            coarse: self.words(&vec![0; h * nb * d]),
            sel: self.words(&vec![0; h * nb * spec.topk]),
            nb,
            topk: spec.topk,
            heads: h,
            d,
            seq: spec.plan.seq,
            scale: spec.scale,
        }
    }

    fn vsa_attention(&self, q: &CuBuf, k: &CuBuf, v: &CuBuf, gate: &CuBuf, s: &CuVsa, out: &CuBuf) {
        let grid = (s.nb as u32, s.heads as u32, 1);
        self.launch(
            &self.f.vsa_pool,
            grid,
            (128, 1, 1),
            &[
                Arg::P(self.ptr(q)),
                Arg::P(self.ptr(k)),
                Arg::P(self.ptr(v)),
                Arg::P(self.ptr(&s.slot)),
                Arg::P(self.ptr(&s.bsz)),
                Arg::P(self.ptr(&s.pooled)),
                Arg::I(s.heads as i32),
                Arg::I(s.seq as i32),
                Arg::I(s.d as i32),
                Arg::I(s.nb as i32),
            ],
        );
        self.launch(
            &self.f.vsa_coarse,
            grid,
            (256, 1, 1),
            &[
                Arg::P(self.ptr(&s.pooled)),
                Arg::P(self.ptr(&s.coarse)),
                Arg::P(self.ptr(&s.sel)),
                Arg::I(s.heads as i32),
                Arg::I(s.d as i32),
                Arg::I(s.nb as i32),
                Arg::I(s.topk as i32),
                Arg::F(s.scale),
            ],
        );
        let tail = [
            Arg::P(self.ptr(&s.slot)),
            Arg::P(self.ptr(&s.sel)),
            Arg::P(self.ptr(&s.coarse)),
            Arg::P(self.ptr(gate)),
            Arg::I(s.nb as i32),
            Arg::I(s.topk as i32),
        ];
        let head = [
            Arg::P(self.ptr(q)),
            Arg::P(self.ptr(k)),
            Arg::P(self.ptr(v)),
            Arg::P(self.ptr(out)),
            Arg::I(s.heads as i32),
            Arg::I(s.seq as i32),
        ];
        if s.d == 128 && self.ampere && std::env::var("LONGLIVE_CUDA_SCALAR_ATTN").is_err() {
            let args: Vec<Arg> = head
                .into_iter()
                .chain([Arg::F(s.scale)])
                .chain(tail)
                .collect();
            let f = match self.attn_variant {
                0 => &self.f.vsa_fine_mma,
                v => &self.f.vsa_fine_mma_v[v - 1],
            };
            self.launch(f, grid, (128, 1, 1), &args);
        } else {
            let args: Vec<Arg> = head
                .into_iter()
                .chain([Arg::I(s.d as i32), Arg::F(s.scale)])
                .chain(tail)
                .collect();
            self.launch(&self.f.vsa_fine, grid, (64, 1, 1), &args);
        }
    }

    fn patchify(
        &self,
        latent: &CuBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        p: usize,
        out: &CuBuf,
    ) {
        self.patch_impl(out, latent, c, t, h, w, p, 0);
    }

    fn unpatchify(&self, x: &CuBuf, c: usize, t: usize, h: usize, w: usize, p: usize, out: &CuBuf) {
        self.patch_impl(out, x, c, t, h, w, p, 1);
    }

    fn dmd_step(&self, x: &CuBuf, v: &CuBuf, noise: Option<&CuBuf>, st: f32, sn: f32, n: usize) {
        self.launch(
            &self.f.dmd_step,
            Self::elems(n),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(x)),
                Arg::P(self.ptr(v)),
                Arg::P(self.opt(noise)),
                Arg::L(n as i64),
                Arg::I(noise.is_some() as i32),
                Arg::F(st),
                Arg::F(sn),
            ],
        );
    }

    fn conv2d(
        &self,
        a: &CuBuf,
        b: Option<&CuBuf>,
        s: &ConvShape,
        w: &CuWeight,
        bias: Option<&CuBuf>,
        ep: ConvEpilogue<'_, CuBuf>,
        out: &CuBuf,
    ) {
        assert_eq!((w.rows, w.cols), (s.cout, s.k_len()));
        assert!(w.quant.is_none(), "conv weights are not quantized");
        let (epc, res) = match ep {
            ConvEpilogue::None => (0, None),
            ConvEpilogue::Relu => (1, None),
            ConvEpilogue::AddRelu(r) => (2, Some(r)),
            ConvEpilogue::Prelu(r) => (3, Some(r)),
            ConvEpilogue::Add(_) => panic!("conv2d: Add is a conv3d epilogue"),
        };
        let (oh, ow) = s.out_hw();
        // The Wan VAE decoder's upsampling convs through im2col + cuBLAS
        // (`conv_gemm_fm`). The other conv2d users (TAEHV, Real-ESRGAN) keep
        // the kernel below, which their speed was measured on.
        let g = FmConv {
            cin_a: s.cin_a,
            cin_b: s.cin_b,
            cout: s.cout,
            t: s.frames,
            h: s.h,
            w: s.w,
            up: if s.upsample { 2 } else { 1 },
            k: (1, s.k, s.k),
            stride: (1, 1, 1),
            pad: (0, s.k / 2, s.k / 2),
            out: (s.frames, oh, ow),
        };
        if s.upsample && g.suits_gemm() && self.conv_gemm && !self.scalar_conv {
            self.conv_gemm_fm("conv2d", a, b, &g, w, bias, epc, res, out);
            return;
        }
        // Tensor-core implicit GEMM on sm_80+ (LONGLIVE_CUDA_SCALAR_CONV=1 for
        // the scalar kernel, to A/B); tiles of 128 pixels instead of 64.
        let mma = self.ampere && !self.scalar_conv;
        let tile = if mma { 128 } else { 64 };
        let mt = (s.frames * oh * ow).div_ceil(tile) as u32;
        let (gy, gz) = if mt <= 65535 {
            (mt, 1)
        } else {
            let z = mt.div_ceil(65535);
            (mt.div_ceil(z), z)
        };
        self.launch(
            if mma {
                &self.f.conv2d_mma
            } else {
                &self.f.conv2d
            },
            (s.cout.div_ceil(64) as u32, gy, gz),
            if mma { (128, 1, 1) } else { (16, 16, 1) },
            &[
                Arg::P(self.ptr(a)),
                Arg::P(self.opt(b)),
                Arg::P(self.ptr(&w.buf)),
                Arg::P(self.opt(bias)),
                Arg::P(self.opt(res)),
                Arg::P(self.ptr(out)),
                Arg::I(s.frames as i32),
                Arg::I(s.cin_a as i32),
                Arg::I(s.cin_b as i32),
                Arg::I(s.cout as i32),
                Arg::I(s.h as i32),
                Arg::I(s.w as i32),
                Arg::I(if s.upsample { 2 } else { 1 }),
                Arg::I(s.k as i32),
                Arg::I(bias.is_some() as i32),
                Arg::I(epc),
            ],
        );
    }

    fn conv3d(
        &self,
        x: &CuBuf,
        s: &Conv3dShape,
        w: &CuWeight,
        bias: Option<&CuBuf>,
        ep: ConvEpilogue<'_, CuBuf>,
        out: &CuBuf,
    ) {
        assert_eq!((w.rows, w.cols), (s.cout, s.k_len()), "conv3d weight shape");
        assert!(w.quant.is_none(), "conv weights are not quantized");
        assert!(x.len >= s.in_len(), "conv3d input");
        assert!(out.len >= s.out_len(), "conv3d output");
        let (epc, res) = match ep {
            ConvEpilogue::None => (0, None),
            ConvEpilogue::Relu => (1, None),
            ConvEpilogue::AddRelu(r) => (2, Some(r)),
            ConvEpilogue::Add(r) => (4, Some(r)),
            ConvEpilogue::Prelu(_) => panic!("conv3d: no PReLU epilogue"),
        };
        let (ot, oh, ow) = s.out_dims();
        // im2col + cuBLAS where the shape suits it (`LONGLIVE_CUDA_CONV=mma`
        // keeps the implicit-GEMM kernel below).
        let g = FmConv {
            cin_a: s.cin,
            cin_b: 0,
            cout: s.cout,
            t: s.t,
            h: s.h,
            w: s.w,
            up: 1,
            k: s.k,
            stride: s.stride,
            pad: (s.pad_t.0, s.pad_h.0, s.pad_w.0),
            out: (ot, oh, ow),
        };
        if g.suits_gemm() && self.conv_gemm && !self.scalar_conv {
            self.conv_gemm_fm("conv3d", x, None, &g, w, bias, epc, res, out);
            return;
        }
        // Tensor cores on sm_80+, as conv2d (LONGLIVE_CUDA_SCALAR_CONV=1 to A/B).
        let mma = self.ampere && !self.scalar_conv;
        let tile = if mma { 128 } else { 64 };
        let mt = (ot * oh * ow).div_ceil(tile) as u32;
        let (gy, gz) = if mt <= 65535 {
            (mt, 1)
        } else {
            let z = mt.div_ceil(65535);
            (mt.div_ceil(z), z)
        };
        self.launch(
            if mma {
                &self.f.conv3d_mma
            } else {
                &self.f.conv3d
            },
            (s.cout.div_ceil(64) as u32, gy, gz),
            if mma { (128, 1, 1) } else { (16, 16, 1) },
            &[
                Arg::P(self.ptr(x)),
                Arg::P(self.ptr(&w.buf)),
                Arg::P(self.opt(bias)),
                Arg::P(self.opt(res)),
                Arg::P(self.ptr(out)),
                Arg::I(s.cin as i32),
                Arg::I(s.cout as i32),
                Arg::I(s.t as i32),
                Arg::I(s.h as i32),
                Arg::I(s.w as i32),
                Arg::I(s.k.0 as i32),
                Arg::I(s.k.1 as i32),
                Arg::I(s.k.2 as i32),
                Arg::I(s.stride.0 as i32),
                Arg::I(s.stride.1 as i32),
                Arg::I(s.stride.2 as i32),
                Arg::I(s.pad_t.0 as i32),
                Arg::I(s.pad_h.0 as i32),
                Arg::I(s.pad_w.0 as i32),
                Arg::I(ot as i32),
                Arg::I(oh as i32),
                Arg::I(ow as i32),
                Arg::I(bias.is_some() as i32),
                Arg::I(epc),
            ],
        );
    }

    fn channel_norm(
        &self,
        x: &CuBuf,
        t: usize,
        c: usize,
        hw: usize,
        gamma: Option<&CuBuf>,
        eps: f32,
        silu: bool,
        out: &CuBuf,
    ) {
        assert!(
            x.len >= t * c * hw && out.len >= t * c * hw,
            "channel_norm sizes"
        );
        let n = t * hw;
        self.launch(
            &self.f.channel_norm,
            Self::elems(n),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(x)),
                Arg::P(self.opt(gamma)),
                Arg::P(self.ptr(out)),
                Arg::L(n as i64),
                Arg::I(c as i32),
                Arg::L(hw as i64),
                Arg::I(gamma.is_some() as i32),
                Arg::F(eps),
                Arg::I(silu as i32),
            ],
        );
    }

    fn avg_down3d(
        &self,
        x: &CuBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        stride: (usize, usize, usize),
        group: usize,
        add: Option<&CuBuf>,
        out: &CuBuf,
    ) {
        let (st, sh, sw) = stride;
        let front = avg_down_pad(t, st);
        assert!(
            h.is_multiple_of(sh) && w.is_multiple_of(sw),
            "avg_down3d: {h}x{w} by {sh}x{sw}"
        );
        let full = c * st * sh * sw;
        assert!(
            group > 0 && full.is_multiple_of(group),
            "avg_down3d group {group}"
        );
        let (co, ot) = (full / group, (front + t) / st);
        let n = ot * co * (h / sh) * (w / sw);
        assert!(x.len >= c * t * h * w && out.len >= n, "avg_down3d sizes");
        self.launch(
            &self.f.avg_down3d,
            Self::elems(n),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(x)),
                Arg::P(self.opt(add)),
                Arg::P(self.ptr(out)),
                Arg::L(n as i64),
                Arg::I(c as i32),
                Arg::I(h as i32),
                Arg::I(w as i32),
                Arg::I(st as i32),
                Arg::I(sh as i32),
                Arg::I(sw as i32),
                Arg::I(group as i32),
                Arg::I(front as i32),
                Arg::I(co as i32),
                Arg::I(add.is_some() as i32),
            ],
        );
    }

    fn dup_up3d(
        &self,
        x: &CuBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        stride: (usize, usize, usize),
        repeats: usize,
        drop_front: usize,
        add: Option<&CuBuf>,
        out: &CuBuf,
    ) {
        let (st, sh, sw) = stride;
        let (co, ot, oh, ow) = dup_up_dims(c, t, h, w, stride, repeats, drop_front);
        let n = ot * co * oh * ow;
        assert!(x.len >= c * t * h * w && out.len >= n, "dup_up3d sizes");
        self.launch(
            &self.f.dup_up3d,
            Self::elems(n),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(x)),
                Arg::P(self.opt(add)),
                Arg::P(self.ptr(out)),
                Arg::L(n as i64),
                Arg::I(c as i32),
                Arg::I(h as i32),
                Arg::I(w as i32),
                Arg::I(st as i32),
                Arg::I(sh as i32),
                Arg::I(sw as i32),
                Arg::I(repeats as i32),
                Arg::I(drop_front as i32),
                Arg::I(co as i32),
                Arg::I(add.is_some() as i32),
            ],
        );
    }

    fn download_rgba8(&self, buf: &CuBuf) -> Vec<u8> {
        assert!(buf.f32, "download_rgba8: buffer must come from alloc_words");
        let h = self.stream.clone_dtoh(&*buf.s).expect("download");
        // Each word is two little-endian u16 halves: in memory, already the
        // packed RGBA bytes. One copy, no per-element work.
        let n = buf.len * 4;
        let mut out = vec![0u8; n];
        // SAFETY: `h` holds at least `2 * buf.len` u16s = `n` bytes; the
        // regions do not overlap and any bit pattern is a valid u8.
        unsafe { std::ptr::copy_nonoverlapping(h.as_ptr() as *const u8, out.as_mut_ptr(), n) };
        out
    }

    // ---- 4-bit K/V cache
    fn kv4_store(
        &self,
        src: &CuBuf,
        n: usize,
        blk: (usize, usize),
        from: usize,
        len: usize,
        heads: usize,
        d: usize,
        dst: &CuBuf,
        dst_row: usize,
        stride: usize,
    ) {
        assert!(d.is_multiple_of(64), "kv4 needs head_dim % 64 == 0");
        if len == 0 {
            return;
        }
        let mut st = self.kv4_state.lock().unwrap();
        let state = st.get_or_insert_with(|| self.alloc(8));
        let stp = self.ptr(state);
        self.launch(&self.f.nv_prep, (1, 1, 1), (1, 1, 1), &[Arg::P(stp)]);
        let total = heads * blk.1 * d;
        self.launch(
            &self.f.kv4_amax,
            (total.div_ceil(256).clamp(1, 1024) as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(src)),
                Arg::L(n as i64),
                Arg::L(blk.0 as i64),
                Arg::L(blk.1 as i64),
                Arg::I(heads as i32),
                Arg::I(d as i32),
                Arg::P(stp),
            ],
        );
        let lay = longlive_core::quant::Kv4Layout { heads, stride, d };
        self.launch(
            &self.f.kv4_store,
            Self::elems(heads * len * d / 64),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(src)),
                Arg::L(n as i64),
                Arg::L(from as i64),
                Arg::L(len as i64),
                Arg::I(heads as i32),
                Arg::I(d as i32),
                Arg::P(stp),
                Arg::P(self.ptr(dst)),
                Arg::L(dst_row as i64),
                Arg::L(stride as i64),
                Arg::L(lay.codes() as i64),
                Arg::L((lay.codes() + lay.scales()) as i64),
            ],
        );
    }

    fn kv4_load(
        &self,
        src: &CuBuf,
        heads: usize,
        d: usize,
        stride: usize,
        row: usize,
        len: usize,
        dst: &CuBuf,
        dst_row: usize,
        dst_stride: usize,
    ) {
        if len == 0 {
            return;
        }
        let lay = longlive_core::quant::Kv4Layout { heads, stride, d };
        self.launch(
            &self.f.kv4_load,
            Self::elems(heads * len * d / 8),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(src)),
                Arg::I(heads as i32),
                Arg::I(d as i32),
                Arg::L(stride as i64),
                Arg::L(row as i64),
                Arg::L(len as i64),
                Arg::P(self.ptr(dst)),
                Arg::L(dst_row as i64),
                Arg::L(dst_stride as i64),
                Arg::L(lay.codes() as i64),
                Arg::L((lay.codes() + lay.scales()) as i64),
            ],
        );
    }
    // ---- end 4-bit K/V cache

    // ---- TriAttention
    fn kv_tri_scores(
        &self,
        k: &CuBuf,
        heads: usize,
        stride: usize,
        d: usize,
        half: bool,
        row0: usize,
        rows: usize,
        stats: &CuBuf,
        stats_off: usize,
        omega: &CuBuf,
        g: &longlive_core::triattn::TriScore,
        out: &CuBuf,
        out_off: usize,
    ) {
        if rows == 0 {
            return;
        }
        assert!(!half, "the CUDA K/V cache is bf16: no packed half cache");
        assert!(g.offsets <= 8, "kv_tri_scores: at most 8 offsets");
        assert!(
            out.f32 && stats.f32 && omega.f32,
            "kv_tri_scores: f32 tables and output"
        );
        let (tc, hc, _) = longlive_core::triattn::freq_split(d);
        self.launch(
            &self.f.kv_tri_scores,
            Self::elems(heads * rows),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(k)),
                Arg::I(heads as i32),
                Arg::L(stride as i64),
                Arg::I(d as i32),
                Arg::L(row0 as i64),
                Arg::I(rows as i32),
                Arg::P(self.ptr(stats)),
                Arg::L(stats_off as i64),
                Arg::P(self.ptr(omega)),
                Arg::I(g.tpf as i32),
                Arg::I(g.grid_w as i32),
                Arg::L(g.pos0 as i64),
                Arg::L(g.current_end_frame as i64),
                Arg::I(g.offsets as i32),
                Arg::I(i32::from(g.agg_max)),
                Arg::I(tc as i32),
                Arg::I(hc as i32),
                Arg::P(self.ptr(out)),
                Arg::L(out_off as i64),
            ],
        );
    }

    fn kv_gather(
        &self,
        src: &CuBuf,
        heads: usize,
        stride: usize,
        d: usize,
        half: bool,
        keep: &CuBuf,
        keep_off: usize,
        n: usize,
        dst: &CuBuf,
    ) {
        if n == 0 {
            return;
        }
        assert!(!half, "the CUDA K/V cache is bf16: no packed half cache");
        assert!(d % 2 == 0, "kv_gather: even head_dim");
        self.launch(
            &self.f.kv_gather,
            Self::elems(heads * n * d / 2),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(src)),
                Arg::I(heads as i32),
                Arg::L(stride as i64),
                Arg::I(d as i32),
                Arg::P(self.ptr(keep)),
                Arg::L(keep_off as i64),
                Arg::I(n as i32),
                Arg::P(self.ptr(dst)),
            ],
        );
    }
    // ---- end TriAttention

    fn alloc_words(&self, n: usize) -> CuBuf {
        // Two u16 per word, flagged f32 so `download` returns the bits as-is.
        let s = self
            .stream
            .alloc_zeros::<u16>(2 * n.max(1))
            .expect("cuda alloc");
        CuBuf {
            s: Arc::new(s),
            len: n,
            f32: true,
        }
    }

    fn pack_rgba8(&self, src: &CuBuf, base: Option<&CuBuf>, s: &PackShape, out: &CuBuf) {
        let n = s.pixels();
        assert!(
            out.f32 && out.len >= n,
            "pack_rgba8: out must come from alloc_words"
        );
        assert!(!src.f32 && base.is_none_or(|b| b.f32), "base: upload_words");
        self.launch(
            &self.f.pack_rgba8,
            Self::elems(n),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(src)),
                Arg::P(self.opt(base)),
                Arg::P(self.ptr(out)),
                Arg::L(n as i64),
                Arg::I(s.skip as i32),
                Arg::I(s.h as i32),
                Arg::I(s.w as i32),
                Arg::I(s.p as i32),
                Arg::I(base.is_some() as i32),
                Arg::I(s.down as i32),
            ],
        );
    }

    fn unpack_rgba8(&self, src: &CuBuf, frames: usize, plane: usize, out: &CuBuf) {
        let n = frames * 3 * plane;
        assert!(
            src.f32 && src.len >= frames * plane && !out.f32 && out.len >= n,
            "unpack_rgba8: src from alloc_words / upload_words, out an activation"
        );
        self.launch(
            &self.f.unpack_rgba8,
            Self::elems(n),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(src)),
                Arg::P(self.ptr(out)),
                Arg::L(n as i64),
                Arg::L(plane as i64),
            ],
        );
    }

    fn rope_heads(
        &self,
        src: &CuBuf,
        src_off: usize,
        src_stride: usize,
        dst: &CuBuf,
        dst_off: usize,
        dst_stride: usize,
        heads: usize,
        rows: usize,
        hd: usize,
        rope: (&CuBuf, &CuBuf),
    ) {
        assert!(
            rope.0.f32 && rope.1.f32,
            "RoPE tables must come from upload_table"
        );
        self.launch(
            &self.f.rope_heads,
            Self::elems(heads * rows * hd / 2),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(src)),
                Arg::P(self.ptr(dst)),
                Arg::P(self.ptr(rope.0)),
                Arg::P(self.ptr(rope.1)),
                Arg::I(heads as i32),
                Arg::I(rows as i32),
                Arg::I(hd as i32),
                Arg::L(src_off as i64),
                Arg::L(src_stride as i64),
                Arg::L(dst_off as i64),
                Arg::L(dst_stride as i64),
            ],
        );
    }

    fn kv_ema(
        &self,
        buf: &CuBuf,
        heads: usize,
        head_stride: usize,
        hd: usize,
        src_row: usize,
        src_rows: usize,
        dst_row: usize,
        frame_rows: usize,
        alphas: [f32; 2],
    ) {
        assert!(
            src_row + src_rows <= dst_row || dst_row + 2 * frame_rows <= src_row,
            "kv_ema: source and memory rows overlap"
        );
        self.launch(
            &self.f.kv_ema,
            ((heads * hd.div_ceil(32)) as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(buf)),
                Arg::I(heads as i32),
                Arg::I(hd as i32),
                Arg::L(head_stride as i64),
                Arg::I(src_row as i32),
                Arg::I(src_rows as i32),
                Arg::I(dst_row as i32),
                Arg::I(frame_rows as i32),
                Arg::F(alphas[0]),
                Arg::F(alphas[1]),
            ],
        );
    }

    fn tanh_clamp(&self, x: &CuBuf, n: usize, s: f32) {
        self.launch(
            &self.f.tanh_clamp,
            Self::elems(n),
            (256, 1, 1),
            &[Arg::P(self.ptr(x)), Arg::L(n as i64), Arg::F(s)],
        );
    }
}

impl Cuda {
    fn norm_impl(
        &self,
        h: &CuBuf,
        a: Option<&CuBuf>,
        rows: usize,
        dim: usize,
        mods: &CuBuf,
        layout: ModLayout,
        gate: Option<usize>,
        norm: NormKind<'_, CuBuf>,
        eps: f32,
        out: &CuBuf,
    ) {
        let (affine, scale, shift, w, b) = match norm {
            NormKind::Affine { w, b } => (1, 0, 0, Some(w), Some(b)),
            NormKind::Mod { scale, shift } => (0, scale as i32, shift as i32, None, None),
        };
        self.launch(
            &self.f.norm,
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(h)),
                Arg::P(self.opt(a)),
                Arg::P(self.ptr(mods)),
                Arg::P(self.opt(w)),
                Arg::P(self.opt(b)),
                Arg::P(self.ptr(out)),
                Arg::I(rows as i32),
                Arg::I(dim as i32),
                Arg::I(a.is_some() as i32),
                Arg::I(gate.unwrap_or(0) as i32),
                Arg::I(gate.is_some() as i32),
                Arg::I(affine),
                Arg::I(scale),
                Arg::I(shift),
                Arg::F(eps),
                Arg::I(layout.period as i32),
                Arg::I(layout.slots as i32),
            ],
        );
    }

    fn patch_impl(
        &self,
        dst: &CuBuf,
        src: &CuBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        p: usize,
        dir: i32,
    ) {
        let n = c * t * h * w;
        self.launch(
            &self.f.patch,
            Self::elems(n),
            (256, 1, 1),
            &[
                Arg::P(self.ptr(dst)),
                Arg::P(self.ptr(src)),
                Arg::L(n as i64),
                Arg::I(c as i32),
                Arg::I(t as i32),
                Arg::I(h as i32),
                Arg::I(w as i32),
                Arg::I(p as i32),
                Arg::I(dir),
            ],
        );
    }
}

/// Small compute-stream uploads (modulation tables, latents, RoPE tables,
/// per-step noise) staged in a pinned ring and copied without waiting:
/// ltx-rs's ring, after fastvideo-rs's rule that the denoise hot path never
/// stalls the host on the device (its ADR-0003, `docs/perf/h3-denoise-graphs.md`).
/// A pageable copy is followed by a stream sync (cudarc's `clone_htod` does
/// the same), which idled the GPU once per upload. On wrap the stream is
/// synced once, which retires every earlier copy out of the ring. Sources
/// over `RING_MAX` keep the pageable copy and its sync.
/// `LONGLIVE_CUDA_NO_PIN=1` turns it off.
pub(crate) struct UploadRing {
    on: bool,
    buf: std::sync::Mutex<Option<(cudarc::driver::PinnedHostSlice<u8>, usize)>>,
}

impl UploadRing {
    const RING: usize = 128 << 20;
    const RING_MAX: usize = 32 << 20;

    pub(crate) fn new() -> Self {
        Self {
            on: !std::env::var("LONGLIVE_CUDA_NO_PIN").is_ok_and(|v| v == "1"),
            buf: std::sync::Mutex::new(None),
        }
    }

    /// Copy `src` to `dst` on `st` (the compute stream). Returns without
    /// waiting when the ring takes it; otherwise the copy is waited for.
    pub(crate) fn htod(
        &self,
        ctx: &Arc<cudarc::driver::CudaContext>,
        st: &Arc<CudaStream>,
        dst: u64,
        src: &[u8],
    ) {
        if src.is_empty() {
            return;
        }
        if self.on && src.len() <= Self::RING_MAX {
            let mut g = self.buf.lock().unwrap();
            if g.is_none() {
                // SAFETY: every slot is written before a copy reads it.
                if let Ok(b) = unsafe { ctx.alloc_pinned_with_flags::<u8>(Self::RING, 0) } {
                    *g = Some((b, 0));
                }
            }
            if let Some((buf, used)) = g.as_mut() {
                if *used + src.len() > Self::RING {
                    // Every copy out of the ring was queued on this stream.
                    st.synchronize().expect("sync");
                    *used = 0;
                }
                let off = *used;
                let slot = &mut buf.as_mut_slice().expect("pinned")[off..off + src.len()];
                slot.copy_from_slice(src);
                *used = (off + src.len()).div_ceil(256) * 256;
                // SAFETY: the slot is not rewritten until the stream has been
                // synchronised at the next wrap, after this copy completed.
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(dst, &*slot, st.cu_stream())
                        .expect("upload")
                };
                return;
            }
        }
        // SAFETY: `src` outlives the copy: the stream is synchronised before returning.
        unsafe {
            cudarc::driver::result::memcpy_htod_async(dst, src, st.cu_stream()).expect("upload")
        };
        st.synchronize().expect("sync");
    }
}

/// A timing event on the compute stream ([`Backend::mark`]).
pub struct CuMark(cudarc::driver::CudaEvent);

impl CuMark {
    pub(crate) fn record(st: &Arc<CudaStream>) -> Option<Self> {
        st.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .ok()
            .map(Self)
    }
}

impl longlive_core::backend::Mark for CuMark {
    fn done(&self) -> bool {
        self.0.is_complete()
    }
    fn wait(&self) {
        self.0.synchronize().expect("event");
    }
    fn secs_since(&self, earlier: &dyn longlive_core::backend::Mark) -> Option<f64> {
        let e = earlier.as_any().downcast_ref::<CuMark>()?;
        e.0.elapsed_ms(&self.0).ok().map(|ms| ms as f64 / 1e3)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    /// Needs libnvrtc only (no GPU): `pip install nvidia-cuda-nvrtc-cu12` and
    /// point `LD_LIBRARY_PATH` at it. Skipped when NVRTC cannot be loaded.
    #[test]
    fn kernels_compile_for_ampere_ada_and_blackwell() {
        for arch in ["compute_80", "compute_89", "compute_100", "compute_120"] {
            match std::panic::catch_unwind(|| super::compile_kernels(arch)) {
                Ok(Ok(_)) => {}
                Ok(Err(e)) => panic!("{arch}: {e}"),
                Err(_) => {
                    eprintln!("skipping: libnvrtc not loadable");
                    return;
                }
            }
        }
    }

    /// The start-up path: a CUBIN per real architecture (no GPU needed).
    #[test]
    fn kernels_compile_to_cubin_for_ampere_ada_and_blackwell() {
        for sm in ["sm_80", "sm_89", "sm_100", "sm_120"] {
            match std::panic::catch_unwind(|| super::compile_kernels_cubin(sm)) {
                Ok(Ok(_)) => {}
                Ok(Err(e)) => panic!("{sm}: {e}"),
                Err(_) => {
                    eprintln!("skipping: libnvrtc not loadable");
                    return;
                }
            }
        }
    }
}
