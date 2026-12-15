# longlive-rs design

## Scope

LongLive (NVlabs) is a family of causal, few-step Wan generators that make
video of any length as a stream of blocks: each block of latent frames is
denoised in a few steps while attending to a bounded K/V cache of the clean
frames before it. longlive-rs runs that family:

- **LongLive 1.0**: Wan2.1-T2V-1.3B, the Self-Forcing rollout (3-frame
  blocks, 4 DMD steps) with a 12-frame window and a 3-frame global sink;
  interactive prompt switches recache the window under the new prompt.
  Its Infinity-RoPE variant stores keys unrotated and rotates them at their
  rank in the cache, so no position grows with the video.
- **LongLive 2.0**: Wan2.2-TI2V-5B (48-channel latents, 16× VAE), 8-frame
  blocks over a 32-frame window, 4 UniPC steps per block, multi-shot: a
  scene cut prefixes the text, pins the shot's first block as a sink and
  adds a RoPE gap φ = 8 frames per shot; I2V clamps frame 0 to the image's
  latent.
- **LongLive-Plug**: the same distillation as adapters on dense Wan DiTs.
- **Agentic LongLive**'s memory: blocks written clean into the cache before
  a shot.

and adds the long-form coherence layer described below. The runtime under
it is fastwan-rs's, forked whole (the sections after this one are its
design, with its measurements; `docs/runs/` paths there are fastwan-rs's).

## The causal rollout (`causal.rs`)

`KvCache` holds `[heads, cap · tokens_per_frame, head_dim]` per layer and
maps video frames to slots. A block reserves its slots (`begin_block`),
runs every denoising step with the same slots (each forward overwrites its
own K/V, the cache sees the block's current state, as LongLive's
`kv_cache` does with `current_start`), then one more forward on the clean
result at t = 0, output unused, leaves the clean K/V there. When
the window is full the oldest non-sink run of frames is evicted; sinks
(the global one, and LongLive 2.0's pinned shot sink) never are.

Every policy decision is a slot mapping, so all of them are checked the
same way: a PyTorch transcription of LongLive's token-buffer cache
(`global_end`, `local_end`, the pinned span, `effective_sink`) drives a
tiny diffusers `WanTransformer3DModel`, and the Rust `KvCache` +
`forward_causal` must reproduce its outputs block by block
(`make_longlive_fixture.py`, `longlive_parity.rs`: switches, Infinity-RoPE,
shots, I2V, memory). A cache bug shows up as a 1e-1 error there, not as a
subtly drifting video.

RoPE positions are `f64` and the table is built at a fractional start
(`rope_table_at`), because LongLive 2.0's shot gap φ and Infinity-RoPE's
ranks are not frame indices of the video.

**Prompt switches (1.0)** rerun the last `min(cap, done)` clean frames at
t = 0 under the new prompt (`_recache_after_switch`), so the window's K/V
match the new text before the next block; the global sink is kept unless
the recache starts at frame 0. **Cuts (2.0)** do not recache: the model was
trained to read the prefix "The scene transitions. " and the RoPE gap as a
cut, and the pinned shot sink gives the new shot its own anchor.

**Shot planning** (`script.rs`) is LongLive 2.0's `_apply_shot_durations`,
so a script means the same thing here and in the release: unsized shots
share the remaining blocks by `divmod`, a script longer than the video is
truncated, a shorter one extends its last shot.

## Long-form coherence: stories and anchor memory

LongLive keeps a shot coherent with itself; across shots it has only the
global sink (the first frames) and whatever survives in the window. Google's
coherent long-form work (Co-Director, CANVAS, A²RD) and MovieBench's
character-bank setting point at what breaks next: a character described
differently in each shot drifts, and a return to an earlier place has no
memory of it once the window has moved on. Two pieces address that,
both on mechanisms the model already has rather than new training:

1. **Entity cards as text** (`story.rs`). CANVAS keeps structured state per
   character, location and object and conditions each shot on it. The
   generator's only per-shot input is text, so the state becomes text: each
   shot's prompt is its action, then the card of every character and place
   it names, verbatim, then camera and style. The same character is always
   described with the same words (UMT5 is bidirectional, so the encoding of
   a card still depends on the text around it; the words do not drift). MovieBench
   annotations map onto the same structure (Plot → action, Characters →
   cards, fixed at a character's first appearance so their identity does
   not drift with each shot's description, Background → setting, Camera
   Motion, Style Elements), with each shot's own duration.

2. **Anchor memory** (`memory.rs`, `CausalRollout::prefill`). Agentic
   LongLive shows that LongLive 2.0 accepts memory blocks written clean
   into the cache before a shot (`write_block` / `load_blocks`: reset, one
   clean forward per block at its memory position, the shot after them with
   the cut's gap and pinned sink). A²RD's retrieve → synthesize → update
   loop decides *what* to write: before each cut the cache holds `G`, the
   video's first full block (the global anchor), and `M`, chosen by the new
   shot's characters and location against every remembered shot (location
   2, each shared character 1, ties to the most recent): interpolation to a
   place or person already shown, or, when nothing matches, the previous
   shot's last block, extrapolation. Each shot's first block (the one the
   release pins) and the latest block are remembered as they are made.

   Anchors are clean latents, not K/V: a 5B block's K/V are ~2.6 GB at
   1280×704 (K and V × 30 layers × 7040 tokens (8 frames × 22 × 40) × 3072
   × bf16), its latent ~5.4 MB (48 × 8 × 44 × 80 × f32).
   Re-deriving K/V costs one forward per memory block per cut, a fraction
   of a shot's denoising.

3. **Agentic LongLive's memory chain** (`memory_chain.rs`), for memory
   pictures (painted images, VAE-encoded into one clean block each, with
   their captions). The anchor prefill above is an approximation of it: it
   writes every block at consecutive positions 0, F, 2F… attending to all
   blocks before it. The release (`backends/longlive.py`) does otherwise,
   and this module does what it does:
   - `write_block(latent, text, position, context)` is one clean forward at
     RoPE `position` (offset 0) attending to the `context` blocks' K/V,
     which keep the positions they were written at; it returns the block's
     K/V. `load_blocks(blocks, video_start)` empties the cache, puts the
     blocks in, and generation continues at `video_start` on the clock,
     the first block at the gap φ and pinned as the shot sink.
   - The chain: `G` at frame 0; each new `M` one block after the newest
     `M` of a lower watermark, attending to `G` and the two newest of those
     (so `M` positions can run ahead of the slots they are loaded into:
     `[G, M3, M4]` holds frames written at 0, 8, 10 in slots 0–6, the video
     starting at 12); keep 4; a refinement of a watermark replaces it; a
     new `G`, or a clock that would pass the RoPE table (1024 frames)
     within the next shot, restarts the chain.
   - Routes: keep `[G, M_{i-2}, M_{i-1}]`, recall `[G, M_loc]` (`M_loc`
     rewritten at F after `G` alone, not the chain's copy), a new place
     `[G]`. Video K/V never cross shots.

   On the ring this is a slot labelling: loaded blocks are numbered from
   frame 0 in buffer order (the reference's eviction order), the video from
   `video_start` (never below the loaded frames), so "oldest unprotected
   frame" evicts exactly what the reference's roll does, the Ms first,
   then the pin reaches the front. The RoPE of a memory key is baked in at
   its write, independent of its slot. Unlike anchors, the chain keeps K/V
   (the release does): `G` and at most 4 Ms, ~2.6 GB each on the 5B at
   704p in bf16 (twice that in an f32 cache), plus any recall writes kept
   (`with_recall_cap`, 0 by default: a recall is then one forward). Held to
   a transcription of the release on the tiny model
   (`make_agentic_memory_fixture.py`, `tests/agentic_memory.rs`: `write_block`'s
   K/V and twelve chain steps, shots generated through the release's UniPC,
   at ~3e-7).

What is not done, and why: Co-Director's planning bandit and VQQA's VLM
critique / best-of-n selection need a VLM in the loop and a budget of
regenerations, which is a serving decision more than a runtime one; the
runtime already gives what they need (a seed per run, per-shot scripts, a
cheap `--synthetic` dry run). Whether the anchor memory helps on real
weights is **unmeasured**: the real-weight rounds (`docs/runs/2026-12-06-…`,
`2026-12-07-runpod-pro6000-studio`) show cuts that take and cuts that do
not with and without it, and no consistency score was computed. The
recall's weights (2 / 1) are a first guess, recorded here so a measurement
can replace them.

## LongLive-Plug and UniPC

Plug's recipe is a dense Wan DiT with two adapters merged at load, `W +=
1.0·ΔW_few + 0.5·ΔW_cfg` (`(alpha / r)·B·A`, alpha = rank unless the
adapter says otherwise), sampled with 4 UniPC steps at shift 5 and no CFG:
the CFG adapter is the distilled guidance. The merge is held to Plug's
`merge_lora.py` on tiny tensors; UniPC (order 2, bh2, flow sigmas) to the
release's `FlowUniPCMultistepScheduler`, including LongLive 2.0's fresh
scheduler per block.

## The Wan VAE decoder (`wan_vae_decoder.rs`)

TAEHV is the default decoder: a few ms a frame, but a distilled
approximation of the VAE the models were trained with. `--decoder vae
--vae DIR` (on `long`, `plug` and `serve`) decodes with the release's own
VAE, a Diffusers `vae/` tree, in either of `AutoencoderKLWan`'s layouts:
Wan 2.2's (residual up blocks with `DupUp3D` shortcuts, 12 channels
unpatchified 2×2, ×16 in space) for LongLive 2.0 and Plug on the 5B, Wan
2.1's (plain up blocks whose resample halves the width, RGB, ×8) for the
Wan 2.1 variants. The config decides; the loader checks every tensor
against `decoder_manifest`, which is diffusers' module tree for both
released configs (built on the meta device by the fixture script).

Streaming is exact, not approximate. diffusers' `_decode` already runs one
latent frame at a time through `feat_cache`: each causal conv carries the
last two frames of its input, a time upsample passes the video's first
frame through and convolves from the second on (with an empty cache, i.e.
zero padding), and `DupUp3D` drops its first `ft − 1` frames on the first
chunk only. That cache is the whole state, so `VaeStream` carries it from
block to block and any split of the latent frames decodes to the one-shot
frames bit for bit (`streamed_decode_equals_one_shot`: 3 + 3, 1 + 2 + 3,
2 + 4, six singles). The first latent frame of a video gives 1 frame, every
later one 4, as TAEHV does.

The decoder takes the rollout's latents as they are (normalised, DiT
space). Two folds at load keep the device path to the existing ops:
`z = zn / (1 / std) + mean` goes into `post_quant_conv` (`W·diag(std)`,
`b + W·mean`, in f64), and `conv_out`'s rows are permuted from diffusers'
unpatchify order to `pack_rgba8`'s pixel shuffle and scaled to
`(x + 1) / 2`, so a block packs to 8-bit RGBA on the device and goes
through the upscaler and the Y4M / JPEG paths unchanged. `pack_rgba8`'s
clamp to `[0, 1]` is diffusers' `clamp(-1, 1)`.

The ops are the encoder's (`conv3d`, `channel_norm`, `attn_wide` for the
1024-wide (2.2) / 384-wide (2.1) single-head mid attention) plus the
existing `conv2d` with its ×2 upsample in the address math (`Resample`'s
nearest ×2 + 3×3) and one new op, `dup_up3d`: the inverse of `avg_down3d`'s
space-to-depth, each value repeated `repeats` times, the first `drop`
frames skipped, plus an optional residual, which is `DupUp3D` and the up
block's sum in one pass. The time conv's `c → 2c` output on a frame-major
`[t, 2c, h, w]` buffer already is the interleaved `[2t, c, h, w]`, so the
interleave costs nothing.

Held to diffusers 0.43.0 / torch 2.15 on tiny random-weight models of both
layouts with randomised norms and biases
(`make_wan_vae_decoder_fixture.py`, `tests/wan_vae_decoder.rs`): 1, 4 and
6 latent frames at ≤ 2.2e-6 (2.2) / ≤ 5.5e-6 (2.1) on the CPU.

## Inherited from fastwan-rs

fastvideo-rs runs ~30 model families on datacenter GPUs, with every
experiment kept behind an env flag. fastwan-rs kept one path, FastWan 2.1
1.3B, so each op could be a single fused kernel with no branches for other
models; longlive-rs adds back exactly what LongLive needs (UniPC, CFG, I2V
conditioning, the Wan 2.2 5B shapes) on those kernels. Everything below is
fastwan-rs's design and measurements.

## The op vocabulary

`longlive_core::Backend` has 13 compute ops. Each is one kernel on a GPU.

| op | what it fuses |
|---|---|
| `linear` | GEMM + bias + optional GELU-tanh; row offsets so the FFN runs in token chunks |
| `layer_norm` | LN + AdaLN modulation |
| `residual_norm` | `h += a·gate` (in place) + LN + affine or AdaLN |
| `gate_residual` | `h += ffn·gate` |
| `head_split` | q/k RMSNorm across heads + RoPE + `[S, H·d] → [H, S, d]` |
| `attention` | flash attention (online softmax, no S×S matrix), writes merged heads |
| `patchify` / `unpatchify` | Conv3d(1,2,2) as a gather, and its inverse |
| `dmd_step` | `x0 = x − σv`, re-noise |
| `conv2d` | implicit GEMM, with the concat and the ×2 upsample done in the address math |
| `tanh_clamp` | TAEHV input clamp |

A Wan block is 14 dispatches: 1 norm, 1 QKV GEMM, 3 head splits, 1
attention, 1 GEMM, 1 residual+norm, 1 GEMM + 1 head split + 1 attention +
1 GEMM (cross), 1 residual+norm, 2 FFN GEMMs per chunk, 1 gated residual.

Work done once instead of per step or per block:

- **Timestep conditioning on the host.** Only 3 timestep values exist. The
  sinusoid → MLP → `time_proj` → `+ scale_shift_table` chain is a few
  mat-vecs per step on the CPU, and the GPU gets finished `[6, dim]` tables.
- **Cross-attention K/V once per prompt.** The text projection and all 30
  blocks' K/V depend only on the prompt; they are computed once and reused
  by all 3 steps.
- **Fused QKV and KV weights**, so one GEMM replaces three (or two).
- **RoPE table at `d/2`.** Both members of a rotated pair share one angle.

TAEHV rewrites (exact; `chunked_decode_equals_one_shot` and the backend
checks cover them):

- TGrow (a 1×1 conv) runs *before* the ×2 upsample. A pointwise op commutes
  with nearest upsampling, so this does ¼ of the work.
- The upsample is folded into the next 3×3 conv's addressing, so the ×2
  tensor never exists in memory.
- The MemBlock `cat([x, past])` is read from two buffers by the conv.
- Chunked decoding carries each MemBlock's last input frame, so memory
  stays constant whatever the clip length.

## Verified, and how

| claim | evidence |
|---|---|
| Wan DiT = Diffusers `WanTransformer3DModel` | one forward on tiny random weights, rel 3.7e-7 (`longlive-model/tests/hf_parity.rs`, diffusers 0.42) |
| UMT5 encoder = transformers `UMT5EncoderModel` | tiny random weights, rel 1.5e-6, reference run padded + masked as WanPipeline does it, Rust run on the real tokens only (`longlive-text/tests/hf_parity.rs`, transformers 5.22) |
| a real FastWan clip looks right | yes: coherent, on-prompt 480p clips from the real checkpoint (`docs/runs/2026-11-03-vast-4090/*.mp4`) |
| WebGPU kernels = CPU reference | 25 checks in `longlive-model::check`, worst rel. error 2.6e-4 (f16 weights), on wgpu/naga + lavapipe; 18 kernel checks in the test page on Chrome/Dawn + SwiftShader |
| tiny DiT 3 DMD steps, WebGPU vs CPU | rel 1.6e-4 |
| FFN chunking and TAEHV chunking change nothing | CPU tests, < 1e-6 |
| CUDA kernels compile | NVRTC 12.9, compute_80/89/120, in `cargo test` when libnvrtc loads |
| CUDA results | all 27 checks pass on an RTX 4090 (`docs/runs/2026-11-03-vast-4090`) |
| WebGPU on a real GPU | all checks pass on the 4090 through NVIDIA Vulkan |
| speed | RTX 4090, 832×480×81, CUDA: 1.35 s per DMD step with VSA (2.48 s dense), **6.9 s per clip** with TAEHV. WebGPU: 12.9 s per step with VSA, **42.7 s per clip** (`docs/runs/2026-11-03-vast-4090-webgpu-perf`) |
| VSA = fastvideo-rs's host reference | CPU path is that oracle; wgpu and CUDA match it on 3 grids (rel ≤ 6e-7 / 5e-3) and end to end on a tiny model, on an RTX 4090 |

## Cost model (480p, 81 frames, 32,760 tokens)

Per DiT forward:

- GEMMs: `30 · 2 · S · (6d² + 2·d·ffn)` ≈ **82 TFLOP**
- self-attention: `30 · 4 · S² · d` ≈ **198 TFLOP**
- cross-attention: ≈ 3 TFLOP

So a clip is ~850 TFLOP with dense attention, and 70% of that is
self-attention. That drives the next steps:

1. ~~**Tensor-core attention on CUDA.**~~ Done (`fw_attention_mma`, bf16
   `mma.sync` m16n8k16, FlashAttention-2 structure): 137 → 2.9 s per 480p step
   on an RTX 4090.
2. ~~**Video sparse attention (VSA).**~~ Done, on all three backends, the
   default for FastWan: 1.83× on the CUDA denoise (2.48 → 1.35 s per step).
3. **WebGPU throughput.** Unrolling the register blocks (named vec4
   accumulators instead of arrays, which NVIDIA's Vulkan compiler kept in
   local memory) took the GEMM to ≈ 11.6 TFLOP/s and a VSA 480p step from
   83 s to 12.9 s (`docs/runs/2026-11-03-vast-4090-webgpu-perf`). Bigger
   tiles alone were 38% slower. f16 math with `shader-f16` is implemented and
   opt-in: same output (43.8 dB PSNR) but 8.5% slower on a 4090, where f16
   has no rate advantage; it awaits an AMD / Intel / Apple measurement. Next:
   subgroups / cooperative matrices where the adapter has them.
4. **AMD fast path.** WebGPU (Vulkan) already runs on AMD. A HIP backend
   would be a mechanical port of `kernels.cu` (hipRTC + hipBLASLt) for ROCm
   cards.

## Other known gaps

- UMT5 is about 4.6 GMAC per prompt token over 11.4 GB of bf16 weights.
  On the CPU it is bound by memory bandwidth: ~20 s for a 100-word studio
  prompt on the RTX PRO 6000 pod's host
  (`longlive-studio/docs/runs/2026-12-07-runpod-pro6000-production`), so
  `serve` moves the projections (9.3 GB) to the GPU when there is room
  (`DeviceUmt5`, `--text-device`; ~1.1 s a prompt there, and the
  2026-12-07 production re-filmed at 0.52× real time instead of 0.14×,
  `…/2026-12-08-runpod-pro6000-refilm-gpu-text`); the host keeps the 2.1 GB embedding table
  (a row per token), the norms and the relative-bias attention, which a
  ≤ 512-token prompt makes cheap, and the f32 residual stream. `long` /
  `encode` still run it on the CPU. Wan's ftfy text fixing is not ported; whitespace and HTML
  entities are cleaned.
- On CUDA the latents are bf16; FastVideo keeps them f32. Move `dmd_step`'s
  state to f32 if the 3-step drift shows.
- `linear`'s bias/GELU on CUDA is a second pass; cuBLASLt epilogues would
  fuse it.
- TAEHV allocates per chunk; a buffer pool would remove that churn.
- The Wan VAE decoder (`--decoder vae`) has not run on a GPU or on real
  weights: it is held to diffusers on tiny models and to the CPU on lavapipe
  only. It runs one latent frame at a time like diffusers, which costs
  launches; batching the frames of a block through the non-causal parts is
  the obvious next step once it is measured. It decodes on the rollout's
  stream, after each block: overlapping it on a second stream (as
  `DeviceUmt5` does for the text encoder) is not done.

## Weight quantization

`--weights int8` stores the block linears (97% of the DiT) as symmetric int8
with an f32 scale per 128 input columns. It is weight-only: activations keep
the backend's precision, and every backend computes `Σ x·(q·s)` with `q·s`
formed in f32, so the CPU's dequantized weights are an exact reference. WebGPU
unpacks codes inside the GEMM's tile load; CUDA expands one weight at a time
into a bf16 scratch and keeps cuBLAS. Measured on a 4090: −1.3 / −1.5 GB of
VRAM, no speed change (the GEMMs are compute bound at 32k tokens), and a
smaller output change than the bf16-vs-f32 backend gap.

Pruna was considered and not adopted: it transforms PyTorch modules at run
time, its distillers cover text-to-image and text-to-text only, and its
step caches (FasterCache, PAB) target 30–50-step samplers, not 3 DMD steps.
Its HQQ quantizer remains the candidate for an offline int4 export if int8
is not small enough.

4-bit (HQQ ported, groups 32–128, FFN-only) gives weight SNR 20–22.5 dB vs
int8's 43.6, and every variant changes the sample a seed produces, without
visible artifacts (`docs/runs/2026-11-03-vast-4090-int4`). It is kept for the
browser download: `longlive quantize` writes one safetensors file with packed
codes plus f16 scales / zeros (format in `export.rs`), loaded as is by every
backend (real int4 GEMMs: WebGPU unpacks nibbles in the tile load, CUDA
dequantizes into the bf16 scratch). int4-hqq-g64-ffn is 1.18 GB; measured in
`docs/runs/2026-11-03-vast-4090-q4-store`.

Next for the browser: a wasm build that reads this file, and a text-encoder
plan (UMT5-XXL is 11 GB).

### Block-scaled formats: MXFP8 W8A8, NVFP4 W4A4 (h3-rs's)

`--weights mxfp8 | nvfp4 | nvfp4-a16` quantize the block linears at load,
the 8-bit and 4-bit formats NVIDIA's LongLive release runs in. The format
code is h3-rs's (`quant/blockfp.rs`), with its semantics and tests:

- MXFP8: E4M3 codes, one E8M0 scale per 32 input columns, stored in
  cuBLASLt's `VEC32_UE8M0` swizzle (`mx_scale_offset`: 128-row × 4-group
  tiles). W8A8: every GEMM call rounds its activations the same way, per
  row and 32-column block (`Mxfp8::round_rows`: bf16 first, the device's
  storage, then the block's E8M0 and E4M3 codes, decoded again).
- NVFP4: E2M1 codes two per byte, one E4M3 scale per 16 columns, one f32
  tensor scale `alpha`. Made here with the recipe the activations use: the
  tensor's maximum gives `encode = 2688 / amax` (6 · 448), each 16-block
  `e4m3(amax_b / 6 · encode)` and `e2m1(v · (encode / scale))`
  (`nvfp4_block` fixes the f32 operations and their order; every kernel
  repeats them with correctly rounded divisions, `__fdiv_rn` on CUDA,
  `div_rn` in WGSL, since NVIDIA divides through a reciprocal). W4A4
  (`nvfp4`) takes one tensor scale per GEMM call from the activations'
  maximum (`Nvfp4::round_rows`); W4A16 (`nvfp4-a16`) leaves them alone.
  `first_high` is ComfyUI's nibble order, read by every backend.

Which linears: every block's self- and cross-attention q / k / v / o and
the FFN up / down, in every block (no bf16 edge blocks, unlike h3-rs's
recipe: LongLive's DiTs have no calibrated edge blocks, and a few-step
causal rollout has no long ladder to accumulate error over). The patch and
text / time embedders, the AdaLN projection and the head stay native. A
linear whose input width does not tile (32 / 16) stays native too
(`WeightQuant::for_cols`); every real Wan width tiles. LoRAs merge in f32
before the quantization (`lora::Merged` is the weight source the loader
quantizes), so an adapter changes the codes rather than being rounded
away after them. The fused QKV / KV are quantized as one tensor: one NVFP4
alpha per GEMM. The FFN runs in token chunks, so a W4A4 tensor scale is
per chunk, on the CPU reference as on the GPUs.

Backends: the CPU dequantizes the weight and rounds the activations with
the oracles before its f32 GEMM. WebGPU keeps the codes on the device
(decoded in the GEMM's `load_w`, scales row-major, NVFP4's alpha in the
uniform block) and rounds the activations into a scratch copy
(`mx_act.wgsl`; `nv_amax.wgsl`, a tree of passes with no atomics, then
`nv_act.wgsl`). CUDA on sm_100+ runs cuBLASLt's block-scaled GEMMs (FP8
with `VEC32_UE8M0`, FP4 with `VEC16_UE4M3` and alpha / beta as device
pointers, so the activations' maximum never reaches the host), bias and
tanh-GELU in the epilogue; the first call of a shape times the heuristic's
candidates (`LONGLIVE_CUDA_LT_NTH=i` pins one) and, for MXFP8 shapes with
n ≥ 16384, whole against two row slices (`mx_choice`, a 10 % margin;
`LONGLIVE_CUDA_MX_SPLIT{,_MIN}`). Older cards, declined shapes and
`LONGLIVE_CUDA_NO_FP8=1` expand the weight into the bf16 scratch and round
the activations into bf16 (exact for MXFP8: E4M3 × 2^e is a bf16 value;
NVFP4's tensor scale rounds once more).

`longlive quantize` writes none of these formats; the weights are
quantized from the bf16 checkpoint at every load, except the NVFP4
release's stored FourOverSix codes (below), which load as they are. Not yet
run on a GPU.

### The LongLive 2.0 NVFP4 release

NVIDIA's `Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S4` (rev 427ffb75) and
`-S2` (rev 9ab6c9c7), NVIDIA Open Model License, are LongLive 2.0 (Wan2.2-
TI2V-5B, its rank-128 LoRA merged) trained for NVFP4 W4A4 at 4 and 2 UniPC
steps, with a 4-bit K/V cache. Each repo has `model_te.pt` and `model_4o6.pt`.
What follows is read from NVlabs/LongLive 9fc80b2 (`LongLive2.0/`:
`utils/quant.py`, `utils/nvfp4_checkpoint.py`,
`scripts/save_merged_nvfp4_generator.py`, `fouroversix/`, `wan_5b/modules/
causal_model.py`, `pipeline/causal_diffusion_inference.py`,
`utils/kernel/kv_dequant_cuda.cu`, `configs/nvfp4/*.yaml`) and
TransformerEngine 61ba2b3 (`common/cast/nvfp4/core_nvfp4.cuh`,
`quantize_transpose_nvfp4.cuh`). Nothing of it is run here; the fixtures
transcribe it (`scripts/reference/make_nvfp4_release_fixture.py`,
`make_kv4_rollout_fixture.py`).

**What is quantized.** `quantize_model_with_filter` with the default filter:
every block `nn.Linear` (self- and cross-attention q / k / v / o, `ffn.0`,
`ffn.2`), each module with its own tensor scale; the patch, text and time
embedders, `time_projection`, the head and the norms stay bf16. Our fused
QKV / KV are three / two release modules: the loader quantizes each part on
its own and stacks them, keeping one alpha per part (`Nvfp4::row_alpha`);
the GEMM runs per part (cuBLASLt: one FP4 GEMM per part, its alpha pointer
the activation scale times the part's; the emulation and WebGPU scale rows
by their part's alpha). The activation is rounded once for the fused GEMM,
as the release rounds the same input once per module, with the same
maximum.

**TransformerEngine (`model_te.pt`, `--weights nvfp4-te`).** The export
saves the merged generator in bf16 (`checkpoint_format
longlive_generator_merged_bf16`; a TE `state_dict` is not packed NVFP4) and
TE quantizes it at load. `_build_te_recipe` makes `NVFP4BlockScaling` with
2-D weight blocks off (1×16 everywhere), no RHT and round to nearest; TE
does not implement FourOverSix's `mse` rule (the code warns and uses its
static recipe). Per tensor (weight at load, activation per GEMM call): `S_enc
= min(2688 / amax, FLT_MAX)` (1 when amax or S_enc is 0), `S_dec = (float)
(1.0 / S_enc)` in double, which is the correctly rounded f32 reciprocal; per
16 values `scale = e4m3(bmax · (S_enc · f32(1/6)))`, `inv = min(1 / (scale ·
S_dec), FLT_MAX)`, `code = e2m1(x · inv)`, round to nearest even
(`Fp4Recipe::Te`, `fp4_block`). The quantize kernels are not built with fast
math. Older TE versions may order these multiplications differently.

**FourOverSix (`model_4o6.pt`, stored; `--weights nvfp4-4o6` makes the same
at load).** The export materializes `quantize_to_fp4` with
`weight_scale_rule: mse` and drops the bf16 weight. Each module keeps
`quantized_weight_values` (U8 `[rows_p, cols_p / 2]`, element 0 in the low
nibble), `quantized_weight_scale_factors` (E4M3 in torchao's `to_blocked`
order = `Nvfp4::swizzled_index`), `quantized_weight_amax` (f32 `[1]`),
`quantized_weight_metadata` (I32 `[rows, cols, rows_p, cols_p]`, rows padded
to 128, columns to 64; Wan2.2-5B's shapes need neither) and its bf16 bias;
`quantized_weight_transposed_*` exists only for backward and is not saved.
The rule, from the CUDA kernel (`Fp4ArrayQuant`, no fast math, so nvcc
contracts `err += d * d` into an FMA): `enc = 1536 / amax` (E4M3 capped at
256 for the 4 / 6 choice), `dec = (float)(1.0 / enc)`; per 16 values `high =
bmax / 6 · enc`, candidates `e4m3(high · 1.5)` (scale for a maximum of 4)
and `e4m3(high)` (6); each candidate's codes `e2m1(x · min(1 / (dec ·
scale), FLT_MAX))` and error `Σ fma(d, d)` over `d = ((q · scale) · amax) /
1536 − x` in order; the 4-candidate wins only if strictly smaller. A zero
tensor writes nothing (zero codes and scales). Activations use the same
rule (`model_quant_activation_scale_rule: mse`) with one maximum per module
call (`Fp4Recipe::FourOverSix`, `round_rows_with`). The Python reference
path of `fouroversix` differs from its CUDA kernel (no FMA; zero codes where
a scale rounds to 0), and the release runs the kernel. The converter keeps
the stored bytes as `<module>.weight.nvfp4` / `.nvfp4_scale` /
`.nvfp4_amax` / `.nvfp4_shape` (`SafetensorsDir::stored` → `Stored::Nvfp4`,
alpha = `dec`), never re-quantized. `QuantizedTensor.dequantize`'s `values ·
scale · amax / 1536` order is not the GEMM's and is not used.

**The 4-bit K/V cache (`kv_quant: true`, `--kv-quant`).** The pipeline
allocates `max_blocks = cache / block_token_size` slots per layer, each a
FourOverSix tensor `(block_token_size · heads, 128)` with `block_token_size
= num_frame_per_block · frame_seq_length` (8 frames). After every forward
(each denoising pass and the clean pass), each 8-frame chunk of the new
RoPE'd keys (`key_to_cache`) and of the values is quantized with the `mse`
rule into slot `local_start / block_token_size + i`, one maximum per chunk
(rows token-major, `token · heads + head`). The roll copies whole slots.
Every forward decodes the cache (`dequantize_kv_cache`; the fused CUDA
kernel's `(e2m1 · scale) · (amax · f32(1 / 1536))` to bf16) and inserts its
own new keys / values unquantized over its range, so a block attends to
itself at full precision and to the past through 4 bits. Cross-attention is
not quantized. The I2V config keeps whole 8-frame blocks (frame 0 clamped),
so no forward writes a partial slot.

Here (`CausalConfig::kv_quant`, `KvCache` with a `Kv4Cache`): per layer K
and V are `Kv4Layout` word buffers over `[heads, cap · tpf, head_dim]`
(codes 8 per word, E4M3 scales 4 per word, one f32 amax per cache row, the
maximum of the row's chunk), so the ring's slots move nothing. A forward
writes its raw K / V into one shared scratch pair (in the cache's layout),
quantizes each `block_frames` chunk of the forward into its slots
(`Backend::kv4_store`: the chunk's maximum over every head, then
per 16-value block the release's rule on bf16-rounded values), decodes every
other valid slot into the scratch (`kv4_load`) and attends there. Window
cache only (MemRoPE and Infinity-RoPE rotate cached keys), `head_dim % 64 ==
0`; the Agentic memory chain's `KvBlock`s refuse it. On Wan2.2-5B at 704p
(880 tokens a frame, 32 frames, 30 layers, 24 × 128) a bf16 cache is 10.4
GB; the 4-bit one is 2.9 GB plus a 0.35 GB scratch (arithmetic, not
measured). Held to the release: `kv4_release.rs` (one block bit for bit,
and a rollout with cuts, pins and the roll against the transcription at
1e-6; the plain cache misses it by 3e-2) and `check` (`kv4_store` /
`kv4_load` at head_dim 64 / 128, a tiny LongLive 2.0 rollout per backend).

**Schedules.** `configs/nvfp4/inference_nvfp4.yaml`: Wan2.2-TI2V-5B, shift 5,
8-frame blocks, local attention 32, sink 8, UniPC, guidance 1, multi-shot
sinks with RoPE offset 8, `kv_quant` with `kv_quant_scale_rule: mse`,
`merge_lora: false` (the LoRA is merged in the checkpoint), 384 latent
frames at 1280×704. S4 samples 4 steps, S2 2. The repository's default is
TE with `model_te.pt`; the S2 card runs `model_quant_use_transformer_engine:
false` (FourOverSix, `model_4o6.pt`). NVIDIA quotes 29.7 (S4) and 45.7 (S2)
FPS on GB200, not measured here. Variants `longlive2-nvfp4-s4` / `-s2`
(`CausalConfig::longlive2_nvfp4`): no LoRA, `--kv-quant auto` = on, and
`--weights native` = the release's own (stored codes for a converted
`model_4o6.pt`, `nvfp4-te` for `model_te.pt`).

**Backends.** The CPU is the oracle (`fp4_global` / `fp4_block`, exact f32
operations). WGSL (`fp4.wgsl`, shared by `nv_act.wgsl` and the `kv4_*`
shaders) and CUDA (`fw_nv_quant` with a recipe id, `fw_kv4_{amax,store,
load}`) repeat the order with correctly rounded divisions; the reciprocals
of 1.0 / enc in double become `div_rn(1, enc)`, which is the same f32.
WGSL's `fma` is not required to fuse; every implementation we know fuses
it, and lavapipe passes. cuBLASLt runs the FP4 GEMMs on sm_100+; others
expand the weight and round the activations into bf16.

**Not checked against the release on a GPU.** Whether TE computes its GEMM
alpha (`S_dec,x · S_dec,w`) in the same rounding as ours; the per-part
cuBLASLt GEMMs (compiled, never run); an explicit `--ffn-chunk` (or a
backend's buffer cap) gives each FFN chunk its own activation maximum where
the release has one per call; the S2 checkpoint's own activation rule is
assumed to be the config's `mse`.

GPU round (RTX PRO 6000 Server Edition; the HF repos as-is on the EU
volume):

```sh
W=/workspace/weights
for v in s4 s2; do for f in 4o6 te; do
  python3 -I scripts/convert_longlive.py $W/longlive2-5b-nvfp4-$v/model_$f.pt \
    /root/m/ll2-nvfp4-$v-$f.safetensors --license "NVIDIA Open Model License"
done; done
longlive check --backend cuda            # the NVFP4 release cases included
LONGLIVE_CUDA_NO_FP8=1 longlive check --backend cuda
common="--backend cuda --tae $W/longlive-rs/taew2_2.safetensors \
  --text-encoder $W/wan22-ti2v-5b/text_encoder \
  --tokenizer $W/wan22-ti2v-5b/tokenizer/tokenizer.json --frames 509"
for v in s4 s2; do
  longlive long $common --variant longlive2-nvfp4-$v \
    --transformer /root/m/ll2-nvfp4-$v-4o6.safetensors --prompt "…" --out $v-4o6.y4m
  longlive long $common --variant longlive2-nvfp4-$v \
    --transformer /root/m/ll2-nvfp4-$v-te.safetensors --prompt "…" --out $v-te.y4m
  longlive long $common --variant longlive2-nvfp4-$v --kv-quant off \
    --transformer /root/m/ll2-nvfp4-$v-4o6.safetensors --prompt "…" --out $v-4o6-bf16kv.y4m
done
```

Record per run: fps (denoise and decode per block), peak memory with and
without `--kv-quant`, `LONGLIVE_CUDA_LT_NTH` pinned against unpinned, and a
side-by-side with the release (`release_side_by_side.py` with its NVFP4
config) where TE / FourOverSix are installed.

## 8-bit attention (`--attn8 qk8 | pv8`, h3-rs's `--qk8` / `--pv8`)

`longlive_core::attn8` is h3-rs's dense recipe without its causal mask and
GQA (Wan has neither), the oracle every backend is held to:

- INT8 Q·Kᵀ (SageAttention): per head, Q in 64-row tiles with one scale
  `max|q| / 127` each; K shifted by its per-channel mean over the keys
  attended (a per-query constant, so softmax does not see it, while the
  8-bit rounding no longer spends its range on a channel offset) and
  rounded in 64-row tiles with `max|k − mean| / 127`. Codes are
  `round_ties_even(x · (1 / scale))` clamped to ±127, the kernels' form
  (`x / scale` differs in the last bit now and then, and a code flip moves
  a score). `attn_qk8_round` returns `code · scale` copies, so INT8 Q·Kᵀ is
  `attention(q', k', v)`.
- FP8 P·V (SageAttention2): V minus its per-channel mean as E4M3 codes with
  one scale `max|v − mean| / 448` per head; scores in log2 units; the row
  maximum rounded up to an integer, so a kernel's running maxima are
  integers too and every rescale is an exact power of two, which makes the
  E4M3 rounding of P at any chunk equal the oracle's rounding at the final
  maximum (E4M3 rounding commutes with powers of two in its normal range);
  `p = exp2(s − ⌈m⌉ + 6)` (every weight down to 2⁻¹² of the row's largest
  is normal) rounded to E4M3 for the product and exact for the
  denominator; `o = Σ p₈ v₈ · scale / Σ p + mean`.

It applies to the DiT's self-attention only (`WanDit::set_attn8`): the
dense path and the K/V-cached path of a rollout. Cross-attention to the
512 text rows and VSA layers are unchanged (h3-rs's VSA fine-stage
variants are not ported). Over a cache, the means and scales are taken
over exactly the rows attended: the cache's valid frames, the block's own
just stored among them, whatever the memory policy put there (a rolling
window, MemRoPE's rotated scratch, a pinned sink), so they follow the
cache as it fills and rolls. A 16-bit cache is read as stored (f16 values),
as the f32 recipe would read them.

Backends:

- CPU: the oracle; `attention_kv_qk8` packs the valid rows of each head.
- WebGPU, an emulation: `attn_qk8.wgsl` computes the means, scales and
  rounded copies (and V's E4M3 codes) exactly as the oracle, reading K / V
  in place from a strided cache, f32 or f16 pairs, with correctly rounded
  divisions (`div_rn`) for the scales; INT8 Q·Kᵀ then runs the exact flash
  kernel on the copies, FP8 P·V `attn_pv8.wgsl`, a two-pass kernel with one
  workgroup per (query row, head), a thread per channel and the keys in
  chunks of 128 summed in the oracle's order (head dims past 128 run the
  host oracle). It is a conformance path, not a fast one.
- CUDA: h3-rs's `attn_mma2` body in dense mode (`attn8.cu`, appended to
  `kernels.cu`): 128 query rows per block, 32-key chunks double-buffered
  with cp.async, Q's int8 A fragments resident, K staged as int8 rows
  (16-byte chunks swizzled by the row) and `mma.s8` m16n8k32 steps scaled
  by the two tiles' scales; with FP8 P·V, V is transposed once per call
  into `[d][keys]` with each 32-key chunk in the mma B-fragment key order
  (`fw_attn_v8`), so the P·V half is one k32 `mma.e4m3` per 32 keys fed by
  `ldmatrix.x2`, P packed by `cvt.rn.satfinite.e4m3x2`. The per-head means
  are a two-stage fixed-order sum (`fw_attn_kmean{,2}`), the codes and
  scales `fw_attn_qk8_quant`, `fw_attn_v8_max`. Head dims 64 and 128 (every
  Wan DiT is 128); other head dims, cards before sm_80 and
  `LONGLIVE_CUDA_SCALAR_ATTN` run the host oracle. sm_80 – sm_86 have no
  FP8 tensor cores: `pv8` warns once and runs INT8 Q·Kᵀ with bf16 P·V
  (`Backend::pv8_native` tells the checker). CUDA's caches are packed
  (`kv_caps` is neither), so the cached path is the dense kernel over the
  packed valid rows.

The checker (`attn8_ops`, `attn8_models`): the ops dense and over caches
(strided, 16-bit) with K and V carrying a channel offset, and a d = 64
tiny DiT, rolling-cache and MemRoPE rollout with each recipe. As in
h3-rs, the inputs are bf16-representable (the device rounds uploads to
bf16, and an E4M3 code of an f32 value and of its bf16 rounding differ now
and then) and the FP8 cases take the oracle's slack: the P roundings within
2⁻¹⁴ (relative) of an E4M3 boundary, where a kernel's own `exp2` may land
on the other side. On the RTX PRO 6000 Server Edition (600 W,
595.112.07) the CUDA kernels pass the checker and LongLive 2.0's 509 frames
at 1280×704 take 39.3 s in bf16, 35.4 s with `qk8`, 32.5 s with `pv8`,
clean (`docs/runs/2026-12-08-runpod-pro6000-suite`).

## TriAttention KV compression (`--kv-compress`, `longlive_core::triattn`)

TriAttention (Mao et al., arXiv 2604.04921; `WeianMao/triattention`,
`longlive/kv_compression.py`, Apache-2.0) prunes LongLive 1.0's
local-attention window to a token budget without a forward pass: every
cached key is scored against the model's calibrated mean query per layer,
head and RoPE frequency pair, by trigonometry alone. The port keeps the
reference's semantics and holds them to the reference's own numbers:

- **Score.** For a cached key `k` at absolute position `p` (frame `f`,
  grid `(h, w)`) the RoPE is undone analytically (`k_pre = k · e^{−i·p·ω}`
  per pair, the three Wan axes with their own `ω`), `φ = arg(q̄ · conj(k_pre))`
  is the phase against the calibrated mean query `q̄`, and the score at a
  future query frame `f_end + δ` is `Σ_pairs |q̄||k| cos(δ'·ω_t + φ) + (|q| −
  |q̄|)|k|`, with `δ' = f_end − f + δ` on the temporal pairs and no offset on
  the spatial ones (a query in the same grid cell). The offsets `δ = 1, 2, 4,
  … ≤ offset_max_frames` are averaged (`mean`) or maxed. `scores_reference`
  is the oracle; `Backend::kv_tri_scores` runs it on the cache in place (one
  thread per row and head: `kv_tri.wgsl`, `fw_kv_tri_scores`; the CUDA
  kernel reads the bf16 cache, WebGPU the f32 or packed-f16 one).
- **Positions are tail-anchored.** The reference rebuilds its position state
  from scratch on every call (`_sync_position_state`): the sink rows sit at
  `0 .. sink`, every other row `i` at `global_end − (local_end − sink) + (i −
  sink)`, so the last valid row is the most recent token and the dynamic
  region counts back from it contiguously, whatever rows earlier
  compressions removed. The port repeats that (`TriScore::pos0 = global_end
  − (valid − sink)`): a kept old row is scored as if it were a recent one.
  It is the released behaviour, not a derived position, so it is copied,
  not fixed.
- **Budget.** `keep_count = min(budget, seq)`; the sink has priority over the
  tail (`keep_last_frames`), the tail over the dynamic region
  (`Budget::new`); `dynamic_keep` rows of the dynamic region survive. The
  released `triattention_120f.yaml` (sink 3, budget 9360 = half of 12 ×
  1560, keep the last 3 frames) leaves `dynamic_keep = 0`: the sink and the
  tail fill the budget and every other row goes; the interactive config
  (sink 1) keeps 3120 dynamic rows. `protect_sink: false` (a sink that can
  be pruned) is not ported: the port always protects it.
- **Ranking.** Per row the scores are normalised to zero mean and unit
  variance (population std, floored at 1e-6), then top-k per (layer, head)
  (`layer_perhead`: every layer keeps its own rows) or per head over the
  layers' mean or max (`perhead`: every layer keeps the same rows). Ties go
  to the lower index; the reference's optional 1e-6 CPU noise is not
  reproducible and not ported. The kept rows are `sink ∪ picks ∪ tail`,
  sorted; `Backend::kv_gather` compacts K and V per head into a spare
  buffer, which is swapped in (`fw_kv_gather`; an in-place gather would race
  across heads).
- **When.** After every block's clean rewrite, `maybe_compress` runs when
  `current_end_frame − last_compressed ≥ every_frames` and the cache holds
  more than the budget; after a prompt switch's recache the interactive
  recipe forces one with `current_end_frame = done` (`_recache_then_compress`).
  The recache itself follows the reference's recompute: `local_end` stays
  and the replayed tokens land in `[max(local_end − n, sink), local_end)`,
  the sink only when the recache starts at frame 0, so the last `local_end −
  write_start` of them overwrite whatever the compressions had kept there
  (a `local_start` below 0, a cache compressed below the replayed length,
  is clamped to 0: the reference would slice from a negative index).

The cache becomes a token prefix (`TriState`: `valid` committed rows, the
block appended after them until `end_block` commits it; a block that does
not fit rolls the oldest non-sink rows out, the reference's
`roll_and_insert`), attended whole, so `CausalConfig::tri` excludes MemRoPE
/ Infinity-RoPE, the 4-bit cache, pinned shot sinks and memory blocks (all
of them frame-slot machinery). `make_triattention_fixture.py` runs the
released `LongLiveKVCompressor` on a tiny random cache (four cases: both
pruning modes, both offset aggregations, both layer aggregations, with and
without a sink) and `tests/triattention.rs` holds the oracles and the CPU
ops to its raw scores (2e-5 relative), its kept rows and compacted caches
(exactly). `check` holds the device ops (f32 and 16-bit caches, both
aggregations) and two compressed tiny rollouts with switches (every block /
every other block, so the roll runs too) to the CPU. The cache bookkeeping
around the compressor (roll, recache writes, the forced compression) is
transcribed from `causal_model.py` / `patches.py` and checked GPU against
CPU, not against a PyTorch run end to end: the reference has no
single-process fixture path for it.

The released calibration (`assets/triattention/`, 30 layers × 12 heads × 64
pairs, converted torch-free by `scripts/convert_triattention_stats.py` from
the strided complex views of `calibration_stats_81f.pt`) is for
Wan2.1-T2V-1.3B only; `TriStats::check` refuses another model. Not yet run
on real weights or measured: the paper's claim is 2.5–3× faster attention
at 50 % of the window with equal video quality; here the window is 12
frames, so the saving is in the K/V-cached attention of LongLive 1.0 and
small at 480p. `--kv-compress` on `long` and `serve` is opt-in; the variant
`longlive-tri` turns it on with the released recipe and that calibration
compiled into the binary (`TriStats::longlive_1_3b`, 277 KB, also
`--kv-compress builtin`), so a studio catalog entry needs no file beside the
LongLive 1.0 weights. The budget and the rest of the recipe stay overridable
(`--kv-budget`, `--kv-compress FILE`), and the variant is otherwise
`longlive`: the same LoRA, window, switch recache and shapes.

## Scope against the LongLive releases (decided 2026-12-08)

What the LongLive repositories offer that this repo does not port, and why:

- **Sequence-parallel inference** (LongLive 2.0's `inference.yaml`
  `sequence_parallel`): the DiT's token sequence split across several GPUs
  with an all-to-all around attention (Ulysses). It is a multi-GPU
  programme; the engine here runs on one card by design (one backend, one
  stream, `serve` on one GPU of a box), and the real-weight numbers it
  reports are one-card numbers. Multi-GPU is out of scope until a one-card
  path is too slow for a wanted variant, which no measured run shows.
- **Async decoding** (`inference.streaming_vae` + `vae_device`:
  the release moves the VAE to a second device and decodes a block while
  the next denoises): on one card the GPU is busy with the denoise, so the
  decode cannot overlap with it; the kernels only serialise on the stream.
  What overlaps already is the host work: `serve` hands each block's frames
  to the JPEG thread, `long` writes Y4M while the next block's kernels run,
  and TAEHV / the Wan VAE queue the decode without waiting for the device
  (`Decoder::block`). The decode is 13–19 % of a LongLive 2.0 block on the
  Server Edition (0.34 s of 2.59 s with TAEHV, `docs/runs/2026-12-06-
  runpod-pro6000-real-weights`; the Wan VAE 107 s of a 509-frame clip,
  `…-12-08-runpod-pro6000-vae-gemm`). A second CUDA stream would only
  pay where the denoise leaves SMs idle, which the GPU-bound step does not;
  it would be measured before it was kept.
- **FP8 PTQ** (TorchAO's recipe in `configs/fp8/`): covered by `--weights
  mxfp8` (W8A8 block-scaled, cuBLASLt on sm_100+), measured and clean
  (`…-12-08-runpod-pro6000-suite`); the release's per-tensor FP8 is not
  reproduced bit for bit, since a stored FP8 file of theirs is not published.
- **LongLive-H3 and FastH3-Omni as agent generators** (Agentic LongLive's
  `backends/h3.py`, `workers/longlive_h3/`): the H3 generators are another
  model family (MiniMax-H3, audio-video, 1344×768 at 24 fps) and live in
  h3-rs, which runs `Andyson/LongLive-H3` as `h3 generate --variant
  longlive-h3` (h3-rs PR 16: the chunked sampler with exact K/V caching of
  finished chunks, held to the release at 4.6e-7). What the agent adds on
  top of that worker is the *sink layout*: memory pictures entered as short
  shots at `ref_seconds` on H3's 40-tick rotary clock, the generated media
  shifted to `video_start_seconds`, with token masks keeping a picture's
  foreground; that is an h3-rs feature (its `serve` takes `refs` for Ref2VA
  but has no `ref_seconds` / `video_start_seconds`), and the studio would
  need a second engine kind for a per-shot (not streaming) generator.
  Neither is in this repo; longlive-studio's `docs/agentic.md` keeps the
  plan.
- **Long-WAM** (the LongLive repo's robot world-action models, Apache-2.0
  checkpoints for LIBERO / RoboTwin / RoboCasa / YAM): an action-conditioned
  video model for robot policies, a different input contract (proprioception
  and actions, not prompts) and a different consumer. Out of scope for a
  video studio.

## LongLive Studio (`longlive serve`)

LongLive's point is that the video is never finished: it is generated a
block at a time and can be steered while it plays. The engine is built
around that. One engine thread owns the backend, the resident DiT (the
variant's LoRA merged at load) and TAEHV, and runs one causal rollout per
job, block by block, exactly like `longlive long` (the same `CausalRollout`
calls: recache on a LongLive 1.0 switch, a scene cut with a pinned shot
sink on LongLive 2.0, an anchor-memory prefill before a cut that returns
to an earlier shot). Before each
block it reads the job's controls: stop, extend (more blocks of the last
shot), and the first queued prompt switch whose embeddings are ready,
which rewrites the plan from that block on.

The text encoder is the slow part of a switch (UMT5-XXL: ~20 s per long
prompt on the CPU, its projections on the GPU when there is room), so it
lives on its own thread with a cache keyed by text; the
HTTP thread requests an encoding the moment a prompt arrives, and the
rollout never waits for a switch: it keeps the old prompt until the new one
is ready. The decoded block goes to a JPEG thread (parallel encoders), so
compression overlaps the next block's denoise; the page fetches JPEG
bundles, decodes a window of ImageBitmaps around the playhead and plays at
the model's frame rate, catching up to the live edge at up to 1.5× instead
of skipping frames. The HTTP thread only reads the job table, so polling
never waits on the GPU. The server binds 127.0.0.1 and answers CORS for one
origin only.

**Memory pictures.** A production's shot may carry Agentic LongLive's
pictures (`memory`: `G` with its caption, the Ms with the prompts they
were drawn from and their watermarks, and the route) as base64 PNG /
JPEGs. The HTTP thread decodes them (so a bad picture is a 400, not a
failed job) and requests their texts from the text thread like prompts; a
key the job already holds may come without its image, so the studio sends
each picture once. The engine keeps the Wan 2.2 VAE encoder resident
(`--vae DIR`, the decoder's tree; the synthetic engine builds a tiny one),
encodes a new key once into a clean block (the picture fitted to the
canvas, held 29 frames: `memory_block`) and, before the shot's first
block, runs `MemoryChain::start_shot`: whatever the route, the chain
writes what is new (`G` at 0, each M after the newest lower-watermark M)
so later Ms carry the history, then loads the route's blocks into an
emptied cache and the shot's first block runs at the gap φ, pinned. The
earlier shots' video K/V are gone, as in the release; a picture shot
after the first therefore must cut, and the anchor `recall` (a latent
prefill, the other memory) does not combine with it. The `pictures` event
records the route, the Ms written, the clock positions, `video_start` and
the encode / chain times, so a run can be read back. The 4-bit K/V cache
refuses memory blocks, so the NVFP4 variants take no pictures
(`/api/info` `pictures`). Held over HTTP on the tiny model
(`tests/serve.rs`: the chain's positions 16 / 8 / 16 for keep, drop and
recall); not yet run on real weights, and the release's gain (revisit
consistency 15 → 55 on LongStory-Online) is not yet measured here.

## Decode on tensor cores

TAEHV's convs were a scalar implicit GEMM with four integer divisions per
gathered element: 1.55 s per 81-frame 480p decode on an RTX PRO 6000.
`fw_conv2d_mma` gathers one pixel row per thread with counted (ci, ky, kx),
feeds bf16 `mma.sync` 128×64×32 tiles and prefetches the next K tile into
registers: 0.56 s, the same output to bf16 rounding (58.5 dB). fastvideo-rs
does it in 0.26 s; a double-buffered `cp.async` pipeline and channel-last
activations are the obvious next steps, but the DiT step (3.80 s) is now
the larger gap.

## The TPU backend (`longlive-tpu`, `--backend tpu`)

Google TPUs have no kernel language a Rust program can target directly; the
supported entry is XLA. `longlive-tpu` loads `libtpu.so` (the PJRT plugin
JAX and PyTorch/XLA use on a Cloud TPU VM) through the PJRT C API
(`pjrt.rs`: the slice of `xla/pjrt/c/pjrt_c_api.h` it calls, transcribed at
API 0.120, needing 0.40 or newer) and turns every `Backend` op into a small
StableHLO program (`hlo.rs` writes the MLIR text), compiled once per text
and cached. Nothing is linked at build time: the crate builds everywhere and
the plugin is found at run time (`LONGLIVE_PJRT_PLUGIN`, `TPU_LIBRARY_PATH`,
`pip install libtpu`'s `site-packages/libtpu/libtpu.so`, the loader path).
`--backend auto` picks it after CUDA when libtpu is findable and a TPU device
node exists (`/dev/accel*`, `/dev/vfio/*`), without opening it: libtpu takes
the chips per process.

Decisions:

- **Mutable buffers over immutable arrays.** A `TpuBuf` holds one PJRT
  array; an op computes the output's new contents and the handle is
  replaced. When the op also reads the old contents (row-offset writes:
  `linear`'s FFN chunks, `kv_store`, `copy`, every in-place op) that
  argument is donated (`tf.aliasing_output`) so XLA updates it in place
  instead of copying a K/V cache per call.
- **Runtime offsets.** Row offsets, cache slots and step scalars (σ, the
  lincomb coefficients, the EMA alphas) are i32 / f32 arguments, not
  constants, so one program serves every block and step of a rollout; the
  small argument arrays are cached by content. Shapes stay static (one
  program per `sk` as a cache fills, bounded).
- **bf16 activations, f32 math.** Buffers are bf16 like CUDA's; each program
  converts to f32 for norms, softmax and reductions, and the GEMMs take bf16
  operands with an f32 result (the MXU's native mode). `LONGLIVE_TPU_F32=1`
  stores f32 and asks for `precision = HIGHEST`. Tables are f32 and packed
  words u32 (an f32's bits, as the trait defines words).
- **Attention in query chunks.** XLA would materialise `[heads, sq, sk]`
  scores; at LongLive 2.0's 1280×704 blocks that is ~24 GB, so the host
  loops over query chunks sized to `LONGLIVE_TPU_ATTN_MB` (1024) of f32
  scores, each chunk one program with a runtime row offset.
- **What runs on the host.** The ops whose exact rounding recipes would need
  bit-level emulation in StableHLO (the 4-bit K/V cache, TriAttention's
  scores and gather, INT8 / FP8 attention, VSA, and the activation rounding
  of MXFP8 / NVFP4 W4A4 GEMMs) run the CPU reference on host copies and
  upload the result; `LONGLIVE_PROFILE`'s report counts them. They are
  correct and slow: the bf16 / int8 / int4 recipes with dense attention and
  either decoder never leave the device. int8 / int4 / NVFP4 weights are
  expanded to bf16 at load (the TPUs before v7 have no FP8 / FP4 MXU path).

How it is checked: `longlive check --backend tpu` on a TPU. On a Cloud TPU
v5e (`v5litepod-1`, runtime `v2-alpha-tpuv5-lite`, libtpu 0.0.21 at PJRT
C API 0.75): all 211 cases, bf16 at 3e-2 (worst 1.43e-2) and f32 at 2e-3
(worst 5.8e-4), the same worst cases as the bridge below
(`docs/runs/2026-12-13-gcp-tpu-v5e-check`). That run first segfaulted
after the last check: the client was destroyed before the programs and
buffers made from it, and libtpu was unloaded with its threads running.
Buffers, executables and events now hold an `Arc` of the client, and the
plugin is never `dlclose`d, as JAX does. Without a TPU, `cargo test -p longlive-tpu
--test check` runs the same 211-case suite with the same programs compiled
by jaxlib's CPU client (`scripts/reference/jax_bridge.py`, a child process
over a pipe; `.github/workflows/tpu.yml`): all pass, bf16 at 3e-2 (worst
1.4e-2, the NVFP4 tiny DiTs) and f32 at 2e-3
(`docs/runs/2026-12-12-sandbox-tpu-jax-bridge`). That holds the programs
and the buffer bookkeeping, not the PJRT layer or libtpu's compiler.

Known costs, unmeasured: one dispatch per op (no cross-op fusion; a traced
step would fix it), flat 1-D buffers reshaped in every program (the TPU
tiles its arrays, so a reshape can be a relayout copy), single core only
(no sharding over a slice), and the first call of every shape compiles.
The first real-weight clip (`docs/runs/2026-12-14-gcp-tpu-v5e-longlive-clip`,
the same v5e): LongLive 1.0 at 832×480, 81 frames, Wan 2.1 VAE, clean.
Once compiled, a 12-frame block takes 4.9 s to denoise and 1.7 s to
decode; the first block spent 91 s and 1040 s compiling, 1143 s of the
1183 s run. A persistent compile cache is the first fix; fusing a step's
ops into fewer programs the second.

## Reference numbers (fastvideo-rs, not this repo)

`lab/gold/fastwan21-1.3b.toml`, RTX PRO 6000 Blackwell, 832×480×81, VSA:
denoise 1.92 s, full-VAE decode 2.91 s, peak 27.1 GiB. With TAEHV and an
MXFP8 DiT: gen 2.26 s, decode 0.26 s, peak 21.5 GiB.
