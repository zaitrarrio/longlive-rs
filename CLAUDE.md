# CLAUDE.md: longlive-rs

State and invariants only; the reasoning is in `docs/design.md`.

- What this is: NVlabs LongLive (github.com/NVlabs/LongLive: LongLive 1.0,
  LongLive 2.0, LongLive-Plug, Agentic LongLive's memory) as causal Wan
  rollouts in Rust, in the layout of h3-rs and fastwan-rs. The runtime
  (`longlive-core` backend / quant / rng / export / lora / weights,
  `longlive-cpu`, `longlive-wgpu`, `longlive-cuda`, the Wan DiT, UMT5,
  TAEHV, Real-ESRGAN, `serve`, `worker`) is a fork of fastwan-rs with
  `fastwan` → `longlive` and `FASTWAN_*` → `LONGLIVE_*`; an op fix found
  here belongs upstream too. The causal machinery (`causal.rs`: K/V ring,
  sinks, MemRoPE) came from fastwan-rs's Self-Forcing path and strobe.
- One op vocabulary (`longlive_core::Backend`), four implementations. A new
  op means: CPU reference, WGSL kernel, CUDA kernel, a StableHLO program in
  `longlive-tpu` (or a host-reference fallback there, counted in its
  profile report), and a case in `longlive-model/src/check.rs`, all in the
  same change.
- The CPU backend is ground truth. GPU code is trusted only after
  `longlive check --backend <b>` passes on that hardware. 201 / 201 on the
  CPU and on lavapipe (WebGPU) at 2e-3 (the NVFP4 release's recipes, the 4-bit K/V cache and 8-bit attention included), including the LongLive cases (1.0
  switches with recache, Infinity-RoPE, 2.0 UniPC cuts with pinned shot
  sinks, I2V with CFG 3, anchor-memory prefills), the Wan 2.2 VAE
  encoder's ops and tiny model (18 cases) and the Wan VAE decoder's
  (`dup_up3d`, three tiny decoders streamed block by block: 13 cases;
  201 / 201 on CUDA, below), and the
  block-scaled formats' linears and tiny DiTs, and the 8-bit attention
  recipes' ops and tiny models (24 cases); 83 / 83 (before the VAE cases) on an RTX PRO
  6000 Server Edition (sm_120, 595.112.07) for CUDA at 3e-2 and WebGPU
  (Vulkan on the NVIDIA card, not llvmpipe) at 2e-3. Real weights run clean
  there (`docs/runs/2026-12-06-runpod-pro6000-real-weights`): LongLive 1.0
  (30 s, prompt switches, 60 s Infinity-RoPE), LongLive 2.0 (single shot,
  multi-shot cuts, stories with and without anchor memory), Plug on
  Wan2.2-TI2V-5B; and (`docs/runs/2026-12-06-runpod-pro6000-round2`) I2V,
  History Forcing (60 s, MemRoPE), Plug on Wan2.1-14B (few-step alone and
  with CFG ×0.5) and `--moviebench` (8 American Beauty shots: runs, but the
  cuts from the office set to the exteriors do not take, with or without
  memory); and (`docs/runs/2026-12-06-runpod-pro6000-plug`) Plug's CFG
  adapter alone (50 steps, guidance 1: between the base at guidance 1 and
  the guidance-5 teacher, gap ratio 0.69 on the 14B against the card's
  0.77, 0.89 on the 5B; the release's own run at cosine 0.985) and the CFG
  weight 0 / 0.5 / 1.0 on the 4-step recipe (acts like a guidance scale;
  the 14B clips byte-identical across pods). Plug on Wan2.1-1.3B cannot
  run: no 1.3B adapters are published. Neither backend has run on AMD /
  Apple.
- No speed claim without a measurement on named hardware (card, driver,
  power limit) recorded under `docs/runs/`. RTX PRO 6000 Server Edition
  (600 W, 595.112.07), CUDA, bf16 activations, TAEHV decode inside the
  loop: LongLive 1.0 832×480 at 20.8 fps (477 frames in 23.0 s, first
  frames 0.38 s; 0.47 s denoise + 0.11 s decode per 12-frame block);
  LongLive 2.0 1280×704 at 12.9–13.2 fps (509 frames in 38.9 s, 2.25 s
  denoise + 0.34 s decode per 32-frame block); Plug Wan2.2-5B 125 frames
  at 1280×704 denoised in 6.9 s (4 × 1.73 s); Plug Wan2.1-14B 81 frames at
  832×480 in 20.9 s (4 × 5.2 s), 50 steps 266 s (5.3 s a step; real CFG
  10.6 s), Wan2.2-5B 50 steps 87.6 s (1.75 s; real CFG 3.52 s); History
  Forcing 832×480 at 19.7 fps (957 frames in 48.6 s); LongLive 2.0 I2V 12.9 fps. WebGPU on the same card:
  LongLive 2.0 ~12× slower than CUDA. The kernel numbers in
  `docs/design.md` are fastwan-rs's, not LongLive's.
- No host wait in the step loop (fastvideo-rs's lazy step events and
  device-residency rule): CUDA `upload` / `upload_table` / `write` go
  through a pinned ring (`UploadRing`, 128 MB, sources ≤ 32 MB;
  `LONGLIVE_CUDA_NO_PIN=1` restores the pageable copy + stream sync each),
  so the causal rollout's per-step noise writes no longer stall the host,
  and `pipeline.rs`'s DMD / UniPC loops record an event per step
  (`Backend::mark`, `clock::StepClock`; `LONGLIVE_STEP_SYNC=1` restores the
  sync). On an RTX PRO 6000 Server Edition: byte-identical with and
  without both switches (LongLive 1.0 and 2.0 clips), and no faster (20.3–
  20.5 / 12.9 fps either way); CUDA `check` 211 / 211 (`docs/runs/2026-12-10-runpod-pro6000-lazy-steps`).
  `causal.rs` packs cache prefixes with `kv_store` (all heads in one
  call; CUDA does it as one `cuMemcpy2DAsync`), never a copy per head:
  byte-identical, LongLive 1.0 23.27 → 23.08 s, 2.0 39.59 → 39.42 s
  (`docs/runs/2026-12-10-runpod-pro6000-round2`).
- Variants (`longlive long --variant`, presets in `CausalConfig`):
  `self-forcing`, `history-forcing` (MemRoPE), `longlive` (1.0: Wan2.1-T2V-
  1.3B + rank-256 LoRA, 3-frame blocks, cache 12, sink 3, DMD 1000 / 750 /
  500 / 250 warped onto shift 5), `longlive-infinity` (1.0 with
  Infinity-RoPE: `Memory::Relative`, keys stored unrotated and rotated at
  their rank in the cache every forward), `longlive-tri` (1.0 with
  TriAttention's compression on by default: the compiled-in LongLive-1.3B
  calibration, `TriStats::longlive_1_3b`, half the window;
  `Variant::default_kv_compress`, the tiny model's synthetic stats under
  `--synthetic`; `/api/info` `kv_compress`), `longlive2` (Wan2.2-TI2V-5B +
  rank-128 LoRA, 1280×704, 8-frame blocks, cache 32, sink 8, UniPC 4 steps
  at shift 5, whole blocks from frame 0, shot sinks, φ = 8 RoPE frames per
  shot; I2V is `longlive2_i2v`, the release's `independent_first_frame`,
  chosen by `--image-latent`). T2V never starts with a one-frame block:
  the release's `inference.yaml` leaves `independent_first_frame` off, and
  with it on every real-weight clip came out cartoon-like with speckles
  building up block by block. A checkpoint's LoRA merges in f32 at load
  (`longlive_core::lora::Merged`, alpha / rank from the variant or the PEFT
  `adapter_config.json`); an unused adapter module is an error.
- Side-by-side with the release (`scripts/reference/release_side_by_side.py`
  runs NVlabs' own `inference.py` under observers that record its noise,
  prompt embeddings, image latent and output latents; `long` / `plug
  --noise-replay` consume the draws in order, `--latents-out` writes ours;
  `compare_side_by_side.py`). Without flash-attn the script puts an SDPA
  twin in place of the release's `flash_attention`, which asserts it.
  Real weights, same noise and embeddings: one Plug DiT forward at cosine
  0.9963 (40 dB), 4 steps 0.967; the rollouts' first blocks at 0.98–0.99,
  drifting block by block; I2V frame 0 exact, frame 1 50 dB. Our own two
  runs that differ only in prompt-embedding rounding drift as far apart,
  and the decoded clips are the release's scene frame for frame
  (`docs/runs/2026-12-06-runpod-pro6000-round2`). A replay of the seed's
  own draws is byte-identical to the seeded run.
- Cache policies are held to a PyTorch transcription of LongLive's
  token-buffer cache (`scripts/reference/make_longlive_fixture.py`, a tiny
  diffusers `WanTransformer3DModel`; `tests/longlive_parity.rs`, ~3e-7):
  prompt switches (`_recache_after_switch`: the last `min(cap, done)`
  frames rerun at t = 0 under the new prompt, the sink kept unless the
  recache starts at frame 0), Infinity-RoPE, shot cuts (sink pinned per
  shot, RoPE offset φ per shot), I2V (frame 0 clamped to the image latent
  at t = 0), memory prefills. Change the cache only with that test green.
- Shots (`script.rs`): `_apply_shot_durations`' rule (unsized shots share
  the rest by `divmod`, the first ones take the remainder; a script longer
  than the video is truncated, a shorter one extends its last shot; a
  zero-length shot is kept as zero). LongLive 2.0 marks a cut by prefixing
  the shot's first block with `SCENE_CUT_PREFIX` ("The scene transitions.
  "), which `--embeds` cannot carry. Wan 2.1 variants have no cuts: a new
  shot is a prompt switch with recache.
- Stories (`longlive-cli/src/story.rs`): `--story` JSON with character /
  location cards composed verbatim into every shot that names them
  (CANVAS's entity state as text), `--moviebench` a showlab/MovieBench
  movie folder (shot files in start-time order, each a cut of its own
  length, a character's card fixed at their first shot's description).
  `seconds` → blocks is `max(1, round(s · fps / (4 · block_frames)))`.
- Anchor memory (`--memory anchors`, LongLive 2.0 only; `memory.rs`): before
  every cut the cache is reset and refilled (`CausalRollout::prefill`, the
  Agentic LongLive `write_block` / `load_blocks` contract: one clean
  forward per block at t = 0, RoPE offset 0, the next block at `n · F` with
  the cut's φ and pinned sink) with `G` (the first full block of the video)
  and `M` (the first block of the best-matching earlier shot by location 2
  / shared character 1, ties to the latest; the first shot's last block
  when shot 0 wins; else the latest block). Anchors are latents (~5 MB a
  block at 704p), never K/V (~2.6 GB a block). This prefill's positions
  (consecutive) and contexts (every earlier block) are not the release's.
- Agentic LongLive's memory chain (`memory_chain.rs`, Window cache, no
  CFG) is the release's at the K/V level: `CausalRollout::write_block`
  (one clean forward at RoPE `position`, attending to context `KvBlock`s
  that keep their write positions; leaves scratch, so `load_blocks` must
  follow) and `load_blocks(blocks, video_start)` (cache emptied, blocks
  numbered from frame 0 in order, the next block at `video_start` with
  gap φ and pinned whatever its `scene_cut`); `MemoryChain::build` (G at
  0, a new M one block after the newest lower-watermark M, attending to G
  + its two newest, keep 4, restart on a new G or a clock past 1024 within
  the next shot) and `start_shot(route)` (`Continue` [G, M…], `NewPlace`
  [G], `Recall(i)` [G, bank[i] rewritten at F after G], `NewG`). It keeps
  K/V, as the release does. Held to `make_agentic_memory_fixture.py`
  (`tests/agentic_memory.rs`, ~3e-7); change it only with that test green.
- LongLive-Plug (`longlive plug`): a dense Wan DiT (Wan2.1-14B, Wan2.2-TI2V-
  5B; Wan2.1-1.3B has no published adapters) with `W += 1.0·ΔW_few +
  0.5·ΔW_cfg`, ΔW = (alpha / r)·B·A, UniPC 4 steps at shift 5 after a shift-1 scheduler, guidance 1. The merge
  matches Plug's `merge_lora.py` (`crates/longlive-core/tests/plug_merge.rs`).
- UniPC (`Sampler::UniPc`, order 2, bh2, a fresh scheduler per block) is
  held to the release's `FlowUniPCMultistepScheduler`
  (`make_unipc_fixture.py`). LongLive's velocity convention is Wan's:
  `x0 = x − σ·v`.
- Weights: `scripts/convert_longlive.py` (torch-free; `.pt` through a
  restricted unpickler, or safetensors) writes Diffusers names;
  `generator` before `generator_ema` (`use_ema: false` in every release
  config). I2V images become latents with `longlive encode-image IMAGE
  --vae DIR --out F` on the device (`wan_vae.rs`: diffusers' Wan 2.2 VAE
  encoder, `(μ − mean) / std`; `--memory-block` writes Agentic LongLive's
  memory block, the picture `ImageOps.fit` LANCZOS-fitted, held 29 frames,
  `(μ − mean) · (1 / std)`, `[48, 8, h / 16, w / 16]`);
  `scripts/encode_image_wan22.py` is no longer needed. Held to diffusers
  0.43.0 / torch 2.15 / Pillow 13 on a tiny model
  (`make_wan22_vae_fixture.py`, `tests/wan22_vae.rs`: posterior means
  6.6e-7, I2V latent 1.0e-7, memory block, torch antialiased bilinear
  ≤ 2e-7, Pillow LANCZOS byte-exact; `resize.rs` repeats Pillow 13's pass
  order, vertical first when the height shrinks more than twice the
  width). The encode runs chunk by chunk like diffusers (first frame, then
  4 at a time, causal-conv / time-conv caches) on frame-major `[t, c, h,
  w]` volumes (`conv3d`, `channel_norm`, `avg_down3d`; the 640-wide
  single-head mid attention runs `attn_wide`). A JPEG decodes through the
  `image` crate, not libjpeg: a level of difference from PIL is possible;
  PNGs are exact. Not yet run on the real VAE. Decode with TAEHV
  (`taew2_1` for Wan 2.1, `taew2_2` for 2.2) or the VAE (below). Large downloads need the
  owner's approval. Converted weights (add-only, sha256.txt):
  EU volume `/workspace/weights/longlive-rs/` and R2
  `fv-weights/weights/longlive-rs/564d3ef-20261206/` (`longlive-1.3b`,
  `-1.3b-lora`, `longlive2-5b`, `taew2_{1,2}`, `plug/wan22-ti2v-5b-{few-
  step,cfg}`); the Wan2.2 text encoder / tokenizer / dense DiT are the
  volume's `wan22-ti2v-5b/`. GPU rounds run on RunPod pods through h3-rs's
  `scripts/runpod/` (no copy here): with the volume the trees are under
  `/w/<tree>`; without it (`pod.py GPU - - …`, any data centre) the boot
  runs this binary's `longlive weights fetch` with `H3_WEIGHTS="-v
  longlive2 …"` and `H3_WEIGHTS_TABLE=<this repo>/crates/longlive-cli/src/
  weights.tsv` onto `/w/<tree>` before READY (R2 through a plan of the
  table's pins). `scripts/vast/make_boot.py` does the same with
  `LONGLIVE_WEIGHTS` (default `-v longlive`; `scripts/weights/plan.py`
  presigns the plan). Licences differ: LongLive-1.3B cc-by-nc-sa-4.0
  (non-commercial), LongLive-2.0-5B the NVIDIA Open Model License, Plug
  adapters apache-2.0; those trees' files carry a wrong `Apache-2.0`
  metadata string from the old converter, which now writes `--license`
  or a pointer to the model card.
- `longlive weights [status|fetch|verify|list]` is weights-rs's `trees`
  command over `crates/longlive-cli/src/weights.tsv` (tree → Hub repo at
  the revision R2 was published from, R2 revision folder, globs; variant →
  trees; `weights_table::covers_every_variant` keeps it in step with
  `long::Variant`). Trees land at `DIR/<tree>/` with a `.weights.tsv`
  record; R2 (the converted `longlive-rs` tree) only through a presigned
  plan. A new variant or tree means a table line.
- Wan VAE decoder (`wan_vae_decoder.rs`; `--decoder vae --vae DIR` on
  `long`, `plug`, `serve`, TAEHV stays the default; `decoder.rs` in the
  CLI): diffusers 0.43.0's `AutoencoderKLWan` decoder in both layouts,
  chosen by the `vae/` tree's `config.json` (Wan 2.2: residual, `DupUp3D`,
  patch 2, ×16; Wan 2.1: plain, ×8); the loader checks every tensor
  against `decoder_manifest` (= diffusers' module tree for both released
  configs). It takes the rollout's normalised latents (the de-normalisation
  `zn / (1 / std) + mean` is folded into `post_quant_conv`) and decodes one
  latent frame at a time with diffusers' causal caches, which `VaeStream`
  carries across blocks: streamed == one-shot exactly, in any split (first
  latent frame → 1 frame, later ones → 4). `conv_out` is permuted / scaled
  at load so the output packs with `pack_rgba8` like TAEHV's. New op
  `dup_up3d` (depth-to-space with repeats, first-chunk drop and residual).
  Held to `make_wan_vae_decoder_fixture.py` (torch 2.15, tiny models of
  both layouts; `tests/wan_vae_decoder.rs`, ≤ 5.5e-6). `serve` decodes on
  the engine thread after each block, in order; no second-stream overlap.
  On CUDA its convs (conv3d, and conv2d with `upsample`; cin ≥ 64,
  k_len % 8 == 0, ≥ 1024 output voxels) run ltx-rs's chunked im2col +
  cuBLAS adapted to frame-major volumes (`conv_gemm_fm`, `fw_im2col_fm`:
  whole output frames per strided-batched GEMM, or pixel ranges of one
  frame when its columns exceed `LONGLIVE_CUDA_CONV_CHUNK_MB`, default
  512; 1×1×1 convs read the input as the column block;
  `LONGLIVE_CUDA_CONV=mma` keeps `fw_conv3d_mma`); TAEHV and Real-ESRGAN
  keep the conv2d kernel. `check` has GEMM-path cases (frame planes not
  multiples of 8). RTX PRO 6000 Server Edition
  (`docs/runs/2026-12-08-runpod-pro6000-vae-gemm`): 201 / 201 CUDA checks,
  plain and with `LONGLIVE_CUDA_CONV_CHUNK_MB=1`; LongLive 2.0 509 frames
  at 1280×704 with the Wan VAE 167.2 → 107.1 s (first frames 8.9 → 5.4 s),
  45.4 dB from the old kernel's clip, clean; LongLive 1.0's Wan 2.1 VAE
  unchanged (56 s, the decode is small at 832×480). What is left of the
  decode: im2col 30 %, 4591 zeroed allocations 13 %, the GEMMs 40 % at
  285 TFLOP/s (synced profile). `long` with
  `LONGLIVE_PROFILE=1` prints a denoise and a decode table
  (`Backend::profile_phase`, CUDA only; one table elsewhere).
- `--synthetic` on `long` runs any variant on the tiny model
  (`WanConfig::tiny` / `tiny_wan22`, tiny TAEHV, hashed text embeddings):
  `crates/longlive-cli/tests/long.rs` drives stories, memory and switches
  through the binary on the CPU.
- Weight keys are the Diffusers / taehv positional names, checked against
  `weights::wan_manifest` / `tae_manifest`. A missing key is an error,
  never a default. Check linear presence with `has_linear`, never
  `contains("….weight")` (quantized files store `.weight.q4`).
- Block-scaled weights (`--weights mxfp8 | nvfp4 | nvfp4-a16` on `long`,
  `plug`, `serve`; `quant/blockfp.rs`, h3-rs's formats and tests): MXFP8
  W8A8 = E4M3 codes + one E8M0 scale per 32 columns in cuBLASLt's
  `VEC32_UE8M0` swizzle, activations rounded per call by
  `Mxfp8::round_rows`; NVFP4 = E2M1 + E4M3 per 16 + one f32 alpha, W4A4
  (`nvfp4`) rounds the activations by `Nvfp4::round_rows` (one tensor scale
  per GEMM call; the FFN's token chunks each get their own), `nvfp4-a16`
  does not. `nvfp4_block` fixes the f32 operation order every kernel
  repeats (correctly rounded divisions: `__fdiv_rn`, WGSL `div_rn`, never
  `/`). Every block linear of every block (attn1 / attn2 q k v o, FFN up /
  down), no bf16 edge blocks; embedders, AdaLN and head native; a width
  that does not tile stays native (`WeightQuant::for_cols`). Quantized at
  load from the bf16 checkpoint, after LoRA merges (`lora::Merged` is what
  the loader quantizes); `quantize` writes none of them (the one stored
  form is the NVFP4 release's, below). CPU:
  dequantized weight + rounded activations, f32 GEMM (the reference).
  WebGPU: codes decoded in `load_w`, `mx_act.wgsl` / `nv_amax.wgsl` (passes,
  no atomics) + `nv_act.wgsl` into a scratch. CUDA: cuBLASLt FP8 / FP4
  block-scaled GEMMs on sm_100+ (FP4 alpha / beta device pointers, bias /
  GELU epilogues, candidates timed per shape, `LONGLIVE_CUDA_LT_NTH=i`
  pins; MXFP8 `mx_choice` whole vs ×2 row slices for n ≥ 16384 at a 10 %
  margin, `LONGLIVE_CUDA_MX_SPLIT{,_MIN}`), else bf16 emulation
  (`LONGLIVE_CUDA_NO_FP8=1` forces it). `check` holds each format's
  linears and a tiny DiT per format (FFN 96, so every linear tiles) to the
  CPU. Passes on the CPU, lavapipe and an RTX PRO 6000 Server Edition's
  CUDA (`docs/runs/2026-12-08-runpod-pro6000-suite`): LongLive 2.0 509 frames at 1280×704 with TAEHV,
  bf16 39.3 s, `mxfp8` 34.5 s (19.2 GB peak), `nvfp4` 31.5 s (16.9 GB),
  all clean, 15.8–17.1 dB from bf16 (other samples of the same scene).
- LongLive 2.0 NVFP4 release (`Efficient-Large-Model/LongLive-2.0-5B-NVFP4-
  S4` / `-S2`; docs/design.md "The LongLive 2.0 NVFP4 release"): variants
  `longlive2-nvfp4-s4` / `-s2` (`CausalConfig::longlive2_nvfp4(4 | 2)`, no
  LoRA, 4-bit K/V on). `model_4o6.pt` converts (`convert_longlive.py`: U8 /
  I32 / float8 storages, `_rebuild_tensor_v3`) to `<module>.weight.nvfp4`
  / `_scale` / `_amax` / `_shape`, loaded as `Stored::Nvfp4`, bytes never
  re-quantized; `model_te.pt` is merged bf16, quantized at load with
  `nvfp4-te`. On those variants `--weights native` means the release's own.
  Converted once into R2 `longlive-rs-nvfp4/6920b8d-20261211/`
  (`longlive2-5b-nvfp4-{s4,s2}-{4o6,te}.safetensors`, `sha256.txt`; the
  sources' SHA-256 checked), the tree the variants fetch.
  Recipes `Fp4Recipe::{Te, FourOverSix}` (`--weights nvfp4-te | nvfp4-4o6
  [-a16]`): one tensor scale per release module (fused QKV / KV keep one
  alpha per part, `Nvfp4::row_alpha`; cuBLASLt one GEMM per part), FourOverSix's
  error sum is an FMA chain (`fma` in WGSL, exact rationals in the
  fixture). `--kv-quant auto | on | off` (`CausalConfig::kv_quant`): K / V
  as `Kv4Layout` words (one f32 amax per cache row), one maximum per
  `block_frames` chunk of a forward, the forward's own block attended raw
  from a shared scratch; window cache only, `head_dim % 64 == 0`. Held to
  transcriptions: `longlive-core/tests/nvfp4_release.rs` (bit-exact codes,
  scales, alphas, activations; a release-shaped `.pt` through the converter),
  `longlive-model/tests/kv4_release.rs` (one block bit-exact; a rollout with
  cuts / pins / roll at 1e-6, the plain cache 3e-2 off),
  `nvfp4_stored.rs`. On the RTX PRO 6000 Server Edition (`docs/runs/2026-12-08-runpod-pro6000-suite`):
  S4 4o6 34.8 s at 9.8 GB peak, S4 TE 33.1 s, 4-bit K/V off 33.2 s, S2
  ~22 s (more saturated, smears on fast motion); all clean. TE's GEMM
  alpha rounding is unchecked.
- 8-bit self-attention (`--attn8 qk8 | pv8` on `long`, `plug`, `serve`;
  off by default; `longlive_core::attn8`, h3-rs's `--qk8` / `--pv8`
  without mask or GQA): INT8 Q·Kᵀ (one scale per 64-row tile of Q and of
  K minus its per-head mean, `x · (1 / scale)` rounded to even) and FP8 P·V
  (`pv8` implies qk8: V minus its mean as E4M3 with one scale per head,
  the row maximum rounded up to an integer in log2 units, `p = exp2(s −
  ⌈m⌉ + 6)` E4M3 for the product, exact for the denominator). Dense and
  K/V-cached self-attention only (`WanDit::set_attn8`; cross-attention and
  VSA unchanged); over a cache the means and scales cover the rows
  attended (valid cache incl. the block, MemRoPE's rotated scratch, f16
  caches as stored). `Backend::attention_qk8` / `attention_kv_qk8`. CPU:
  the oracle. WebGPU, an emulation: `attn_qk8.wgsl` rounds copies (reading
  a strided / f16 cache in place, `div_rn` scales), the exact flash kernel
  for qk8, `attn_pv8.wgsl` (two-pass, a workgroup per row and head, d ≤
  128) for pv8. CUDA (`attn8.cu`, concatenated after `kernels.cu`):
  `fw_attention_{qk8,pv8}_{64,128}` (h3's `attn_mma2` dense body, `mma.s8`,
  `mma.e4m3` on V transposed into fragment order by `fw_attn_v8`); other
  head dims, pre-sm_80 and `LONGLIVE_CUDA_SCALAR_ATTN` run the host oracle;
  sm_80–86 warn and run bf16 P·V for pv8 (`Backend::pv8_native`). `check`
  holds the ops (dense, strided and f16 caches) to the oracle with
  bf16-representable inputs and, for pv8, the oracle's E4M3-boundary slack,
  plus a d = 64 tiny DiT, rolling and MemRoPE rollouts per recipe. Passes on
  the CPU, lavapipe and the RTX PRO 6000 Server Edition's CUDA (`docs/runs/2026-12-08-runpod-pro6000-suite`:
  LongLive 2.0 509 frames, bf16 39.3 s, `qk8` 35.4 s, `pv8` 32.5 s, clean);
  the kernels compile for sm_80 / 89 / 100 / 120.
- TriAttention KV compression (`--kv-compress STATS` on `long` / `serve`,
  LongLive 1.0 variants, off by default; `longlive_core::triattn`,
  `CausalConfig::tri`; docs/design.md "TriAttention KV compression"): the
  window pruned to `--kv-budget` tokens (default half) after every
  `--kv-compress-every` frames (a block) and after each switch's recache,
  by the reference's trigonometric score (`WeianMao/triattention`
  ee5e2f8, Apache-2.0: RoPE inverted analytically at tail-anchored
  positions, `cos(δ·ω + φ)` against the calibrated mean query over
  geometric offsets, per-row normalisation, top-k per (layer, head) or
  per head, sink and the last frames protected, ties to the lower index;
  no tie-break noise, `protect_sink: false` not ported). New ops
  `kv_tri_scores` (one thread per row and head) and `kv_gather` (into a
  spare buffer, swapped in); the cache becomes a token prefix
  (`TriState`), so it excludes MemRoPE / Infinity-RoPE, the 4-bit cache,
  shot sinks and memory blocks. Held to the released compressor's own run
  on a tiny cache (`make_triattention_fixture.py`, torch 2.15.0+cpu;
  `tests/triattention.rs`: scores 2e-5, kept rows and compacted caches
  exact); `check` holds the ops (f32 / f16 caches) and two compressed
  rollouts with switches to the CPU. The roll / recache / forced-compress
  bookkeeping is transcribed from the reference, GPU-vs-CPU checked only.
  Stats: `assets/triattention/longlive-1.3b-calibration-81f.safetensors`
  (`scripts/convert_triattention_stats.py`, Wan2.1-T2V-1.3B only), also
  compiled into the binary as `--kv-compress builtin` / `--variant
  longlive-tri`. Not yet run on real weights or a GPU, no speed number.
- TPU (`longlive-tpu`, `--backend tpu`; docs/design.md "The TPU
  backend"): libtpu (or any PJRT plugin, `LONGLIVE_PJRT_PLUGIN`) loaded at
  run time through the PJRT C API (`pjrt.rs`, transcribed from
  `pjrt_c_api.h` at 0.120, needs ≥ 0.40), each op a StableHLO program
  (`hlo.rs`) cached by its text; buffers are flat arrays whose handle an op
  replaces, donating the old one (`tf.aliasing_output`) when it reads it;
  offsets and step scalars are runtime arguments; bf16 activations with f32
  math (`LONGLIVE_TPU_F32=1`: f32 + HIGHEST); attention in query chunks
  under `LONGLIVE_TPU_ATTN_MB` (1024). On the host through the CPU
  reference: kv4, TriAttention scores / gather, qk8 / pv8 attention, VSA,
  MXFP8 / NVFP4-W4A4 GEMMs. `auto` picks it after CUDA only when libtpu and
  a TPU device node exist (`/dev/vfio` on a v5e). On a Cloud TPU v5e
  (`v5litepod-1`, libtpu 0.0.21 = PJRT 0.75, `v2-alpha-tpuv5-lite`):
  `check --backend tpu` 211 / 211, bf16 at 3e-2 (worst 1.4e-2), f32 at
  2e-3 (`docs/runs/2026-12-13-gcp-tpu-v5e-check`); buffers, executables
  and events hold their client (`ClientRaw`) and libtpu is never
  `dlclose`d: without both, that run segfaulted at exit. Real weights on
  that chip (`docs/runs/2026-12-14-gcp-tpu-v5e-longlive-clip`): LongLive
  1.0 832×480×81 with the Wan 2.1 VAE, clean; steady 4.9 s denoise + 1.7 s
  decode per 12-frame block, but 1143 s of the 1183 s run compiling 167
  programs (the VAE's convs ~17 min, block 0); no compile cache yet. Without a TPU, `cargo test -p longlive-tpu
  --test check` runs `check`'s 211 cases with the same programs on
  jaxlib's CPU client (`scripts/reference/jax_bridge.py`,
  `LONGLIVE_TPU_BRIDGE_PYTHON`; CI `tpu.yml`): all pass,
  bf16 at 3e-2 (worst 1.4e-2), f32 at 2e-3
  (`docs/runs/2026-12-12-sandbox-tpu-jax-bridge`), the PJRT layer and
  libtpu's compiler excepted.
- Kernel rules inherited from fastwan-rs (they cost real time there):
  WGSL register blocks as named vec4 accumulators, never arrays or vectors
  indexed in loops; never store one component of a shared vec4; zero
  loop-local accumulators explicitly; no workgroup atomics; every declared
  binding statically used. WGSL kernels and their CUDA twins share names
  (`fw_<op>`); change both. WebGPU refuses software adapters outside
  `check` unless `LONGLIVE_ALLOW_SOFTWARE=1`. Shader change → `python3
  web/build.py` (`web_page_embeds_current_shaders`).
- `longlive serve` is LongLive Studio's engine (`serve.rs`, page
  `web/demo.html` compiled in): one resident variant (`--variant`, LoRA
  merged), a streaming causal rollout per job, frames as JPEGs the page
  fetches in bundles (`/frames?from=N`). Live controls apply at the next
  block: `prompt` (a switch, `cut` on LongLive 2.0; LongLive 1.0 recaches;
  the switch replaces the rest of a story), `extend` (the last shot's plain
  prompt), `stop`. Anchor memory is per shot on LongLive 2.0: a story
  shot's `recall: k` (a cut back to shot k) refills the cache with `G` and
  shot k's first block before its cut; a plain cut refills nothing (with no
  entity / location cards to match on, `long`'s rule falls back to the
  latest block, already in the cache). Some cuts do not take with or
  without memory (kitchen → tram ghosts, fox → cabin takes;
  `docs/runs/2026-12-07-runpod-pro6000-studio`). A production (`"production": true` on
  `generate`; LongLive Studio's writers' room drives it) is fed shot by shot:
  `POST /api/jobs/<id>/shots {shots, from?}` appends, or replaces the shots
  from `from` on when none of them has started (409 otherwise: a shot is
  fixed once the engine takes its first block, `shots_started`); at the end of
  its queue the job waits (`waiting`, a `waiting` event) instead of finishing,
  until `POST …/end`; `recall` may name any earlier shot (a production keeps
  every shot's first block); `prompt` / `extend` are refused; capped by
  `--max-production-seconds` (default 1800). Memory pictures (Agentic
  LongLive's `G` / `M`, LongLive 2.0 with `--vae DIR`, a bf16 cache; the
  synthetic engine builds a tiny encoder): a shot's `memory` `{g?: {key,
  image?, text}, m?: [{key, image?, text, watermark?}], route?: keep |
  drop | recall, recall?: key}` carries base64 PNG / JPEGs (decoded on the
  HTTP thread, ≤ 8 MiB and 4096 px each, ≤ 5 a shot; a key the job has
  seen may come without its image; the body cap is then 48 MiB,
  `/api/info` `max_body_bytes`), their texts encoded by the text thread
  like prompts; the engine VAE-encodes each new key once
  (`WanVaeEncoder::memory_block`, 29 frames → one block) and starts the
  shot with `MemoryChain::start_shot` (keep → `Continue`, drop →
  `NewPlace`, recall → `Recall` of the bank's picture by key; an unknown
  key keeps the chain and says so in the event), the cache emptied of the
  earlier shots' video. Such a shot after the first must cut and carries
  no anchor `recall`; the `pictures` event records the route, what the
  chain wrote, `video_start`, the encode and chain times. `/api/info`
  `pictures` says whether the engine takes them (false on the 4-bit cache
  and on Wan 2.1 variants). Not yet run on real weights. UMT5 runs on its
  own thread, so a switch lands at the first block after its encoding
  is ready (`TextCache`); `--gallery` seeds that cache. `--text-device
  auto` (default) puts UMT5's projections on the GPU (`longlive_text::
  DeviceUmt5`: a second CUDA backend, its own stream; bf16, 9.3 GB; the
  embedding table, norms, relative-bias attention and residual stay on the
  host) when CUDA has the encoder + `LONGLIVE_TEXT_RESERVE_GB` (16) free
  after the DiT, else the CPU; an upload error or panic falls back; `gpu`
  insists (CUDA only: WebGPU encodes on the CPU, no WebGPU parity is
  kept for it), `cpu` never. `/api/info` has `text_device`. Held to the
  host encoder on the CPU backend (exact) in
  `longlive-text/tests/hf_parity.rs`. A production cut
  encodes two prompts (cut-prefixed and plain): on the CPU ~20 s each for
  studio prompts, which held the 2026-12-07 production to 0.14× real time;
  on the GPU ~1.1 s, and the same 41 shots re-filmed in 574 s against
  2134 s (0.52× real time, the GPU's speed: a shot's first block 2.48 s
  against 21.4 s, first frame 2.75 s against 37.0 s; RTX PRO 6000 Server
  Edition, 600 W, 595.112.07; longlive-studio
  `docs/runs/2026-12-08-runpod-pro6000-refilm-gpu-text`). With `--out-dir DIR` a job may ask for `long`'s output from the
  resident engine: `frames` (one prompt, `long --frames`' rule, `4·F·b − 3`
  for `b` blocks; `/api/info` `frames_per_block`) and `y4m` (a relative name
  under the directory, no `..`; the frames written lossless as they decode,
  the file closed before the job reads `done`, a write error a failed job;
  `/api/info` `y4m`). On the synthetic CPU engine that file is `long`'s byte
  for byte, for LongLive 1.0 and 2.0, and again on a second job
  (`a_job_writes_the_y4m_long_would_have`); not run on a GPU. A job the page has
  not polled for 60 s stops; finished jobs' JPEGs are evicted over 3 GB.
  It binds 127.0.0.1, sends CORS for one `--allow-origin` only and rejects
  non-JSON / foreign-origin POSTs. `cargo test -p longlive-cli --test
  serve` drives it over HTTP on the tiny models; CI smoke-tests the
  container's `serve --synthetic`. The site (landing + `/studio/`) is
  built by `web/build.py` into `web/site` and deployed with
  `scripts/deploy-pages.sh` to https://longlive-rs.pages.dev (classic
  Pages project `longlive-rs`; longlive.gialabs.sh is attached but has no
  DNS record yet). The page is served-or-hosted: the engine fills the
  `longlive-served` meta, hosted it calls the engine URL kept in
  localStorage. fastwan-rs's FastWan `generate` / browser engine are
  unchanged here but have no page any more.
- Parity with PyTorch: fixtures in `crates/longlive-model/tests/fixtures/`
  and `crates/longlive-core/tests/fixtures/` come from
  `scripts/reference/*.py` (tiny random weights, diffusers' Wan classes).
  Regenerate only when a reference library changes, and record the
  version.
- Tests: `cargo test --workspace` (WebGPU on lavapipe:
  `mesa-vulkan-drivers`, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`,
  `LONGLIVE_ALLOW_SOFTWARE=1`); the CUDA compile test needs libnvrtc on
  `LD_LIBRARY_PATH` (`pip install nvidia-cuda-nvrtc-cu12`).
