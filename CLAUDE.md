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
- One op vocabulary (`longlive_core::Backend`), three implementations. A new
  op means: CPU reference, WGSL kernel, CUDA kernel, and a case in
  `longlive-model/src/check.rs`, all in the same change.
- The CPU backend is ground truth. GPU code is trusted only after
  `longlive check --backend <b>` passes on that hardware. 83 / 83 on the
  CPU and on lavapipe (WebGPU) at 2e-3, including the LongLive cases (1.0
  switches with recache, Infinity-RoPE, 2.0 UniPC cuts with pinned shot
  sinks, I2V with CFG 3, anchor-memory prefills). **No LongLive rollout has
  run on a GPU or on real weights yet**; the CUDA kernels only compile
  (`cargo test -p longlive-cuda`, NVRTC).
- No speed claim without a measurement on named hardware (card, driver,
  power limit) recorded under `docs/runs/` (empty: nothing measured here).
  The kernel numbers in `docs/design.md` are fastwan-rs's (FastWan 1.3B on
  an RTX 4090 / RTX PRO 6000), not LongLive's.
- Variants (`longlive long --variant`, presets in `CausalConfig`):
  `self-forcing`, `history-forcing` (MemRoPE), `longlive` (1.0: Wan2.1-T2V-
  1.3B + rank-256 LoRA, 3-frame blocks, cache 12, sink 3, DMD 1000 / 750 /
  500 / 250 warped onto shift 5), `longlive-infinity` (1.0 with
  Infinity-RoPE: `Memory::Relative`, keys stored unrotated and rotated at
  their rank in the cache every forward), `longlive2` (Wan2.2-TI2V-5B +
  rank-128 LoRA, 1280×704, 8-frame blocks, cache 32, sink 8, UniPC 4 steps
  at shift 5, a one-frame first block for T2V, shot sinks, φ = 8 RoPE
  frames per shot). A checkpoint's LoRA merges in f32 at load
  (`longlive_core::lora::Merged`, alpha / rank from the variant or the PEFT
  `adapter_config.json`); an unused adapter module is an error.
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
  block at 704p), never K/V (~2.6 GB a block).
- LongLive-Plug (`longlive plug`): a dense Wan DiT (Wan2.1-14B, Wan2.2-TI2V-
  5B, Wan2.1-1.3B) with `W += 1.0·ΔW_few + 0.5·ΔW_cfg`, ΔW = (alpha / r)·B·A,
  UniPC 4 steps at shift 5 after a shift-1 scheduler, guidance 1. The merge
  matches Plug's `merge_lora.py` (`crates/longlive-core/tests/plug_merge.rs`).
- UniPC (`Sampler::UniPc`, order 2, bh2, a fresh scheduler per block) is
  held to the release's `FlowUniPCMultistepScheduler`
  (`make_unipc_fixture.py`). LongLive's velocity convention is Wan's:
  `x0 = x − σ·v`.
- Weights: `scripts/convert_longlive.py` (torch-free; `.pt` through a
  restricted unpickler, or safetensors) writes Diffusers names;
  `generator` before `generator_ema` (`use_ema: false` in every release
  config). I2V images become latents with `scripts/encode_image_wan22.py`
  (diffusers' Wan 2.2 VAE, `(μ − mean) / std`). Decode with TAEHV
  (`taew2_1` for Wan 2.1, `taew2_2` for 2.2). Large downloads need the
  owner's approval.
- `--synthetic` on `long` runs any variant on the tiny model
  (`WanConfig::tiny` / `tiny_wan22`, tiny TAEHV, hashed text embeddings):
  `crates/longlive-cli/tests/long.rs` drives stories, memory and switches
  through the binary on the CPU.
- Weight keys are the Diffusers / taehv positional names, checked against
  `weights::wan_manifest` / `tae_manifest`. A missing key is an error,
  never a default. Check linear presence with `has_linear`, never
  `contains("….weight")` (quantized files store `.weight.q4`).
- Kernel rules inherited from fastwan-rs (they cost real time there):
  WGSL register blocks as named vec4 accumulators, never arrays or vectors
  indexed in loops; never store one component of a shared vec4; zero
  loop-local accumulators explicitly; no workgroup atomics; every declared
  binding statically used. WGSL kernels and their CUDA twins share names
  (`fw_<op>`); change both. WebGPU refuses software adapters outside
  `check` unless `LONGLIVE_ALLOW_SOFTWARE=1`. Shader change → `python3
  web/build.py` (`web_page_embeds_current_shaders`).
- `longlive serve` binds 127.0.0.1, sends CORS for one `--allow-origin`
  only and rejects non-JSON / foreign-origin generate requests. The web
  page and browser engine are fastwan-rs's (FastWan clips); no LongLive
  site is deployed.
- Parity with PyTorch: fixtures in `crates/longlive-model/tests/fixtures/`
  and `crates/longlive-core/tests/fixtures/` come from
  `scripts/reference/*.py` (tiny random weights, diffusers' Wan classes).
  Regenerate only when a reference library changes, and record the
  version.
- Tests: `cargo test --workspace` (WebGPU on lavapipe:
  `mesa-vulkan-drivers`, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`,
  `LONGLIVE_ALLOW_SOFTWARE=1`); the CUDA compile test needs libnvrtc on
  `LD_LIBRARY_PATH` (`pip install nvidia-cuda-nvrtc-cu12`).
