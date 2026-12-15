# longlive-rs

NVlabs [LongLive](https://github.com/NVlabs/LongLive) in Rust: real-time,
streaming long video from causal Wan DiTs, on NVIDIA (CUDA), any GPU with
Vulkan / DX12 / Metal (WebGPU), Google TPUs (libtpu through PJRT; `check` passes
on a TPU v5e) and the CPU. The runtime is
[fastwan-rs](https://github.com/zaitrarrio/fastwan-rs)'s (one op vocabulary,
fused kernels, tensor-core attention, int8 / 4-bit weights, TAEHV and
Real-ESRGAN decode), in the layout of h3-rs.

| model | what runs | command |
|---|---|---|
| **LongLive 1.0** (Wan2.1-T2V-1.3B + rank-256 LoRA) | 3-frame blocks, 12-frame K/V window with a 3-frame sink, 4 DMD steps; interactive prompt switches with KV recache | `long --variant longlive` |
| LongLive 1.0 Infinity-RoPE | keys rotated at their rank in the cache, so no position grows with the video | `long --variant longlive-infinity` |
| LongLive 1.0 TriAttention | the 12-frame window pruned to half its tokens after every block by TriAttention's trigonometric score, on the released calibration (compiled in) | `long --variant longlive-tri` |
| **LongLive 2.0** (Wan2.2-TI2V-5B + rank-128 LoRA) | 1280×704, 8-frame blocks, 32-frame window, 4 UniPC steps; multi-shot scene cuts with pinned shot sinks and a RoPE gap per shot; I2V; CFG | `long --variant longlive2` |
| **LongLive-Plug** | few-step + distilled-CFG adapters merged into a dense Wan DiT (Wan2.1-14B, Wan2.2-TI2V-5B; no 1.3B adapters are published), 4 UniPC steps | `plug` |
| Agentic LongLive memory | memory blocks written clean into the cache before a shot | `long --memory anchors` |
| Self-Forcing, History Forcing (MemRoPE) | the causal bases LongLive builds on | `long --variant self-forcing \| history-forcing` |

On top of the release, long-form coherence from Google's
[co-director work](https://research.google/blog/coherent-long-form-video-generation/)
and [MovieBench](https://github.com/showlab/MovieBench):

- **Stories** (`--story story.json`): character and location cards
  (CANVAS's structured entity state) composed verbatim into every shot that
  names them, so a character is described with the same words in every
  shot; shots with lengths in seconds or blocks, cameras, a style.
- **MovieBench** (`--moviebench <movie dir>`): a movie's shot annotations
  (plot, characters, background, camera, style) as a multi-shot script with
  the shots' own durations.
- **Anchor memory** (`--memory anchors`): before every cut the cache is
  refilled with the video's first block and the remembered shot that best
  matches the new one by place and characters (A²RD's interpolation), or
  the previous shot's end when nothing matches (extrapolation), through
  Agentic LongLive's clean-prefill mechanism.

**Status.** Every cache policy is held to a PyTorch transcription of
LongLive's cache at ~3e-7, UniPC to the release's scheduler, the Plug merge
to Plug's own script, and every LongLive rollout runs GPU-vs-CPU in `longlive
check` (101 / 101 on the CPU and lavapipe; 83 / 83, before the Wan 2.2 VAE
encoder's cases, on an RTX PRO 6000 Server Edition with CUDA and WebGPU).
On that card with the real weights
(`docs/runs/2026-12-06-runpod-pro6000-real-weights`), LongLive 1.0
streams 832×480 at 20.8 fps (first frames in 0.38 s) and LongLive 2.0
streams 1280×704 at 13.1 fps, decode included; multi-shot stories, anchor
memory, prompt switches, Infinity-RoPE and Plug on Wan2.2-5B all make clean
clips. Round 2 (`docs/runs/2026-12-06-runpod-pro6000-round2`) adds I2V,
a 60 s History Forcing clip, Plug on Wan2.1-14B and a MovieBench movie (its
cuts to new locations do not take yet). It also adds a side-by-side with the
release's own PyTorch pipeline on the same noise and prompt embeddings:
- one Plug DiT forward agrees at cosine 0.996 (40 dB);
- the rollouts' first blocks agree at 0.98–0.99 and drift block by block,
  about as far as our own runs drift when only the prompt-embedding rounding
  changes;
- the decoded clips are the release's scene frame for frame.

Round 3 (`docs/runs/2026-12-06-runpod-pro6000-plug`) runs Plug's CFG adapter
on its own (50 steps, one forward per step). On both Wan families it lands
between the base model at guidance 1 and the guidance-5 teacher it was
distilled from, nearer the teacher. On the 14B its latent sits 31 % closer
to the teacher than the base's (the model card reports 23 % over its held-out
prompts), and the 5B run agrees with the release's own at cosine 0.985. The
round also sweeps the CFG weight on the 4-step recipe: it acts like a guidance
scale, and the release's 0.5 is a middle setting.

## Use

```bash
cargo build --release                      # WebGPU + CPU
cargo build --release --features cuda      # + CUDA (no CUDA toolkit needed to build)
./target/release/longlive check            # every kernel and rollout vs the CPU reference, on your GPU
./target/release/longlive check --backend tpu   # on a Cloud TPU VM (pip install libtpu); see docs/design.md
```

Try the whole path without weights (tiny model, CPU):

```bash
./target/release/longlive long --synthetic --backend cpu --variant longlive2 --story story.json --memory anchors
```

### Weights

```bash
python3 -I scripts/convert_longlive.py longlive_base.pt longlive-1.3b.safetensors      # Efficient-Large-Model/LongLive-1.3B
python3 -I scripts/convert_longlive.py lora.pt longlive-1.3b-lora.safetensors
python3 -I scripts/convert_longlive.py model_bf16.pt longlive2-5b.safetensors          # LongLive 2.0 (LoRA merged)
```

The text encoder and tokenizer come from the Wan Diffusers trees
(`text_encoder/`, `tokenizer/tokenizer.json`); the decoder is TAEHV's
`taew2_1.safetensors` (Wan 2.1) or `taew2_2.safetensors` (Wan 2.2).

### LongLive 1.0: interactive prompt switches

```bash
./target/release/longlive long --variant longlive \
    --transformer longlive-1.3b.safetensors --lora longlive-1.3b-lora.safetensors \
    --tae taew2_1.safetensors --text-encoder wan/text_encoder --tokenizer wan/tokenizer/tokenizer.json \
    --prompt "A red fox trots through fresh snow at dawn" --prompt "~ The fox stops and looks at the camera" \
    --frames 477 --out fox.y4m
```

Each `--prompt` is a shot spread evenly over the video (or `--script
shots.txt`: one per line, `N | prompt` for N blocks, `~` for a switch). A
new shot recaches the window under its prompt, as LongLive's interactive
mode does. The Y4M streams out block by block (`ffmpeg -i fox.y4m fox.mp4`).

`--variant longlive-tri` adds TriAttention's KV compression on the released
calibration of this generator (compiled into the binary): the window pruned
to `--kv-budget` tokens, half of it by default, after every block and every
switch. `--kv-compress FILE` runs another converted calibration on any
LongLive 1.0 variant (`assets/triattention/README.md`); see `docs/design.md`.

### LongLive 2.0: multi-shot, I2V

```bash
./target/release/longlive long --variant longlive2 \
    --transformer longlive2-5b.safetensors --tae taew2_2.safetensors \
    --text-encoder wan22/text_encoder --tokenizer wan22/tokenizer/tokenizer.json \
    --script shots.txt --out film.y4m
```

Every block is 8 latent frames, the first one included (the release's T2V
`inference.yaml`). Each shot after the first is a cut: "The scene
transitions. " before its first block, a pinned shot sink and the RoPE gap
of 8 frames. I2V: encode
the image on the device and pass `--image-latent`:

```bash
./target/release/longlive encode-image picture.png --vae wan22/vae --out picture.safetensors
```

(the Wan 2.2 VAE encoder, matched to diffusers; `scripts/encode_image_wan22.py`
is no longer needed). `--memory-block` writes an Agentic LongLive memory
block instead (the picture fitted to the canvas, held for one 8-latent block).
`--guidance S --negative-prompt …` turns on CFG.

### Stories and memory

```json
{"style": "35 mm film, soft daylight",
 "characters": {"Anna": "a woman in her thirties, short red hair, green coat"},
 "locations": {"kitchen": "a small sunlit kitchen with blue tiles"},
 "shots": [
   {"prompt": "Anna pours coffee", "characters": ["Anna"], "location": "kitchen", "seconds": 5},
   {"prompt": "A tram passes in the rain", "camera": "static", "seconds": 3},
   {"prompt": "Anna sits down", "characters": ["Anna"], "location": "kitchen", "seconds": 5}
 ]}
```

`--story story.json --memory anchors` renders it with the kitchen shot's
anchor recalled for the third shot. `--moviebench
MovieBench/Annotation_Shot_Desc_11.15_V2_160movies/<movie>
--moviebench-first 0 --moviebench-shots 12` takes a MovieBench movie's
first twelve shots.

### LongLive-Plug

```bash
./target/release/longlive plug --family wan22-5b --transformer wan22-dit.safetensors \
    --few-step few_step/adapter_model.safetensors --cfg-lora cfg/adapter_model.safetensors \
    --tae taew2_2.safetensors --prompt "…" --text-encoder … --tokenizer … --out plug.y4m
```

### LongLive Studio

```bash
./target/release/longlive serve --variant longlive \
    --transformer longlive-1.3b.safetensors --lora longlive-1.3b-lora.safetensors \
    --tae taew2_1.safetensors --text-encoder wan/text_encoder --tokenizer wan/tokenizer/tokenizer.json
```

opens the studio at `http://127.0.0.1:7860/`: start a video from a prompt
and type the next ones while it plays (each takes over at the next block),
keep it going, stop it; or write a story of shots, with scene cuts on
`--variant longlive2` and cuts that return to an earlier shot (anchor
memory: the cache is refilled with the video's first block and that
shot's first block before the cut). `--allow-origin
https://longlive-rs.pages.dev` lets the hosted studio at
https://longlive-rs.pages.dev/studio/ use the engine instead.
`--synthetic` runs it all on a tiny random model with no download.

### FastWan clips

`generate`, `encode`, `quantize`, `bench` and the WebGPU / browser engine
are fastwan-rs's FastWan 2.1 path, unchanged; see fastwan-rs's README.

## Weights

`longlive weights` is weights-rs's `trees` command over
`crates/longlive-cli/src/weights.tsv` (trees at the Hub revisions R2 was
published from; one line per variant):

```
longlive weights list                         # trees and variants
longlive weights -v longlive2 --dir /w        # what is on disk, what is missing (offline)
longlive weights fetch -v longlive2 --dir /w --plan plan.json
longlive weights verify --dir /w
```

Trees land at `DIR/<tree>/` with a `.weights.tsv` record. The converted
checkpoints (`longlive-rs`) are in R2 only: R2 comes through a presigned
plan (keys → URLs, h3-rs's `scripts/weights/plan.py`), never keys on a box;
Hub trees need no plan (`HF_TOKEN` for gated repos). `--dry-run` lists
the files and the space needed.

## WebGPU test page

`web/longlive-webgpu-bench.html` runs the backend's WGSL kernels in the
browser on your GPU: conformance against a JS reference, throughput at Wan
shapes, and a per-resolution clip estimate. Serve it over localhost
(`python3 -m http.server -d web`) and open it in Chrome/Edge. Rebuild it
after a shader change with `python3 web/build.py` (a test fails otherwise).

## Layout

```
crates/longlive-core    config, geometry, DMD / UniPC schedules, RoPE, weights, LoRA merge, Backend trait
crates/longlive-cpu     reference backend
crates/longlive-wgpu    WebGPU backend (src/shaders/*.wgsl)
crates/longlive-cuda    CUDA backend (src/kernels.cu, NVRTC + cuBLAS)
crates/longlive-tpu     TPU backend (StableHLO programs through libtpu's PJRT C API)
crates/longlive-model   Wan DiT, causal rollout (K/V ring, sinks, shots, memory), scripts, TAEHV,
                       ×4 upscaler, dense DMD / UniPC pipelines, conformance checker
crates/longlive-text    tokenizer + UMT5-XXL encoder (CPU, bf16 weights in place; projections on the GPU in `serve`)
crates/longlive-cli     the `longlive` binary (check / bench / long / plug / generate / serve / worker)
web/                   demo.html (LongLive Studio, served by `longlive serve`), landing.html, WebGPU test page
scripts/reference/     PyTorch fixtures (diffusers' Wan, LongLive's cache, UniPC, Plug's merge)
scripts/convert_*.py   checkpoints → Diffusers-named safetensors, torch-free
docs/design.md         what is fused and why, what is verified, what is next
```

`cargo test --workspace` runs everything, including the WebGPU conformance
suite when a Vulkan driver is present (`apt install mesa-vulkan-drivers`
gives lavapipe on a machine without a GPU).
