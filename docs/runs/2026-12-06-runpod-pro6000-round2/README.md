# 2026-12-06: round 2 — I2V, History Forcing, Plug on Wan2.1-14B, MovieBench, and a side-by-side with the release

RunPod EU-RO-1, one pod on the EU weights volume (`fv-weights-h3-ltx-500`), up 18:35–19:17 UTC. The binary was built from this branch: main 25a42e1 plus the noise-replay change.

Card: NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120), driver 595.112.07, 600 W power limit, 2430 MHz max SM clock. CUDA build, bf16 activations, TAEHV decode inside the loop.

The command logs are `cmd1.log` … `cmd5.log` and `boot.log`. URLs are stripped from them, and so are the per-shot prompt lines of the MovieBench run (MovieBench's annotations are not redistributed here).

## Inputs (`cmd1.log`)

From R2 `fv-weights`:
- the Wan2.1-T2V-14B Diffusers transformer (12 shards, f32);
- LongLive-Plug's Wan2.1-T2V-14B adapters (few-step, native keys, bf16, rank 128; CFG, PEFT keys, f32);
- the release's own checkpoints for the side-by-side: `longlive_base.pt`, `lora.pt` and `model_bf16.pt` (LongLive 2.0, the merged generator), and Plug's Wan2.2-TI2V-5B few-step adapter.

From Hugging Face (owner-approved for this round):
- Wan-AI/Wan2.1-T2V-1.3B and Wan-AI/Wan2.2-TI2V-5B, in the original format the release loads;
- `xzxxntxdy/History-Forcing` `dmd/model.pt`.

History Forcing's weights carry **no stated licence**. They were used for evaluation on the pod only and were not copied to the volume or R2.

From the volume: our converted trees (`longlive-rs/`), the Wan2.2 text encoder and tokenizer, the dense Wan2.2-TI2V-5B transformer and its VAE.

The release venv:
- torch 2.8.0 (cu128), diffusers 0.31.0, transformers 4.57.6, peft 0.22.0, plus the release's other requirements;
- `easydict`, installed after the first attempt;
- no flash-attn (see "Side-by-side").

## Runs (`cmd2.log`)

| run | command | result | time |
|---|---|---|---|
| History Forcing, 60 s | `long --variant history-forcing` (MemRoPE, α 0.01 / 0.1, cache 12, sink 3), the DMD EMA generator through `convert_self_forcing.py`, 957 frames 832×480 | one fox, one forest for the whole minute; the framing drifts into a close-up of the fox over the clip (`hf-60s-sheet.jpg`) | 48.6 s, 19.7 fps, first frames at 0.37 s |
| Plug, Wan2.1-T2V-14B, few-step ×1 + CFG ×0.5 | `plug --family wan21-14b`, 81 frames 832×480, UniPC 4 at shift 5 | clean (`plug14b-sheet.jpg`) | denoise 20.9 s (4 × 5.2 s), decode 0.29 s, load 66 s |
| Plug, Wan2.1-T2V-14B, few-step only | as above, no CFG adapter | clean, a near-identical sample (`plug14b-fewstep-sheet.jpg`) | 20.9 s denoise |
| MovieBench, anchor memory | `long --variant longlive2 --moviebench …/0001_American_Beauty --moviebench-first 40 --moviebench-shots 8 --memory anchors`, 669 frames 1280×704 | see below (`mb-memory-sheet.jpg`) | 54.6 s, 12.3 fps |
| MovieBench, no memory | the same without `--memory` | see below (`mb-nomemory-sheet.jpg`) | 52.3 s, 12.8 fps |
| I2V | `encode_image_wan22.py` on a 1280×704 still (5 s), then `long --variant longlive2 --image-latent`, 509 frames | the subject, kitchen and light of the picture are kept; the red hair turns pink, and late in the clip a faint second figure shows in the tiles (`i2v-ours-sheet.jpg`). The release's own I2V turns the hair pink as well (`sbs-i2v.jpg`) | 39.5 s, 12.9 fps |

### MovieBench

Eight shots from American Beauty. Shots 0–4 are office or desk shots with Lester or Brad. Shots 5 and 6 are exteriors: the house next door with a moving van, and a car pulling into the Burnhams' driveway. Shot 7 is inside the car.

Both runs keep the office set and its two men across the first five shots. Neither makes the cut to the exteriors cleanly:
- The moving-van shot is one block (block 16) and never leaves the office.
- The driveway shot (blocks 17–19) puts the silver Mercedes and a picket fence inside the office.

With memory, the office shots hold their layout and wardrobe more steadily. The memory log shows the recalls the anchor bank made, for example `block 14: memory [shot 0, shot 2] (recalled shot 2, score 1)`.

Encoding the 13 composed shot prompts took 149 s, about 11.5 s per prompt, against 4–5 s for one short prompt. These prompts are long, because the character and location cards are composed into every shot.

## Side-by-side with the release (`cmd4.log`, `cmd5.log`)

`scripts/reference/release_side_by_side.py` runs the release's own `inference.py`. Its argument parsing, checkpoint loading, PEFT LoRA wrapping, bf16 cast and dataset are all the release's. Observers record:
- every `torch.randn` / `randn_like` draw;
- the prompt embeddings `[512, 4096]`;
- the I2V image latent;
- the clean output latents.

`longlive long` / `plug` then run with `--noise-replay` on those draws. Each case runs twice:
- `embeds`: the release's prompt embeddings (`--embeds`), which isolates the DiT, cache and sampler;
- `te`: our own UMT5 on the same prompt.

`compare_side_by_side.py` compares the latents. rel = ‖ours − release‖ / ‖release‖; PSNR is over the release latent's peak-to-peak range.

The release asserts flash-attn in `flash_attention` (2.0's cross-attention and Plug call it directly; only `attention()` falls back to SDPA). The script therefore replaces it with an SDPA twin when flash-attn is missing. The twin has the same casts and the same `q_lens` / `k_lens` varlen semantics. It matches a hand-written masked attention to bf16 rounding (4e-3), and `context_lens` is None on these paths in any case. The first attempt (`cmd3.log`) failed on that assertion and on the missing `easydict`.

| case | latents | release embeds: block 0 | release embeds: all | our UMT5: all | our two runs against each other: all |
|---|---|---|---|---|---|
| LongLive 1.0 (base + LoRA, DMD 4 with re-noise, 10 blocks) | [16, 30, 60, 104] | cos 0.9917, 36.0 dB | cos 0.9508, 27.5 dB | cos 0.8653, 23.2 dB | cos 0.8890 (block 0: 0.9548) |
| LongLive 2.0 T2V (UniPC 4, 6 blocks) | [48, 48, 44, 80] | 0.9823, 35.3 dB | 0.8887, 27.9 dB | 0.9164, 29.2 dB | 0.9099 (block 0: 0.9912) |
| LongLive 2.0 I2V (frame 0 clamped, 6 blocks) | [48, 48, 44, 80] | 0.9925, 38.1 dB | 0.8995, 27.4 dB | 0.9020, 27.5 dB | — |
| Plug, Wan2.2-TI2V-5B, few-step, 4 steps (dense) | [48, 32, 44, 80] | — | 0.9667, 32.0 dB | 0.9666, 32.0 dB | 0.9769, 34.2 dB |
| Plug, 2 steps | | — | 0.9764, 33.8 dB | 0.9761, 33.7 dB | 0.9862, 36.1 dB |
| Plug, **1 step** (one DiT forward) | | — | **0.9963, 40.2 dB** (rel 0.0875) | 0.9958, 39.8 dB | 0.9973, 41.8 dB |

The I2V image latent is our `encode_image_wan22.py` (diffusers' Wan 2.2 VAE) against the release's encoder of the same picture: rel 0.0100, cosine 0.99995, 59.2 dB.

What the numbers say:
- **There is no contract mismatch.**
  - In I2V, frame 0 is identical (the clamp), frame 1 is at 50.0 dB, frame 2 at 47.0 dB, frame 3 at 40.1 dB. The error then grows frame by frame through the cache.
  - Every rollout starts at cosine 0.98–0.99 in its first block and drifts as the blocks build on each other.
  - Decoded, every case is the same scene, subject, framing and motion as the release, frame for frame (`sbs-*.jpg`: the release on top, decoded with its Wan VAE; ours below with TAEHV).
- **The rollouts amplify any small difference.** Our own two runs differ only in the prompt embeddings (the release's bf16 T5 output against our UMT5's), yet they move apart about as far as either moves from the release.
  - In LongLive 1.0's first block they differ more (0.9548) than our `embeds` run differs from the release (0.9917).
  - The release-vs-ours gap is therefore inside the pipelines' sensitivity to rounding, not a separate error.
- **One DiT forward agrees to 0.9963 (40 dB)**, uniformly across frames (rel 0.074–0.091 per frame; the end frames are best).
  - The steps compound it: 0.9963 → 0.9764 → 0.9667 at 1 / 2 / 4 steps.
  - What remains is precision, and this round does not apportion it:
    - bf16 kernels against bf16 kernels with different reduction orders;
    - the release's unmerged bf16 PEFT LoRA against our adapter merged in f32 before the bf16 weight;
    - the release's bf16 latents between steps against our f32 ones.

The release runs took 80–100 s each, including model loading, through SDPA rather than its intended flash-attn. They are not speed measurements.

## Not covered

- Plug on Wan2.1-14B against the release: it would need ~70 GB of the 14B original-format weights.
- LongLive 1.0's prompt switches and LongLive 2.0's multi-shot cuts against the release: these cases were single-prompt.
- History Forcing against its own code: its release is not part of NVlabs/LongLive.
