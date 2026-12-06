# 2026-12-06: round 3 — LongLive-Plug on real weights: the CFG adapter alone, the CFG-weight sweep, and a side-by-side with the release

RunPod EU-RO-1, one pod on the EU weights volume (`fv-weights-h3-ltx-500`), up 19:44–20:34 UTC. The binary was built from main 0f5627d.

Card: NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120), driver 595.112.07, 600 W power limit, 2430 MHz max SM clock. CUDA build, bf16 activations, TAEHV decode.

The command logs are `cmd1.log` … `cmd3.log` and `boot.log`, with URLs stripped.

## Plug on Wan2.1-1.3B: no adapters exist

LongLive-Plug lists Wan2.1-1.3B as a downstream model. However, the Efficient-Large-Model collection on Hugging Face publishes Plug adapters only for:
- MiniMax-H3;
- Wan2.1-T2V-14B;
- Wan2.2-TI2V-5B.

Each of those has a few-step and a CFG adapter. `plug --family wan21-1-3b` therefore has nothing to load, and that row stays unrun until a 1.3B adapter is released. This round runs instead the two Plug modes not run before, on both published Wan families:
- the CFG adapter on its own: its native recipe, 50 steps, one pass per step;
- the CFG weight on the 4-step recipe.

## Inputs (`cmd1.log`, 97 s)

- From R2 `fv-weights`:
  - the Wan2.1-T2V-14B Diffusers transformer (12 shards, f32);
  - Plug's 14B few-step and CFG adapters;
  - the 5B CFG adapter in its released PEFT form, for the release.
- From the volume:
  - our converted trees (`longlive-rs/`, which holds the 5B adapters; all sha256 OK);
  - the Wan2.2 text encoder and tokenizer;
  - the dense Wan2.2-TI2V-5B transformer.
- From Hugging Face: Wan-AI/Wan2.2-TI2V-5B in the original format the release loads.

The release venv uses the same recipe as round 2: torch 2.8.0 cu128, diffusers 0.31.0, transformers 4.57.6, peft, and the SDPA twin for `flash_attention`.

## Runs (`cmd2.log`)

All runs use the same prompt ("A golden retriever runs along a beach at sunset, …") and seed (20261000), so every run of a family starts from the same noise. Each family is run six ways:

| run | recipe |
|---|---|
| `fewstep` | few-step adapter ×1, UniPC 4 at shift 5, guidance 1 |
| `fewstep-cfg05` | few-step ×1 + CFG ×0.5: the release's recipe |
| `fewstep-cfg10` | few-step ×1 + CFG ×1.0 |
| `cfg-50` | CFG adapter ×1 alone, UniPC 50 at shift 5, guidance 1: the adapter's native recipe |
| `base-g1-50` | the downstream model alone, 50 steps, guidance 1 |
| `base-g5-50` | the downstream model alone, 50 steps, real CFG 5 against Plug's default negative prompt: the teacher the CFG adapter was distilled from (two forwards per step) |

### Wan2.2-TI2V-5B, 125 frames at 1280×704

Sheets: `p5-recipe.jpg` (rows: fewstep, cfg05, cfg10) and `p5-50step.jpg` (rows: base g1, CFG adapter, teacher g5).

| run | result | denoise |
|---|---|---|
| fewstep | two dogs from the first frame, saturated sunset | 6.89 s (4 × 1.72 s) |
| fewstep-cfg05 | one dog; a second dog joins halfway | 6.89 s |
| fewstep-cfg10 | one dog throughout; a sand spray turns into a blob in the last frames | 6.90 s |
| cfg-50 | clean, photographic: one dog in the surf under a pink sky | 87.6 s (50 × 1.75 s) |
| base-g1-50 | washed out; the same pink sky and pier, the dog walks into the camera and out of frame | 87.8 s |
| base-g5-50 | clean, a different framing of the same beach | 176.0 s (50 × 3.52 s) |

Load: 13–20 s.

### Wan2.1-T2V-14B, 81 frames at 832×480

Sheets: `p14-recipe.jpg` and `p14-50step.jpg`, rows as above.

| run | result | denoise |
|---|---|---|
| fewstep | clean; one dog trotting left through the shallows | 20.96 s (4 × 5.24 s) |
| fewstep-cfg05 | the same shot, slightly more contrast | 20.92 s |
| fewstep-cfg10 | the same shot, over-saturated, glittering highlights | 20.95 s |
| cfg-50 | clean: the dog runs along the waterline into the sun | 266.1 s (50 × 5.32 s) |
| base-g1-50 | the dog is a blur splashing in brown surf; its body comes apart | 265.7 s |
| base-g5-50 | clean: the same composition as cfg-50, the sun lower | 532.3 s (50 × 10.6 s) |

Load: 46–66 s.

`fewstep` and `fewstep-cfg05` are **byte-identical** (mp4 md5) to round 2's `plug14b-fewstep` and `plug14b`. Those came from the previous binary, on another pod.

### How close the CFG adapter gets to the teacher

The model card's metric is the latent gap ratio ‖student − teacher‖ / ‖base − teacher‖ on the same noise. Its release metadata gives 0.767 (23.3 % closure), averaged over 8 held-out prompts, for the 14B; it publishes no number for the 5B. Here, on one prompt (the `gap.log` lines in `cmd2.log`):

| family | ‖cfg-50 − teacher‖ / ‖base-g1-50 − teacher‖ | cosine with the teacher's latent: base g1 / cfg-50 | the 4-step runs' cosine |
|---|---|---|---|
| 14B | **0.687** (31.3 % closure) | 0.582 / 0.841 | 0.36–0.41 |
| 5B | **0.890** (11.0 % closure) | 0.739 / 0.800 | 0.19–0.24 |

What the numbers and sheets say:
- **The CFG adapter works through our merge.** One pass per step lands between the base and the two-pass teacher, nearer the teacher. On the 14B it is visibly the teacher's shot at half the cost.
- **The 4-step recipe makes a different sample from the teacher**, whatever the CFG weight (latent cosine ≤ 0.41). That is expected of a DMD few-step student; its clips are clean.
- **The CFG weight acts like a guidance scale on the 4-step recipe.** On the 14B it adds contrast and saturation, with 1.0 too much. On the 5B it also decides the composition (two dogs → one). The release's 0.5 is a middle setting, not a fixed point.

## Side-by-side with the release (`cmd3.log`)

`release_side_by_side.py` runs LongLive-Plug's own `inference.py`:
- `--config configs/wan22_cfg.yaml`;
- the released PEFT adapter at its config's scale;
- 50 UniPC steps, guidance 1, seed 0, 32 latent frames.

The release's noise is regenerated and its sha checked. `plug --cfg-lora … --cfg-weight 1.0 --steps 50` then runs on those draws, once on the release's prompt embeddings and once on our UMT5's. Sheet `sbs-cfg5b.jpg` rows: the release (Wan VAE), ours on the release's embeddings, ours on our UMT5 (TAEHV).

| latents [48, 32, 44, 80] | release embeds | our UMT5 | our two runs against each other |
|---|---|---|---|
| all frames | **cos 0.9852, 35.6 dB** (rel 0.172) | cos 0.9722, 32.8 dB | cos 0.9836, 35.2 dB |
| frame 0 / 16 / 31 (release embeds) | 0.9891 / 0.9905 / 0.9803 | | |

All three clips are the same shot frame for frame: the dog's path, gait, waves and sun line up.

Over 50 steps the release and we agree better (cos 0.985) than the 4-step few-step recipe did in round 2 (0.967). The reason: the CFG-only path has no few-step jumps to amplify a difference. The disagreement is the same size as between our own two runs, which differ only in prompt-embedding rounding. As in round 2, there is no contract mismatch to chase.

The release's run took 301 s, including its model load and the Wan VAE decode. Ours took 113 s wall (load 14 s, denoise 87.6 s).
