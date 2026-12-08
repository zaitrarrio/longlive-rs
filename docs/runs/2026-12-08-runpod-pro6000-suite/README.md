# 2026-12-08: the LongLive suite on an RTX PRO 6000 Server Edition

RunPod EU-RO-1, one pod on the EU weights volume (`fv-weights-h3-ltx-500`),
pod `koptn33b0t2iti`. The `longlive` binary was built from this branch at
ebf5d9e (`--features cuda`); the `h3` binary of the same round (LongLive-H3)
is h3-rs's, recorded there (`docs/runs/2026-12-08-runpod-pro6000-longlive-h3`).

Card: NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120), driver
595.112.07, 600 W power limit, 2430 MHz max SM clock, 97.9 GB. CUDA,
bf16 activations. Peaks are `nvidia-smi` samples every 0.5 s.

## Checks (`cmd1.log`)

`longlive check --backend cuda`: **193 / 193** at 3e-2 (38 s), and 193 /
193 with `LONGLIVE_CUDA_NO_FP8=1` (the bf16 emulation of the block-scaled
GEMMs). First runs on a GPU of the Wan VAE decoder and encoder ops, the
MXFP8 / NVFP4 cuBLASLt paths, the NVFP4 release's recipes, the 4-bit K/V
cache and the 8-bit attention kernels.

## NVFP4 release conversion (`cmd2.log`)

`convert_longlive.py` on the release files: `model_4o6.pt` → 2.95 GB in
27–29 s, `model_te.pt` → 10.0 GB in 42–44 s, for S4 and S2.

## Runs (`cmd2.log`)

One prompt (a chef tossing vegetables in a flaming wok, a busy kitchen),
seed 0, the Wan2.2 UMT5 text encoder on the CPU. LongLive 2.0 at 1280×704,
509 frames (21.2 s at 24 fps, 16 blocks of 8 latent frames); LongLive 1.0
at 832×480, 477 frames (29.8 s at 16 fps, 40 blocks of 3). Times are the
rollout with the decode inside the loop (`long`'s own line).

| run | flags | rollout | fps | first frames | peak |
|---|---|---|---|---|---|
| LongLive 2.0 bf16, TAEHV | — | 39.33 s | 12.9 | 1.56 s | 23.4 GB |
| LongLive 2.0 bf16, Wan VAE | `--decoder vae --vae wan22-ti2v-5b/vae` | 164.46 s | 3.1 | 8.72 s | 32.8 GB |
| MXFP8 | `--weights mxfp8` | 34.45 s | 14.8 | 1.28 s | 19.2 GB |
| NVFP4 W4A4 | `--weights nvfp4` | 31.54 s | 16.1 | 1.10 s | 16.9 GB |
| INT8 Q·Kᵀ | `--attn8 qk8` | 35.42 s | 14.4 | 1.50 s | 23.5 GB |
| FP8 P·V | `--attn8 pv8` | 32.46 s | 15.7 | 1.45 s | 23.6 GB |
| MXFP8 + pv8 + Wan VAE | | 152.69 s | 3.3 | 8.30 s | 28.6 GB |
| NVFP4 S4, 4o6 (release) | `--variant longlive2-nvfp4-s4` | 34.76 s | 14.6 | 1.24 s | 9.8 GB |
| NVFP4 S4, TE recipe | `… -te.safetensors` (`nvfp4-te`) | 33.14 s | 15.4 | 1.13 s | 10.1 GB |
| NVFP4 S4, 4o6, bf16 K/V | `--kv-quant off` | 33.20 s | 15.3 | 1.21 s | 16.9 GB |
| NVFP4 S4, 4o6, Wan VAE | | 160.33 s | 3.2 | 8.40 s | 19.1 GB |
| NVFP4 S2, 4o6 | `--variant longlive2-nvfp4-s2` (2 steps) | 22.95 s | 22.2 | 0.87 s | 9.8 GB |
| NVFP4 S2, TE | | 21.89 s | 23.3 | 0.80 s | 9.8 GB |
| NVFP4 S2, 4o6, bf16 K/V | `--kv-quant off` | 21.95 s | 23.2 | 0.85 s | 16.9 GB |
| LongLive 1.0, TAEHV | `--variant longlive` + LoRA | 23.40 s | 20.4 | 0.38 s | 8.4 GB |
| LongLive 1.0, Wan VAE | `--decoder vae --vae wan21-t2v-14b/vae` | 57.50 s | 8.3 | 1.05 s | 12.4 GB |

Quality (`ll2-sheets.jpg`: rows bf16 TAEHV, bf16 VAE, MXFP8, NVFP4, qk8,
pv8, MXFP8 + pv8 + VAE; `nvfp4-sheets.jpg`: S4 4o6, S4 TE, S4 bf16 K/V,
S4 VAE, S2 4o6, S2 TE, S2 bf16 K/V; `ll1-sheets.jpg`: TAEHV, VAE; frames
0 / 120 / 250 / 380 / 470):

- Every LongLive 2.0 recipe is clean and holds the scene for 21 s. The
  8-bit and 4-bit recipes are other samples of it (against the bf16 clip:
  qk8 17.1 dB, pv8 16.9 dB, MXFP8 16.2 dB, NVFP4 15.8 dB).
- The Wan VAE decodes the same latents as TAEHV at 35.9 dB (LongLive 2.0)
  and 36.9 dB (1.0) from TAEHV's output, with finer texture; the NVFP4 S4
  clip's VAE decode is 33.7 dB from its TAEHV one.
- The NVFP4 release's S4 checkpoints are clean in both recipes and with
  the bf16 cache (TE 14.7 dB, bf16 K/V 15.0 dB from 4o6: other samples).
  The 4-bit K/V cache halves the run's peak (16.9 → 9.8 GB) at no cost in
  time. S2 (two UniPC steps a block, 23 fps) is clean but more saturated,
  and fast motion smears (a flying ladle of vegetables blurs into a
  streak).

The Wan VAE is the slow part: ~125 s of the LongLive 2.0 run's 164 s, ~34 s
of LongLive 1.0's 57.5 s, against TAEHV's few seconds. That pod ran out of
account credit during the SGLang command and was terminated before the
profile ran; the profile, the CUDA checks and the im2col + cuBLAS convs that
took the LongLive 2.0 VAE run to 107 s are in
`2026-12-08-runpod-pro6000-vae-gemm`.
