# 2026-12-08: Wan VAE decoder convs as im2col + cuBLAS (RTX PRO 6000 Server Edition)

RunPod pod, RTX PRO 6000 Blackwell Server Edition (sm_120; driver and power limit in `cmd4.log`), no
network volume: the 112 files (91.75 GB) the round needed came from R2
(`fv-weights`) with `weights plan -j 32` in 166 s (0.55 GB/s,
`cmd1-fetch.log`). Binary: commit dc8c503 (`vae-conv-gemm`), sha256
`cf14fcd5…`. Commands: `cmd2.sh` (URLs redacted), output `cmd2.log`.

## Checks

`longlive check --backend cuda`: **201 / 201** at 3e-2, plain and with
`LONGLIVE_CUDA_CONV_CHUNK_MB=1` (every GEMM conv cut into pixel ranges of one
frame). These are the first CUDA runs of the 18 Wan 2.2 VAE encoder cases, the
13 VAE decoder cases and the 8 GEMM-conv cases.

## Clips (same prompt and seed as `2026-12-08-runpod-pro6000-suite`)

| run | frames | rollout | fps | first frames | peak |
|---|---|---|---|---|---|
| LongLive 2.0 bf16, Wan VAE, GEMM convs | 509 @ 1280×704 | **107.08 s** | 4.8 | 5.39 s | 33.5 GB |
| same, `LONGLIVE_CUDA_CONV=mma` (old kernel) | 509 | 167.21 s | 3.0 | 8.86 s | 32.8 GB |
| LongLive 2.0 bf16, TAEHV | 509 | 42.08 s | 12.1 | 1.72 s | 23.9 GB |
| LongLive 2.0 MXFP8 + pv8, Wan VAE | 509 | 95.16 s | 5.3 | 4.98 s | 29.1 GB |
| LongLive 2.0 NVFP4 S4 (4o6, 4-bit K/V), Wan VAE | 509 | 102.65 s | 5.0 | 5.07 s | 20.1 GB |
| LongLive 1.0, Wan 2.1 VAE | 477 @ 832×480 | 55.95 s | 8.5 | 1.01 s | 13.2 GB |

The GEMM path makes the LongLive 2.0 VAE rollout 1.56× faster (167.2 →
107.1 s; the suite round's 164.5 s was the old kernel on another pod). GEMM
against the old kernel's clip: **45.4 dB** (Y 44.3), bf16 rounding plus the
H.264 encode of both; the Wan VAE against TAEHV on the same latents 35.9 dB, as
before. LongLive 1.0's Wan 2.1 VAE is unchanged (57.5 → 56.0 s): at 832×480
the decode is a small part of the rollout. All clips clean
(`gemm-sheets.jpg`: rows are LongLive 2.0 bf16 VAE, MXFP8 + pv8 VAE, NVFP4 S4
VAE, LongLive 1.0 VAE; every 100th frame).

## Profile (`LONGLIVE_PROFILE=1`, 125 frames, synced per op)

Denoise 7.45 s in ops (attention 44 %, GEMMs 384 TFLOP/s). Decode 18.46 s in
ops, GEMMs 7.30 s at 285 TFLOP/s; what is left around them:

| op | ms | share |
|---|---|---|
| conv im2col (frame-major) | 5636 | 30.5 % |
| alloc (zeroed) | 2373 | 12.9 % |
| attention (wide heads, the 1-head mid block) | 1496 | 8.1 % |
| channel_norm | 532 | 2.9 % |
| copy (dtod) | 525 | 2.8 % |
| conv bias / epilogue | 442 | 2.4 % |

The next decode steps are the im2col (an implicit-GEMM conv or a cuDNN conv
would skip writing the columns) and the 4591 zeroed allocations per decode
(a buffer pool, as fastwan-rs's TAEHV `DecodeState::pool`).
