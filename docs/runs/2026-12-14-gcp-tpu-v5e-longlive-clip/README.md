# 2026-12-14: a LongLive 1.0 clip on a Cloud TPU v5e

The first real-weight clip on the TPU backend. Hardware: Cloud TPU v5e
`v5litepod-1` (one TPU v5 lite chip, 16 GB HBM), us-south1-a, runtime
`v2-alpha-tpuv5-lite`; libtpu 0.0.21 (PJRT C API 0.75); commit cf75efa.
The VM ran `clip.sh` (bucket and account redacted): weights from the Hub
(`Efficient-Large-Model/LongLive-1.3B` cda9138, converted on the VM with
`scripts/convert_longlive.py`; `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` 0fad780
for UMT5, the tokenizer and the Wan 2.1 VAE: 515 s, 30 GB), then

    longlive long --backend tpu --variant longlive \
      --transformer longlive-1.3b.safetensors --lora longlive-1.3b-lora.safetensors \
      --text-encoder text_encoder --tokenizer tokenizer/tokenizer.json \
      --decoder vae --vae vae --prompt "a fox running through snow" --seed 1 --frames 81

Result (`ll1-fox-tpu.mp4`, `ll1-fox-tpu-sheet.jpg`): 832×480×81 (5.1 s at
16 fps), bf16 activations, the Wan 2.1 VAE decoding block by block (TAEHV
is R2-only). Clean: one fox, one scene, steady motion, the same scene as
the CUDA runs' fox prompt.

| | time |
|---|---|
| prompt (UMT5 on the VM's CPU) | 3.0 s |
| load (DiT + LoRA merge + VAE) | 11.1 s |
| block 0 (first call of every program) | denoise 91.4 s, decode 1039.7 s |
| block 1 | denoise 4.9 s, decode 12.7 s |
| blocks 2–6, each (12 frames, 4 DMD steps) | denoise 4.94–6.04 s, decode 1.66 s |
| whole run | 1183 s, of which 1143 s compiling 167 programs |

Steady state is ~6.6 s per 12-frame block (~1.8 fps) against the RTX PRO
6000 Server Edition's 0.47 s + 0.11 s with TAEHV (not the same decoder).
Compile time dominates: the Wan VAE decoder's conv programs took ~17 min
to compile on the first block; a compile cache (PJRT's persistent cache, or
one process serving many clips) would remove it from every later run. The
denoise is one TPU call per op (7671 attention, 6454 linear, 4200
head_split calls in this clip) with no fusion: that is the next thing to
measure, not a tuned number.
