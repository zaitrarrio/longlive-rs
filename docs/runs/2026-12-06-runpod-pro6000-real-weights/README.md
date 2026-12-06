# 2026-12-06: first real-weight LongLive runs, RTX PRO 6000 Server Edition

RunPod EU-RO-1, two pods on the EU weights volume (`fv-weights-h3-ltx-500`)
one after the other:
- **Main pod:** binary from main 564d3ef.
- **Fix pod:** binary from this branch, carrying the LongLive 2.0 block-layout fix.

Card: NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120), driver
595.112.07, 600 W power limit, 2430 MHz max SM clock, 97.9 GB; 256 CPUs,
755 GB RAM. CUDA build (`--features cuda`), bf16 activations; WebGPU on
Vulkan through the NVIDIA driver (`vulkaninfo`: NVIDIA, not llvmpipe).

## Weights (`fetch-convert.log`, `r2-upload.log`, `r2-readback.log`)

Sources in R2 `fv-weights`:
- `longlive-1.3b-safetensors/eu-20261011/{longlive_base,lora}.safetensors`
- `longlive2-5b/8521079b…/model_bf16.pt` (the merged generator)
- `auxiliary/tae/eu-20261011/taew2_{1,2}`
- `longlive-plug/wan22-ti2v-5b-{few-step,cfg}`

`scripts/convert_longlive.py` (torch-free) converted them in 4 s, 1 s and
16 s. All three outputs have 825 or 600 tensors under Diffusers names. The
2.0 DiT's keys and shapes equal the Diffusers Wan2.2-TI2V-5B transformer's,
and sampled tensors sit at cosine 0.9987–1.0000 from the base model, as
expected for a finetune.

| file | bytes | sha256 |
|---|---|---|
| longlive-1.3b.safetensors (f32) | 5676070904 | ccea40dd…33b9 |
| longlive-1.3b-lora.safetensors (f32, rank 256) | 1399915168 | b2cd9e9b…3445 |
| longlive2-5b.safetensors (bf16) | 9999660192 | 4a1e3764…a8c |
| taew2_1.safetensors | 22642902 | 04766eac…93f |
| taew2_2.safetensors | 22848048 | b84609b2…5325 |
| plug/wan22-ti2v-5b-cfg.safetensors | 644949288 | c16212b4…44d4 |
| plug/wan22-ti2v-5b-few-step.safetensors | 1289824400 | 69807b3b…1563 |

Destinations (add-only, full hashes in each `sha256.txt`):
- **EU volume:** `/workspace/weights/longlive-rs/`, with `.fv-source`
  `h3-rs-longlive`, `.fv-revision` `longlive-rs-564d3ef-20261206` and
  `.complete`. Every file was checked with `sha256sum -c` after the copy.
- **R2:** `fv-weights/weights/longlive-rs/564d3ef-20261206/`, uploaded by
  presigned multipart (77 parts, 142 s; the pod holds no R2 credential).
  A second pod read every object back and hashed it: all match `sha256.txt`.

The text encoder, tokenizer and dense Wan2.2-5B DiT are the volume's existing
`wan22-ti2v-5b/` tree, staged to the container disk in 16 s / 33 s.

Licences differ per source:
- LongLive-1.3B: cc-by-nc-sa-4.0 (non-commercial).
- LongLive-2.0-5B: NVIDIA Open Model License.
- Plug adapters: apache-2.0.

The old converter wrote `Apache-2.0` into every file's metadata. That string
is wrong for both LongLive checkpoints, and the trees are add-only, so the
files keep it. The converter now writes `--license` or a pointer to the
model card.

## Checks (`check.log`)

| backend | result | tolerance |
|---|---|---|
| CUDA | 83 / 83 | 3e-2 |
| WebGPU | 83 / 83 | 2e-3 (32 s on the card) |

Both suites include every LongLive rollout case: 1.0 switches, Infinity-RoPE,
2.0 cuts, I2V with CFG 3, and anchor-memory prefills.

## Clips

Speeds are wall time of the generate loop, including the TAEHV decode inside
it. Load and prompt encoding are listed apart.

| run | variant | size | result | speed |
|---|---|---|---|---|
| `ll1-fox` | LongLive 1.0 | 832×480×477 (29.8 s) | clean, one scene | 23.0 s, **20.8 fps**, first frames 0.38 s; 0.47 s denoise + 0.11 s decode per 12-frame block; load 5.6 s |
| `ll1-switch` | 1.0, 3 prompts with recache | 832×480×477 | follows each prompt (trot → sit and look → leap into snow), same fox and forest | 24.2 s, 19.7 fps |
| `ll1-infinity-60s` | 1.0 Infinity-RoPE | 832×480×957 (59.8 s) | one scene for the whole minute, slight desaturation in the last quarter | 48.4 s, 19.8 fps |
| `plug-wan22` | Plug on Wan2.2-TI2V-5B, few-step + CFG ×0.5 | 1280×704×125 | photographic, clean | denoise 6.9 s (4 × 1.73 s), decode 0.35 s; load 22.4 s (f32 DiT + two LoRA merges) |
| `ll2-*` (after fix) | LongLive 2.0 | 1280×704×509 (21.2 s) | photographic, clean, cuts land on block boundaries | 38.9 s, **13.1 fps**; 2.25 s denoise + 0.34 s decode per 32-frame block; load 13–15 s, prompts 16–26 s |

The LongLive 2.0 story (`story.json` in `ll2-after-fix.log`: kitchen → street
→ kitchen) was run with and without anchor memory:
- **`--memory anchors`:** recalls shot 0 (location + character, score 3) at
  the second cut, and the third shot comes back to the same teal kitchen and
  the same red-haired woman.
- **Without memory:** she ends up drinking coffee in the neon street.

See `ll2-fix-all.jpg`: rows 1–3 are the shots script, rows 4–6 the story
with memory, rows 7–9 without. In the plain multi-shot script, street neon
leaks into the third shot's kitchen window. That is the rolling window
carrying street frames past the cut, which the release does as well
(`shot_clean_recache` is off there).

## The LongLive 2.0 bug and its fix

On main, every LongLive 2.0 clip was cartoon or anime-like, and glitter-like
speckles grew block by block within each shot (`ll2-shots-sheet.jpg`,
`ll2-story-before-fix.jpg`, `ll2-rel-sheet.jpg`). That held even for the
release's own photoreal example prompt.

What ruled things out:
- Plug on the dense Wan2.2-5B, with the same TAE and the same UniPC, was
  photographic, so the 5B forward and the decoder are fine.
- CUDA and WebGPU made the same scene (`short-cmp.jpg`; luma PSNR 28 dB at
  frame 0, 14 dB by frame 64 as the rollouts drift apart), so it is not a
  CUDA kernel.
- The converted weights match the base model's layout and values.

The cause was the block layout. The preset started T2V with a one-frame
block (`independent_first_frame`), but the release's T2V `inference.yaml`
leaves that off: every block, including the first, has 8 latent frames.
Only `inference_i2v.yaml` turns it on, and there frame 0 of the first
8-frame block is clamped to the image.

The model never saw a lone first frame, and every later block attends to it
through the sink. With whole blocks from frame 0 the same prompts and seed
give photographic, speckle-free clips (`ll2-fix-all.jpg`). The release's
"real girl" example prompt still renders as a clean cartoon
(`ll2-rel-fix-sheet.jpg`), which looks like how the model renders that prompt.

Speeds before and after the fix are the same per block.

## Not run here

- I2V: needs an image latent from `scripts/encode_image_wan22.py`.
- History Forcing.
- Plug on Wan2.1-14B.
- `--moviebench`.
- A comparison with the release's PyTorch pipeline: it loads the
  original-format Wan2.2 `.pth` T5 / VAE files, which are not in R2 or on
  the volume.
