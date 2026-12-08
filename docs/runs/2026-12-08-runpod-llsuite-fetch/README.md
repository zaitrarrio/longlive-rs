# 2026-12-08: LongLive suite checkpoints to the EU volume and R2

The owner approved these downloads ("yes, download the checkpoints and book
the GPU round"). They are the inputs of the suite's GPU round:

- LongLive-H3, run by h3-rs `--variant longlive-h3`;
- the LongLive 2.0 NVFP4 releases, run by `--variant longlive2-nvfp4-s4 | -s2`;
- Agentic LongLive's planner and checker, plus the planner's EAGLE-3 draft,
  served by LongLive Studio's `nvidia` agent provider.

Each tree is at its pinned Hugging Face revision. Both copies are add-only:

- volume: `fv-weights-h3-ltx-500` (EU-RO-1), at `/workspace/weights/<tree>/`;
- R2: `fv-weights/weights/<tree>/<rev12>/`.

Each tree holds `sha256.txt`, `.complete`, `.fv-revision` and `.fv-source`.

| tree | source @ revision | files | size |
|---|---|---|---|
| `longlive-h3` | `Andyson/LongLive-H3` @ 73faf0f2f78e | 48 | 66.29 GB |
| `longlive2-5b-nvfp4-s4` | `Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S4` @ 427ffb75f0a3 | 9 | 12.95 GB |
| `longlive2-5b-nvfp4-s2` | `Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S2` @ 9ab6c9c70db9 | 9 | 12.95 GB |
| `agentic-longlive-planner-qwen3-8b` | `Efficient-Large-Model/Agentic-LongLive-Planner-Qwen3-8B` @ 2c19a33b980b | 21 | 16.75 GB |
| `qwen3.6-35b-a3b-fp8` | `Qwen/Qwen3.6-35B-A3B-FP8` @ c653bba46dfa | 60 | 37.49 GB |
| `qwen3-8b-eagle3` | `Tengyunw/qwen3_8b_eagle3` @ 2a1059d51f62 | 9 | 0.80 GB |
| | | **156** | **147.2 GB** |

Before the fetch the volume grew from 1300 to 1800 GB, with the owner's
approval.

## How

The work ran on one RunPod pod (RTX 4090, EU-RO-1) with the volume mounted.
Commands went over the R2 channel (`h3-rs/scripts/vast/rr.py`), run
`llsuite-dl2-20261208-0335`. The pod held no account key and no R2
credential.

1. **Hugging Face to the volume:** parallel resumable downloads at the
   pinned revisions, then `sha256.txt` written per tree.
2. **Volume to R2:** multipart uploads in 256 MiB parts, 685 parts in all,
   PUT by the pod through presigned part URLs (8 at a time). The upload took
   968 s (about 0.15 GB/s) with no failed parts. The sandbox completed the
   uploads, and every object's size matched.
3. **Read-back:** the pod streamed every object back from R2 through
   presigned GETs and hashed it. 126 of 126 files listed in a `sha256.txt`
   matched, in 674 s. The 30 objects not checked are the manifests
   themselves, the `.complete` / `.fv-*` markers and `.gitattributes`.
4. **Teardown:** the pod was terminated through GraphQL `podTerminate`.

## Licences

The licence is each tree's own (its `LICENSE` / model card). Nothing is
mirrored publicly: the files stay in the private `fv-weights` bucket and on
the volume. LongLive Studio's catalog lists the planner and checker files by
volume path and digest only (`catalog.json` `llm`, never fetched through the
Worker). The EAGLE-3 draft's licence is stated only in its card text, so
treat it as unclear.
