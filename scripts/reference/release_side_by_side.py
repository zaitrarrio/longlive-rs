"""Run the NVlabs LongLive release's own `inference.py` and record what it
needs to be replayed by `longlive long`, so the two pipelines can be compared
tensor by tensor (`compare_side_by_side.py`).

    python release_side_by_side.py --release LongLive/LongLive1.0 \
        --config configs/longlive_inference.yaml --prompt "..." \
        --frames 30 --out /root/sbs/ll1 [--set key=value ...]

The release runs unmodified: this script patches only observers around it
before `runpy` starts `inference.py` (its argument parsing, checkpoint
loading, LoRA wrapping, bf16 cast and dataset are the release's):

- `torch.randn` / `torch.randn_like`: every draw is kept. The release draws
  the whole video's noise once (`[B, F, C, H, W]`, bf16) and, with DMD, one
  `randn_like` per step after the first; `noise.safetensors` holds them in
  the order `longlive long` consumes them (per block: its slice of the
  start noise as `[C, frames, H, W]`, then that block's re-noise draws), f32
  holding the bf16 values exactly.
- `WanTextEncoder.forward`: each prompt's `prompt_embeds` `[512, 4096]`
  (padding zeroed, as the release does), `embeds/<i>.safetensors` for
  `longlive long --embeds`, and `prompts.txt`.
- the pipeline's clean latents `[B, F, C, H, W]`: `latents.safetensors`
  `latents` `[C, F, H, W]` f32 (1.0: `inference(..., return_latents=True)`'s
  second value, which `inference.py` asks for; 2.0: the `output` buffer
  `_inference_inner` fills).

The release writes its own mp4 into `<out>/video/` (its `output_folder`).
Needs the release's requirements (torch, diffusers 0.31, peft, omegaconf,
einops, ...) and its `wan_models/` and checkpoint layout under the release
directory. One sample, one prompt; `--frames` is in latent frames.
"""
import argparse
import json
import os
import runpy
import struct
import sys

import numpy as np


def write_safetensors(path, tensors, metadata=None):
    """`{name: float32 ndarray}` -> safetensors, no torch needed."""
    header, off, blobs = {}, 0, []
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    for name, a in tensors.items():
        a = np.ascontiguousarray(a, dtype=np.float32)
        b = a.tobytes()
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)


def record_embeds(wrapper, embeds):
    """Patch `WanTextEncoder.forward` to keep each prompt's embedding."""
    real_fwd = wrapper.WanTextEncoder.forward

    def text_forward(self, text_prompts):
        r = real_fwd(self, text_prompts)
        for p, e in zip(text_prompts, r["prompt_embeds"]):
            embeds.append((p, e.detach().float().cpu()))
        return r

    wrapper.WanTextEncoder.forward = text_forward


def save_embeds(out, embeds):
    seen = []
    for p, e in embeds:
        if p in seen:
            continue
        write_safetensors(os.path.join(out, "embeds", f"{len(seen)}.safetensors"), {"prompt_embeds": e.numpy()})
        seen.append(p)
    with open(os.path.join(out, "embeds", "prompts.json"), "w") as f:
        json.dump(seen, f, indent=1)
    return seen


def sdpa_for_flash_attention(package):
    """Without flash-attn the releases' `flash_attention` asserts (2.0's
    cross-attention and Plug call it directly; only `attention()` falls back
    to SDPA). Put an SDPA twin in its place before the model modules import
    it: same casts (bf16 unless already half), `q_scale`, `softmax_scale`,
    causal, and the varlen semantics of `q_lens` / `k_lens` (keys past a
    sample's length masked, query rows past its length zero). Exact up to
    the attention kernel's rounding. A no-op when flash-attn is installed."""
    import importlib
    import torch
    try:
        import flash_attn  # noqa: F401
        return False
    except ImportError:
        pass
    mod = importlib.import_module(f"{package}.modules.attention")

    def flash_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None,
                        q_scale=None, causal=False, window_size=(-1, -1), deterministic=False,
                        dtype=torch.bfloat16, version=None):
        assert tuple(window_size) == (-1, -1), "sliding windows are not emulated"
        half = (torch.float16, torch.bfloat16)
        out_dtype = q.dtype
        cast = lambda x: x if x.dtype in half else x.to(dtype)
        q, k, v = cast(q), cast(k), cast(v)
        if q_scale is not None:
            q = q * q_scale
        b, lq, lk = q.shape[0], q.shape[1], k.shape[1]
        mask = None
        if k_lens is not None:
            keep = torch.arange(lk, device=q.device)[None, :] < k_lens.to(q.device)[:, None]
            mask = keep[:, None, None, :]
            if causal:
                mask = mask & torch.ones(lq, lk, dtype=torch.bool, device=q.device).tril(lk - lq)
        o = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
            dropout_p=dropout_p, is_causal=causal and mask is None, scale=softmax_scale,
            enable_gqa=q.shape[2] != k.shape[2]).transpose(1, 2)
        if q_lens is not None:
            rows = torch.arange(lq, device=q.device)[None, :] < q_lens.to(q.device)[:, None]
            o = o * rows[:, :, None, None]
        return o.type(out_dtype)

    # The package's `__init__` may already have imported modules that bound
    # the original by name: rebind it there too.
    original = mod.flash_attention
    rebound = []
    for name, m in list(sys.modules.items()):
        if (name == package or name.startswith(package + ".")) and getattr(m, "flash_attention", None) is original:
            m.flash_attention = flash_attention
            rebound.append(name)
    print(f"flash-attn missing: flash_attention -> SDPA in {', '.join(sorted(rebound))}")
    return True


def plug(a, out, release):
    """LongLive-Plug's `inference.py` (dense UniPC on a downstream DiT): its
    noise is `torch.randn(shape, generator=manual_seed(seed))` on the CPU in
    f32, regenerated here as it does; `--save-latents` gives the latent."""
    os.chdir(release)
    sys.path.insert(0, release)
    sdpa_for_flash_attention("wan_5b")
    import torch
    from omegaconf import OmegaConf
    from utils.config import normalize_config, wan_default_config

    cfg = normalize_config(OmegaConf.load(a.config))
    d = wan_default_config[cfg.model_kwargs.model_name]
    width, height = d["resolution"]
    stride = d["spatial_compression_ratio"]
    shape = [1, a.frames, d["latent_channels"], height // stride, width // stride]
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(a.seed), dtype=torch.float32)
    write_safetensors(os.path.join(out, "noise.safetensors"),
                      {"noise.00000": noise[0].permute(1, 0, 2, 3).numpy()}, {"seed": a.seed})
    embeds = []
    import utils.wan_5b_wrapper as wrapper
    record_embeds(wrapper, embeds)
    video = os.path.join(out, "video")
    sys.argv = ["inference.py", "--config", a.config, "--prompt", a.prompt, "--output", video,
                "--seed", str(a.seed), "--frames", str(4 * (a.frames - 1) + 1), "--save-latents"]
    if a.checkpoint:
        sys.argv += ["--checkpoint", a.checkpoint]
    if a.model_dir:
        sys.argv += ["--model-dir", a.model_dir]
    if a.steps:
        sys.argv += ["--steps", str(a.steps)]
    runpy.run_path("inference.py", run_name="__main__")
    meta = json.load(open(os.path.join(video, "case_00.json")))
    import hashlib
    assert meta["noise_sha256"] == hashlib.sha256(noise.numpy().tobytes()).hexdigest(), "noise differs"
    lat = torch.load(os.path.join(video, "case_00.pt"), map_location="cpu")[0].float()
    write_safetensors(os.path.join(out, "latents.safetensors"), {"latents": lat.permute(1, 0, 2, 3).numpy()})
    seen = save_embeds(out, embeds)
    print(f"Plug: noise {shape} (sha matches the release's), {len(seen)} prompts, latents -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="LongLive1.0 or LongLive2.0 directory")
    ap.add_argument("--config", required=True, help="config path inside the release directory")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--frames", type=int, required=True, help="latent frames to generate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], help="extra config key=value (YAML value)")
    ap.add_argument("--image", help="2.0 I2V (with configs/inference_i2v.yaml): the conditioning image")
    ap.add_argument("--checkpoint", help="Plug: the generator LoRA (`inference.py --checkpoint`)")
    ap.add_argument("--model-dir", help="Plug: the original-format base model (`--model-dir`)")
    ap.add_argument("--steps", type=int, help="Plug: sampling steps (`inference.py --steps`; 1 compares one forward)")
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, "embeds"), exist_ok=True)
    os.makedirs(os.path.join(out, "video"), exist_ok=True)
    release = os.path.abspath(a.release)
    if os.path.exists(os.path.join(release, "scripts", "merge_lora.py")):
        return plug(a, out, release)
    v2 = os.path.exists(os.path.join(release, "wan_5b"))
    os.chdir(release)
    sys.path.insert(0, release)
    sdpa_for_flash_attention("wan_5b" if v2 else "wan")

    import torch
    from omegaconf import OmegaConf

    # The config the release will read: its own, with the run's settings.
    cfg = OmegaConf.load(a.config)
    prompts_txt = os.path.join(out, "prompts.txt")
    with open(prompts_txt, "w") as f:
        f.write(a.prompt.replace("\n", " ") + "\n")
    # 2.0's configs group keys in sections that `normalize_config` copies
    # over the flat ones: set a key where the config has it.
    sections = [k for k in cfg.keys() if isinstance(cfg.get(k), type(cfg)) and k != "model_kwargs"]

    def put(key, value):
        for sec in sections:
            if key in cfg[sec]:
                cfg[sec][key] = value
                return
        cfg[key] = value

    if a.image:
        # ImagePromptDataset's split layout: images/<stem>.<ext> + prompts/<stem>.txt.
        import shutil
        root = os.path.join(out, "i2v")
        os.makedirs(os.path.join(root, "images"), exist_ok=True)
        os.makedirs(os.path.join(root, "prompts"), exist_ok=True)
        shutil.copy(a.image, os.path.join(root, "images", "image" + os.path.splitext(a.image)[1].lower()))
        shutil.copy(prompts_txt, os.path.join(root, "prompts", "image.txt"))
        put("data_path", root)
    else:
        put("data_path", prompts_txt)
    put("output_folder", os.path.join(out, "video"))
    put("num_samples", 1)
    put("inference_iter", -1)
    put("save_with_index", True)
    put("seed", a.seed)
    put("num_output_frames", a.frames)
    if v2:
        shape = list(cfg.data.image_or_video_shape)
        shape[1] = a.frames
        put("image_or_video_shape", shape)
        put("save_latents_only", False)
        put("streaming_vae", False)
        put("async_vae", False)
    for kv in a.set:
        k, v = kv.split("=", 1)
        OmegaConf.update(cfg, k, OmegaConf.create({"v": __import__("yaml").safe_load(v)}).v, merge=True)
    run_cfg = os.path.join(out, "release_config.yaml")
    OmegaConf.save(cfg, run_cfg)

    # Observers.
    draws, likes, embeds, latents, images = [], [], [], [], []
    real_randn, real_randn_like = torch.randn, torch.randn_like

    def randn(*args, **kw):
        t = real_randn(*args, **kw)
        if t.dim() == 5:
            draws.append(t.detach().float().cpu())
        return t

    def randn_like(x, *args, **kw):
        t = real_randn_like(x, *args, **kw)
        likes.append(t.detach().float().cpu())
        return t

    torch.randn, torch.randn_like = randn, randn_like

    wrapper = __import__("utils.wan_5b_wrapper" if v2 else "utils.wan_wrapper", fromlist=["WanTextEncoder"])
    record_embeds(wrapper, embeds)

    pipe_mod = __import__("pipeline", fromlist=["x"])
    if v2:
        cls = pipe_mod.CausalDiffusionInferencePipeline
        real_inner = cls._inference_inner

        def inner(self, *args, **kw):
            r = real_inner(self, *args, **kw)
            latents.append(kw["output"].detach().float().cpu())
            if kw.get("initial_latent") is not None:
                images.append(kw["initial_latent"].detach().float().cpu())
            return r

        cls._inference_inner = inner
    else:
        cls = pipe_mod.CausalInferencePipeline
        real_inf = cls.inference

        def inference(self, *args, **kw):
            r = real_inf(self, *args, **kw)
            latents.append(r[1].detach().float().cpu())
            return r

        cls.inference = inference

    sys.argv = ["inference.py", "--config_path", run_cfg]
    runpy.run_path("inference.py", run_name="__main__")

    # Noise in `longlive long`'s order.
    assert len(draws) == 1, f"expected one start-noise draw, got {len(draws)}"
    noise = draws[0][0]  # [F, C, H, W]
    f_total = noise.shape[0]
    block = int(cfg.get("num_frame_per_block", 0) or cfg.model_kwargs.get("num_frame_per_block", 0))
    assert block and f_total % block == 0, (f_total, block)
    blocks = f_total // block
    assert len(likes) % blocks == 0, f"{len(likes)} re-noise draws over {blocks} blocks"
    per = len(likes) // blocks
    seq = []
    for b in range(blocks):
        seq.append(noise[b * block:(b + 1) * block].permute(1, 0, 2, 3).numpy())
        for d in likes[b * per:(b + 1) * per]:
            # randn_like of the flattened [B*F, C, H, W] prediction.
            seq.append(d.reshape(block, *d.shape[1:]).permute(1, 0, 2, 3).numpy())
    write_safetensors(os.path.join(out, "noise.safetensors"),
                      {f"noise.{i:05}": x for i, x in enumerate(seq)},
                      {"blocks": blocks, "renoise_per_block": per, "seed": a.seed})
    seen = save_embeds(out, embeds)
    if images:
        # [B, 1, C, H, W] -> `latent` [C, 1, H, W] for `--image-latent`.
        write_safetensors(os.path.join(out, "image_latent.safetensors"),
                          {"latent": images[-1][0].permute(1, 0, 2, 3).numpy()})
    lat = latents[-1][0].permute(1, 0, 2, 3).numpy()  # [C, F, H, W]
    write_safetensors(os.path.join(out, "latents.safetensors"), {"latents": lat})
    print(f"recorded {len(seq)} noise draws ({blocks} blocks, {per} re-noise each), "
          f"{len(seen)} prompts, latents {list(lat.shape)} -> {out}")


if __name__ == "__main__":
    main()
