"""Reference fixtures for the Wan VAE **decoder** (`longlive-model` `wan_vae_decoder`).

    pip install torch diffusers safetensors numpy
    python3 -I scripts/reference/make_wan_vae_decoder_fixture.py
    (made with torch 2.15.0+cpu, diffusers 0.43.0, on the CPU)

Two tiny random-weight `AutoencoderKLWan`s, one per diffusers layout:

* `wan22`: the Wan2.2-TI2V-5B structure (`is_residual=True`: residual up
  blocks with `DupUp3D` shortcuts, `patch_size=2`, `out_channels=12`,
  temporal upsampling `[True, True, False]`, ×4 / ×16), `base_dim` 4,
  `decoder_base_dim` 6 (≠ `base_dim`, as the real 160 / 256), `z_dim` 8;
* `wan21`: the Wan2.1 structure (no residual blocks, the up blocks' resample
  convs halve the width, no patchify, ×4 / ×8), `base_dim` 6, `z_dim` 6. Its
  config carries only the keys the real Wan2.1 `vae/config.json` has, so the
  loader's diffusers defaults (`is_residual`, `in_channels`, `out_channels`,
  `patch_size`, `decoder_base_dim`) are exercised.

Norm gammas and every bias are randomised so none of them is the identity.

Cases, per layout (`{layout}.` prefix): `zn{k}` `[Z, F, h, w]` are latents in
the DiT's (normalised) space, as the rollout makes them; the decoder input is
the release's / `WanPipeline`'s de-normalisation `z = zn / (1 / std) + mean`,
and `px{k}` is `vae.decode(z).sample[0]` `[3, 1 + 4 (F − 1), H, W]` (diffusers'
own `_decode`: one latent frame at a time through `feat_cache`, the first with
`first_chunk=True`; unpatchify; `clamp(-1, 1)`). F is 1 (a picture), 4 and 6.

Manifests: each layout's tiny config (`{layout}.config`) and every decoder /
`post_quant_conv` tensor with its shape (`{layout}.manifest`, JSON), and the
same for the real configs (`real_wan22`, `real_wan21`) instantiated on the
meta device: the Rust loader's key list is checked against diffusers' module
tree at full size without downloading weights. Writes
crates/longlive-model/tests/fixtures/wan_vae_decoder_tiny.safetensors.
"""
import json
import pathlib

import torch
from diffusers import AutoencoderKLWan
from safetensors.torch import save_file

root = pathlib.Path(__file__).resolve().parents[2]
out = root / "crates/longlive-model/tests/fixtures/wan_vae_decoder_tiny.safetensors"


def stats(z, seed):
    gen = torch.Generator().manual_seed(seed)
    mean = (torch.randn(z, generator=gen) * 0.5).tolist()
    std = (torch.rand(z, generator=gen) * 1.5 + 0.5).tolist()
    return mean, std


Z22, Z21 = 8, 6
m22, s22 = stats(Z22, 5)
m21, s21 = stats(Z21, 6)
configs = {
    "wan22": dict(
        base_dim=4,
        decoder_base_dim=6,
        z_dim=Z22,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0,
        latents_mean=m22,
        latents_std=s22,
        is_residual=True,
        in_channels=12,
        out_channels=12,
        patch_size=2,
        scale_factor_temporal=4,
        scale_factor_spatial=16,
    ),
    # Only the keys of the real Wan2.1 `vae/config.json`.
    "wan21": dict(
        base_dim=6,
        z_dim=Z21,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0,
        latents_mean=m21,
        latents_std=s21,
    ),
}
# The released structures (statistics are placeholders: only shapes matter).
real = {
    "real_wan22": dict(
        base_dim=160,
        decoder_base_dim=256,
        z_dim=48,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0,
        latents_mean=[0.0] * 48,
        latents_std=[1.0] * 48,
        is_residual=True,
        in_channels=12,
        out_channels=12,
        patch_size=2,
        scale_factor_temporal=4,
        scale_factor_spatial=16,
    ),
    "real_wan21": dict(
        base_dim=96,
        z_dim=16,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0,
        latents_mean=[0.0] * 16,
        latents_std=[1.0] * 16,
    ),
}


def decoder_keys(vae):
    return {
        k: list(v.shape)
        for k, v in vae.state_dict().items()
        if k.startswith("decoder.") or k.startswith("post_quant_conv.")
    }


tensors = {}
meta = {}
for layout, (seed, lat_hw) in {"wan22": (11, (2, 3)), "wan21": (12, (3, 4))}.items():
    cfg = configs[layout]
    torch.manual_seed(seed)
    vae = AutoencoderKLWan(**cfg).eval()
    with torch.no_grad():
        for name, p in vae.named_parameters():
            if name.endswith("gamma"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
    for name, p in vae.state_dict().items():
        if name.startswith("decoder.") or name.startswith("post_quant_conv."):
            tensors[f"{layout}.{name}"] = p.detach().float().contiguous()
    meta[f"{layout}.config"] = json.dumps(cfg)
    meta[f"{layout}.manifest"] = json.dumps(decoder_keys(vae))
    z = cfg["z_dim"]
    mean = torch.tensor(cfg["latents_mean"]).view(z, 1, 1, 1)
    inv_std = 1.0 / torch.tensor(cfg["latents_std"]).view(z, 1, 1, 1)
    h, w = lat_hw
    for k, frames in enumerate([1, 4, 6]):
        zn = torch.randn(z, frames, h, w)
        with torch.no_grad():
            px = vae.decode((zn / inv_std + mean)[None]).sample[0]
        assert px.shape[1] == 1 + 4 * (frames - 1), px.shape
        tensors[f"{layout}.zn{k}"] = zn.contiguous()
        tensors[f"{layout}.px{k}"] = px.contiguous()

for name, cfg in real.items():
    with torch.device("meta"):
        vae = AutoencoderKLWan(**cfg)
    meta[f"{name}.config"] = json.dumps(cfg)
    meta[f"{name}.manifest"] = json.dumps(decoder_keys(vae))

save_file({k: t.contiguous() for k, t in tensors.items()}, str(out), metadata=meta)
print("wrote", out, sum(t.numel() for t in tensors.values()) * 4 // 1024, "KiB")
