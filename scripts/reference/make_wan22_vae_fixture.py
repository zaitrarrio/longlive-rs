"""Reference fixture for the Wan 2.2 VAE encoder (`longlive-model` `wan_vae`).

    pip install torch diffusers pillow safetensors numpy
    python3 -I scripts/reference/make_wan22_vae_fixture.py
    (made with torch 2.15.0+cpu, diffusers 0.43.0, Pillow 13.0.0, numpy, on the CPU)

A tiny random-weight `AutoencoderKLWan` with the Wan2.2-TI2V-5B structure
(`is_residual=True`: residual down blocks with `AvgDown3D` shortcuts,
`patch_size=2`, `in_channels=12`, temporal downsampling `[False, True, True]`,
scale factors 4 / 16, one mid-block attention), `base_dim` 8 and `z_dim` 8
instead of 160 / 48. Norm gammas and every bias are randomised so none of
them is the identity.

Cases (diffusers' own chunked `encode`: the first frame, then 4 frames at a
time through `feat_cache`; `.latent_dist.mode()` is the posterior mean):

* `video9.x` `[3, 9, 32, 48]` in [-1, 1] → `video9.mu` `[8, 3, 2, 3]`;
* `image1.x` `[3, 1, 32, 48]` → `image1.mu` `[8, 1, 2, 3]`;
* `i2v.*`: `scripts/encode_image_wan22.py`'s path for an 8-bit image
  `i2v.rgb` (`[h, w, 3]`, stored as f32 levels): torch's bilinear antialiased
  resize to 48 × 32, `(x - 0.5) / 0.5` → `i2v.pixels` `[3, 1, 32, 48]`, then
  `(mu - latents_mean) / latents_std` → `i2v.latent` `[8, 1, 2, 3]`;
* `mem.*`: Agentic LongLive's `encode_image` (`backends/longlive.py`): PIL
  `ImageOps.fit(image, (48, 32), LANCZOS)` → `mem.fit` (8-bit, `[32, 48, 3]`),
  `/ 127.5 - 1` held for 29 pixel frames, `encode_to_latent`'s
  `(mu - mean) * (1 / std)` → `mem.latent` `[8, 8, 2, 3]` (one 8-latent
  block, channel-major);
* `resize.*`: the two resamplers alone on other sizes (`pil{k}` PIL fit with
  LANCZOS, `torch{k}` torch bilinear antialias), up- and downscaling.

The tiny config is the safetensors metadata `config` (JSON, diffusers'
`config.json` keys). Writes
crates/longlive-model/tests/fixtures/wan22_vae_tiny.safetensors.
"""
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from PIL import Image, ImageOps
from safetensors.torch import save_file

root = pathlib.Path(__file__).resolve().parents[2]
out = root / "crates/longlive-model/tests/fixtures/wan22_vae_tiny.safetensors"

torch.manual_seed(11)
Z = 8
gen = torch.Generator().manual_seed(5)
latents_mean = (torch.randn(Z, generator=gen) * 0.5).tolist()
latents_std = (torch.rand(Z, generator=gen) * 1.5 + 0.5).tolist()
config = dict(
    base_dim=8,
    decoder_base_dim=8,
    z_dim=Z,
    dim_mult=[1, 2, 4, 4],
    num_res_blocks=2,
    attn_scales=[],
    temperal_downsample=[False, True, True],
    dropout=0.0,
    latents_mean=latents_mean,
    latents_std=latents_std,
    is_residual=True,
    in_channels=12,
    out_channels=12,
    patch_size=2,
    scale_factor_temporal=4,
    scale_factor_spatial=16,
)
vae = AutoencoderKLWan(**config).eval()
with torch.no_grad():
    for name, p in vae.named_parameters():
        if name.endswith("gamma"):
            p.copy_(1.0 + 0.2 * torch.randn_like(p))
        elif name.endswith("bias"):
            p.copy_(0.1 * torch.randn_like(p))

tensors = {}
for name, p in vae.state_dict().items():
    if name.startswith("encoder.") or name.startswith("quant_conv."):
        tensors[name] = p.detach().float().contiguous()


def encode_mu(x):
    """x: [3, T, H, W] → posterior mean [Z, T', h, w]."""
    with torch.no_grad():
        return vae.encode(x[None]).latent_dist.mode()[0].contiguous()


mean = torch.tensor(latents_mean).view(-1, 1, 1, 1)
std = torch.tensor(latents_std).view(-1, 1, 1, 1)

# Plain videos in [-1, 1] (smooth-ish so the convs see structure).
H, W = 32, 48
v = torch.tanh(torch.randn(3, 9, H, W) * 0.8)
tensors["video9.x"] = v
tensors["video9.mu"] = encode_mu(v)
im = torch.tanh(torch.randn(3, 1, H, W))
tensors["image1.x"] = im
tensors["image1.mu"] = encode_mu(im)


def picture(h, w, seed):
    """An 8-bit RGB picture with edges and gradients."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    base = np.stack([
        127 + 100 * np.sin(xx / 5.0 + yy / 11.0),
        127 + 100 * np.cos(yy / 4.0),
        (xx * 7 + yy * 3) % 256,
    ], axis=-1)
    base += rng.normal(0, 25, size=base.shape)
    return np.clip(np.rint(base), 0, 255).astype(np.uint8)


def torch_resize(rgb, w, h):
    """encode_image_wan22.py's preprocessing, before the [-1, 1] mapping."""
    x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return F.interpolate(x[None], size=(h, w), mode="bilinear", antialias=True, align_corners=False)[0]


def pil_fit(rgb, w, h):
    return np.asarray(ImageOps.fit(Image.fromarray(rgb), (w, h), Image.LANCZOS))


# I2V: encode_image_wan22.py with --width 48 --height 32.
rgb = picture(45, 70, 1)
x = torch_resize(rgb, W, H)
x = (x - 0.5) / 0.5
tensors["i2v.rgb"] = torch.from_numpy(rgb.astype(np.float32))
tensors["i2v.pixels"] = x[:, None].contiguous()
tensors["i2v.latent"] = ((encode_mu(x[:, None]) - mean) / std).contiguous()

# Agentic LongLive memory picture: fit, hold for 29 frames, one 8-latent block.
rgb = picture(61, 40, 2)
fit = pil_fit(rgb, W, H)
arr = np.asarray(fit, dtype=np.float32) / 127.5 - 1.0
frame = torch.from_numpy(arr).permute(2, 0, 1)
video = frame[:, None].repeat(1, 29, 1, 1)
mu = encode_mu(video)
assert mu.shape[1] == 8, mu.shape
tensors["mem.rgb"] = torch.from_numpy(rgb.astype(np.float32))
tensors["mem.fit"] = torch.from_numpy(fit.astype(np.float32))
tensors["mem.latent"] = ((mu - mean) * (1.0 / std)).contiguous()

# The resamplers alone: (source h, w) → (target w, h).
cases = [((120, 180), (48, 32)), ((53, 37), (80, 112)), ((90, 160), (64, 64)), ((33, 33), (33, 32))]
for k, ((sh, sw), (tw, th)) in enumerate(cases):
    src = picture(sh, sw, 10 + k)
    tensors[f"resize.src{k}"] = torch.from_numpy(src.astype(np.float32))
    tensors[f"resize.pil{k}"] = torch.from_numpy(pil_fit(src, tw, th).astype(np.float32))
    tensors[f"resize.torch{k}"] = torch_resize(src, tw, th).contiguous()

meta = {"config": json.dumps(config), "cases": json.dumps({str(k): [list(a), list(b)] for k, (a, b) in enumerate(cases)})}
save_file({k: t.contiguous() for k, t in tensors.items()}, str(out), metadata=meta)
print("wrote", out, sum(t.numel() for t in tensors.values()) * 4 // 1024, "KiB")
