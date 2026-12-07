"""Encode an image as LongLive 2.0's I2V conditioning latent.

Superseded by `longlive encode-image IMAGE --vae VAE_DIR --out OUT.safetensors`
(the same latent, computed on the device without Python); kept as the
reference the Rust encoder was written against.

    pip install torch diffusers safetensors pillow
    python3 -I scripts/encode_image_wan22.py IMAGE VAE_DIR OUT.safetensors [--width 1280 --height 704]

VAE_DIR is the Wan 2.2 VAE in Diffusers layout (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`
`vae/`). The preprocessing is LongLive 2.0's `ImagePromptDataset`: RGB / 255, a
bilinear antialiased resize to the canvas (torchvision's `Resize((h, w),
antialias=True)` on a tensor), normalise to [-1, 1]; then the VAE's mean
(`WanVAE.encode(u, [mean, 1 / std])`: `(mu - mean) / std`, which diffusers
writes as `latents_mean` / `latents_std` in its config). Writes `latent`
`[48, 1, h / 16, w / 16]` (f32) for `longlive long --variant longlive2
--image-latent`.
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from PIL import Image
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("vae_dir")
ap.add_argument("out")
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=704)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
if a.width % 32 or a.height % 32:
    raise SystemExit("width and height must be multiples of 32 (16x VAE, patch 2)")

img = np.asarray(Image.open(a.image).convert("RGB"))
x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
x = F.interpolate(x[None], size=(a.height, a.width), mode="bilinear", antialias=True, align_corners=False)
x = (x - 0.5) / 0.5  # transforms.Normalize([0.5] * 3, [0.5] * 3)
x = x[:, :, None].to(a.device)  # [1, 3, 1, h, w]

vae = AutoencoderKLWan.from_pretrained(a.vae_dir, torch_dtype=torch.float32).to(a.device).eval()
if vae.config.z_dim != 48:
    raise SystemExit(f"{a.vae_dir} is not the Wan 2.2 VAE (z_dim {vae.config.z_dim}, expected 48)")
with torch.no_grad():
    mu = vae.encode(x).latent_dist.mode()
mean = torch.tensor(vae.config.latents_mean, device=mu.device).view(1, -1, 1, 1, 1)
std = torch.tensor(vae.config.latents_std, device=mu.device).view(1, -1, 1, 1, 1)
z = ((mu - mean) / std)[0].float().cpu().contiguous()
save_file({"latent": z}, a.out)
print("wrote", a.out, tuple(z.shape))
