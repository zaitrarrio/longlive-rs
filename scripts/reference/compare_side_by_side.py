"""Compare `longlive long --latents-out` with the release's latents
(`release_side_by_side.py`), frame by frame. numpy only.

    python3 -I compare_side_by_side.py RELEASE/latents.safetensors OURS.safetensors [OURS2 ...] [--block N]

Per latent frame: relative L2 error ‖ours − release‖ / ‖release‖, cosine,
and the PSNR of the latent over the release's peak-to-peak range; then the
same per block (`--block`, latent frames per block) and overall. Both files
hold `latents` `[C, F, H, W]`.
"""
import json
import struct
import sys

import numpy as np


def load(path, name="latents"):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        meta = h[name]
        a, b = meta["data_offsets"]
        f.seek(8 + n + a)
        assert meta["dtype"] == "F32", meta["dtype"]
        return np.frombuffer(f.read(b - a), dtype=np.float32).reshape(meta["shape"])


def stats(r, o):
    r, o = r.astype(np.float64).ravel(), o.astype(np.float64).ravel()
    rel = np.linalg.norm(o - r) / max(np.linalg.norm(r), 1e-12)
    cos = float(r @ o / max(np.linalg.norm(r) * np.linalg.norm(o), 1e-12))
    rng = r.max() - r.min()
    mse = np.mean((o - r) ** 2)
    psnr = 10 * np.log10(rng * rng / mse) if mse > 0 else float("inf")
    return rel, cos, psnr


def main():
    args = sys.argv[1:]
    block = 0
    if "--block" in args:
        i = args.index("--block")
        block = int(args[i + 1])
        del args[i:i + 2]
    ref = load(args[0])
    print(f"release {args[0]}: {list(ref.shape)}")
    for path in args[1:]:
        o = load(path)
        print(f"\n{path}: {list(o.shape)}")
        if o.shape != ref.shape:
            f = min(o.shape[1], ref.shape[1])
            print(f"  shapes differ; comparing the first {f} frames")
            o, r = o[:, :f], ref[:, :f]
        else:
            r = ref
        print("  frame   rel_err   cosine   psnr_dB")
        for t in range(r.shape[1]):
            rel, cos, psnr = stats(r[:, t], o[:, t])
            print(f"  {t:5d}  {rel:8.4f}  {cos:7.5f}  {psnr:7.2f}")
        if block:
            print("  block   rel_err   cosine   psnr_dB")
            for b in range(r.shape[1] // block):
                rel, cos, psnr = stats(r[:, b * block:(b + 1) * block], o[:, b * block:(b + 1) * block])
                print(f"  {b:5d}  {rel:8.4f}  {cos:7.5f}  {psnr:7.2f}")
        rel, cos, psnr = stats(r, o)
        print(f"  all    {rel:8.4f}  {cos:7.5f}  {psnr:7.2f}")


if __name__ == "__main__":
    main()
