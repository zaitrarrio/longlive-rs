"""NVFP4 fixture: a transcription of the LongLive 2.0 NVFP4 release's two
quantizers, for `longlive_core::quant`'s `Fp4Recipe::{Te, FourOverSix}` and
the 4-bit K/V cache to match bit for bit.

    python3 -I scripts/reference/make_nvfp4_release_fixture.py

Writes crates/longlive-core/tests/fixtures/nvfp4_release/fixture.safetensors.
Nothing from the release is imported or run: each step below is written out
from the source it names (NVlabs/LongLive 9fc80b2 `LongLive2.0/fouroversix`
and `utils/kernel/kv_dequant_cuda.cu`; TransformerEngine 61ba2b3
`common/cast/nvfp4/core_nvfp4.cuh`, `quantize_transpose_nvfp4.cuh`), on
random bf16 tensors, with every f32 operation done once and correctly
rounded (numpy float32 scalars; the CUDA kernel's `err += d * d`, which nvcc
contracts to an FMA, through exact rationals). Made with torch 2.15.0+cpu /
numpy 2.5.3 on 2026-12-08.

Tensors (values are f32 holding bf16 numbers; codes one per value, row-major):
  te_w            [48, 64]  a weight; te_w.codes / .scales / .dec (TE)
  te_x            [6, 64]   an activation; te_x.round (decoded values)
  fos_w           [40, 64]  a weight; fos_w.codes / .scales / .dec (4o6 MSE)
  fos_w.values    [128, 32] U8 the saved `quantized_weight_values` (padded)
  fos_w.blocked   [512]     U8 the saved `quantized_weight_scale_factors`
  fos_w.amax      [1]
  fos_x           [6, 64]   an activation; fos_x.round
  kv              [12, 64]  one cache block (tokens · heads rows); kv.codes /
                            .scales / .amax / .deq (the bf16 dequant)

and release_4o6.pt, a checkpoint shaped like the release's model_4o6.pt
(`save_merged_nvfp4_generator.py`: metadata beside `generator`, a
WanDiffusionWrapper `model.` prefix, FourOverSix buffers with no `weight`, a
bf16 bias, a plain bf16 head), holding fos_w as `blocks.0.self_attn.q`, and
release_4o6.safetensors, that file through scripts/convert_longlive.py.
"""
import pathlib
from fractions import Fraction

import numpy as np
import torch
from safetensors.torch import save_file

F32 = np.float32
FLT_MAX = F32(np.finfo(np.float32).max)
root = pathlib.Path(__file__).resolve().parents[2]


def round_f32(fr: Fraction) -> F32:
    """The f32 nearest to an exact rational, ties to even."""
    f = F32(float(fr))
    best = None
    for c in (np.nextafter(f, F32(-np.inf)), f, np.nextafter(f, F32(np.inf))):
        if not np.isfinite(c):
            continue
        d = abs(Fraction(float(c)) - fr)
        even = (int(np.array(c).view(np.uint32)) & 1) == 0
        if best is None or d < best[0] or (d == best[0] and even):
            best = (d, c)
    return best[1]


def fma32(a, b, c) -> F32:
    """f32 fma: a·b + c rounded once."""
    return round_f32(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))


def e4m3(x) -> int:
    """cvt.rn.satfinite.e4m3 of a finite non-negative f32 (torch's RN, saturated at 448)."""
    x = min(float(x), 448.0)
    return int(torch.tensor([x], dtype=torch.float32).to(torch.float8_e4m3fn).view(torch.uint8)[0])


def e4m3_val(b: int) -> F32:
    return F32(torch.tensor([b], dtype=torch.uint8).view(torch.float8_e4m3fn).float()[0].item())


GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def e2m1(v) -> int:
    """cvt.rn.satfinite.e2m1 (sign in bit 3; a zero code carries no sign)."""
    v = float(v)
    if v != v:
        return 0
    a = min(abs(v), 6.0)
    m = min(range(8), key=lambda i: (abs(GRID[i] - a), i & 1))
    return m | 8 if (m and v < 0) else m


def bf16(x: torch.Tensor) -> np.ndarray:
    return x.to(torch.bfloat16).float().numpy()


# ---------------------------------------------------------------- TransformerEngine (static 6)
RCP6 = F32(1.0) / F32(6.0)  # constexpr fp4_max_inv = 1.0f / fp4_max


def te_global(amax: F32):
    # compute_global_encode_scaling_factor_FP4: fp8_max * fp4_max / amax, fminf FLT_MAX, 0 → 1.
    enc = min(F32(2688.0) / amax, FLT_MAX) if amax != 0 else F32(np.inf)
    if amax == 0 or enc == 0:
        return F32(1.0), F32(1.0)
    return enc, F32(1.0 / float(enc))  # S_dec = 1.0 / S_enc (double), stored as float


def te_block(b, enc, dec):
    bmax = F32(max(abs(float(v)) for v in b))
    s = e4m3(bmax * (enc * RCP6))  # compute_decoding_scaling_factor
    sf = e4m3_val(s)
    with np.errstate(divide="ignore", over="ignore"):
        inv = min(F32(1.0) / (sf * dec), FLT_MAX)
        return s, [e2m1(F32(v) * inv) for v in b]


# ---------------------------------------------------------------- FourOverSix (MSE, CUDA kernel)
def fos_global(amax: F32):
    enc = F32(1536.0) / amax  # E2M1_SCALE_6 * E4M3_SCALE_6 / amax, E4M3 limit 256
    return enc, F32(1.0 / float(enc))  # decode_scale = 1.0 / encode_scale


def fos_block(b, amax, enc, dec):
    if amax == 0:
        return 0, [0] * 16  # the kernel returns before writing
    bmax = F32(max(abs(float(v)) for v in b))
    high = bmax / F32(6.0) * enc
    cands = []
    for s in (e4m3(F32(float(high) * 1.5)), e4m3(high)):  # sf_[0] = ×1.5 (4), sf_[1] (6)
        sf = e4m3_val(s)
        with np.errstate(divide="ignore", over="ignore"):
            inv = min(F32(1.0) / (dec * sf), FLT_MAX)
            codes = [e2m1(F32(v) * inv) for v in b]
        err = F32(0.0)
        for c, x in zip(codes, b):
            val = F32(GRID[c & 7] * (-1 if c & 8 else 1)) * sf * amax / F32(1536.0)
            d = val - F32(x)
            err = fma32(d, d, err)
        cands.append((err, s, codes))
    (e4, s4, c4), (e6, s6, c6) = cands
    return (s4, c4) if e4 < e6 else (s6, c6)


def quant(x: np.ndarray, block, glob):
    amax = F32(np.abs(x).max())
    enc, dec = glob(amax)
    codes, scales = [], []
    for blk in x.reshape(-1, 16):
        s, c = block(blk, amax, enc, dec) if block is fos_block else block(blk, enc, dec)
        scales.append(s)
        codes.extend(c)
    return np.array(codes, np.uint8), np.array(scales, np.uint8), amax, dec


def decoded(codes, scales, dec):
    out = []
    for i, c in enumerate(codes):
        q = F32(GRID[c & 7] * (-1 if c & 8 else 1))
        out.append(q * e4m3_val(int(scales[i // 16])) * dec)
    return np.array(out, np.float32)


def to_blocked(a: torch.Tensor) -> torch.Tensor:
    """fouroversix.quantize.utils.to_blocked (torchao's) over a padded [rows, cols] tensor."""
    rows, cols = a.shape
    blocks = a.view(rows // 128, 128, cols // 4, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def tensor(shape, seed, outliers=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g) * 0.05
    if outliers:
        x.view(-1)[torch.randint(0, x.numel(), (5,), generator=g)] *= 40.0
    return x


def main():
    out = {}
    # TE: a weight with outliers, a zero block and a block far below the tensor maximum.
    w = tensor((48, 64), 1)
    w[3, 16:32] = 0.0
    w[5, 0:16] *= 1e-4
    w = bf16(w)
    c, s, amax, dec = quant(w, te_block, te_global)
    out |= {"te_w": w, "te_w.codes": c, "te_w.scales": s, "te_w.dec": np.array([dec], np.float32)}
    x = bf16(tensor((6, 64), 2) * 3.0)
    c, s, amax, dec = quant(x, te_block, te_global)
    out |= {"te_x": x, "te_x.round": decoded(c, s, dec)}

    # FourOverSix: a weight (saved as the release saves it), an activation.
    w = tensor((40, 64), 3)
    w[7, 32:48] = 0.0
    w[9, 16:32] *= 3e-5  # scales that round to zero
    w = bf16(w)
    c, s, amax, dec = quant(w, fos_block, fos_global)
    out |= {"fos_w": w, "fos_w.codes": c, "fos_w.scales": s, "fos_w.dec": np.array([dec], np.float32)}
    amax_w = amax
    rows_p, cols_p = 128, 64
    vals = np.zeros((rows_p, cols_p), np.uint8)
    vals[:40, :64] = c.reshape(40, 64)
    packed = (vals[:, 0::2] | (vals[:, 1::2] << 4)).astype(np.uint8)  # pack_unpacked_fp4: element 0 low
    sc = np.zeros((rows_p, cols_p // 16), np.uint8)
    sc[:40, :] = s.reshape(40, 4)
    out |= {
        "fos_w.values": packed,
        "fos_w.blocked": to_blocked(torch.from_numpy(sc)).numpy().copy(),
        "fos_w.amax": np.array([amax], np.float32),
    }
    x = bf16(tensor((6, 64), 4) * 2.0)
    c, s, amax, dec = quant(x, fos_block, fos_global)
    out |= {"fos_x": x, "fos_x.round": decoded(c, s, dec)}

    # One K/V cache block: 3 tokens × 4 heads × 64 channels as (tokens · heads, d).
    kv = tensor((12, 64), 5)
    kv[4, 0:16] *= 1e-5
    kv = bf16(kv)
    c, s, amax, _ = quant(kv, fos_block, fos_global)
    inv = F32(1.0 / (6.0 * 256.0))  # static_cast<float>(1.0 / (e2m1_max * e4m3_max))
    deq = []
    for i, code in enumerate(c):
        q = F32(GRID[code & 7] * (-1 if code & 8 else 1))
        v = q * e4m3_val(int(s[i // 16])) * (amax * inv)
        deq.append(float(torch.tensor([float(v)]).to(torch.bfloat16).float()[0]))
    out |= {
        "kv": kv,
        "kv.codes": c,
        "kv.scales": s,
        "kv.amax": np.array([amax], np.float32),
        "kv.deq": np.array(deq, np.float32),
    }

    d = root / "crates/longlive-core/tests/fixtures/nvfp4_release"
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}, d / "fixture.safetensors")
    print({k: v.shape for k, v in out.items()})

    # A tiny model_4o6.pt (torch.save of plain tensors and metadata, as the
    # release's export writes it), then the converter on it.
    gen = {
        "model.blocks.0.self_attn.q.quantized_weight_values": torch.from_numpy(packed.copy()),
        "model.blocks.0.self_attn.q.quantized_weight_scale_factors": torch.from_numpy(
            out["fos_w.blocked"].copy()
        ).view(torch.float8_e4m3fn),
        "model.blocks.0.self_attn.q.quantized_weight_amax": torch.tensor([amax_w], dtype=torch.float32),
        "model.blocks.0.self_attn.q.quantized_weight_metadata": torch.tensor([40, 64, 128, 64], dtype=torch.int32),
        "model.blocks.0.self_attn.q.bias": torch.arange(40, dtype=torch.float32).to(torch.bfloat16) / 8,
        "model.head.head.weight": torch.ones(4, 64, dtype=torch.bfloat16),
    }
    torch.save(
        {
            "generator": gen,
            "checkpoint_format": "longlive_generator_nvfp4",
            "checkpoint_version": 1,
            "quantization": {"format": "nvfp4", "backend": "fouroversix", "scale_rule": "mse", "materialized": True},
        },
        d / "release_4o6.pt",
    )
    import importlib.util

    spec = importlib.util.spec_from_file_location("convert_longlive", root / "scripts/convert_longlive.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    conv.sf.main(str(d / "release_4o6.pt"), str(d / "release_4o6.safetensors"), prefer=conv.PREFER, license="test fixture")


if __name__ == "__main__":
    main()
