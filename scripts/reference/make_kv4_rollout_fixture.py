"""Reference fixture for the LongLive 2.0 NVFP4 release's 4-bit K/V cache
(`kv_quant: true`) on the causal block forward.

    python3 -I scripts/reference/make_kv4_rollout_fixture.py
    (made with diffusers 0.43.0, torch 2.15.0+cpu, numpy 2.5.3 on 2026-12-08)

The block forward and the LongLive 2.0 token buffer are make_longlive_fixture.py's
(the `v2` path: roll past the effective sink, floating / front pins, the
per-shot RoPE offset), on a tiny random diffusers `WanTransformer3DModel` with
head_dim 64. What `kv_quant` changes is transcribed from NVlabs/LongLive 9fc80b2
`LongLive2.0/wan_5b/modules/causal_model.py` (`is_quantized_cache` in
`CausalWanSelfAttention.forward`, `_apply_cache_updates`) and
`pipeline/causal_diffusion_inference.py` (`block_token_size =
num_frame_per_block · frame_seq_length`):

* the forward attends to the cache decoded (`dequantize_kv_cache`) with its
  own new keys / values inserted unquantized; the roll moves whole blocks;
* afterwards each `block_token_size` chunk of the new RoPE'd keys and of the
  values, as `(tokens · heads, head_dim)` rows, is quantized with
  FourOverSix's MSE rule (one amax per chunk, `quantize_to_fp4` with the
  `kv` config) into the cache block `local_start / block_token_size + i`;
* decoding is `kv_dequant_cuda.cu`'s `(e2m1 · scale) · (amax · (1 / 1536))`
  to bf16. The transcription keeps the decoded bf16 values in the buffer.

The quantizer is make_nvfp4_release_fixture.py's (exact f32 operations). The
model runs in f32 here and the release's keys are bf16, so the values are
rounded to bf16 before they are quantized, as longlive-rs's backends do.

Scenario `kv4`: 2-frame blocks (the quantization unit), cache 6 frames,
global sink 2, scene cuts at chunks 2 and 4 (pins of 2 frames), φ = 1.5,
two noisy passes and a clean pass per block.

Writes crates/longlive-model/tests/fixtures/longlive_kv4_tiny.safetensors in
make_longlive_fixture.py's layout (`kv4.{k}.x / .v / .meta`).
"""
import importlib.util
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import WanTransformer3DModel
from safetensors.torch import save_file

root = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "nvfp4_release", pathlib.Path(__file__).with_name("make_nvfp4_release_fixture.py")
)
nv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nv)
F32 = np.float32

torch.manual_seed(5)
H, W = 4, 8
TPF = (H // 2) * (W // 2)
HEADS, HD = 2, 64
BLOCK = 2  # num_frame_per_block: the cache's quantization unit
BLK = BLOCK * TPF  # block_token_size


def rope_at(rope, nf, positions_t):
    p_t, p_h, p_w = rope.patch_size
    pph, ppw = H // p_h, W // p_w
    split = [rope.t_dim, rope.h_dim, rope.w_dim]
    fc = rope.freqs_cos.split(split, dim=1)
    fs = rope.freqs_sin.split(split, dim=1)
    d = rope.t_dim
    theta = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float64)[: d // 2] / d))
    pos = torch.tensor(positions_t, dtype=torch.float64)
    ang = (pos[:, None] * theta[None, :]).repeat_interleave(2, dim=1)
    tc, ts = ang.cos().float(), ang.sin().float()

    def build(t, sp):
        f = t.view(nf, 1, 1, -1).expand(nf, pph, ppw, -1)
        h = sp[1][:pph].view(1, pph, 1, -1).expand(nf, pph, ppw, -1)
        w = sp[2][:ppw].view(1, 1, ppw, -1).expand(nf, pph, ppw, -1)
        return torch.cat([f, h, w], dim=-1).reshape(1, nf * pph * ppw, 1, -1)

    return build(tc, fc), build(ts, fs)


def apply_rope(x, cos, sin):
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    c, s = cos[..., 0::2], sin[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out.type_as(x)


def kv4_roundtrip(chunk):
    """One cache block `[BLK, heads, hd]`: quantize_to_fp4 (FourOverSix MSE,
    one amax) of its bf16 rows, then the release's decode to bf16."""
    rows = nv.bf16(chunk.reshape(-1, HD).contiguous())
    codes, scales, amax, _ = nv.quant(rows, nv.fos_block, nv.fos_global)
    g = amax * F32(1.0 / (6.0 * 256.0))
    deq = np.empty(codes.shape, np.float32)
    for i, c in enumerate(codes):
        q = F32(nv.GRID[c & 7] * (-1 if c & 8 else 1))
        deq[i] = q * nv.e4m3_val(int(scales[i // 16])) * g
    return torch.from_numpy(deq).to(torch.bfloat16).float().view(chunk.shape)


class Cache:
    def __init__(self, cap_frames, sink_frames):
        self.k = torch.zeros(1, cap_frames * TPF, HEADS, HD)
        self.v = torch.zeros(1, cap_frames * TPF, HEADS, HD)
        self.cap = cap_frames * TPF
        self.sink = sink_frames * TPF
        self.global_end = 0
        self.local_end = 0
        self.pinned_start = -1
        self.pinned_len = 0


def self_attn_cached(attn, hs, cache, start_frame, policy):
    q = attn.norm_q(attn.to_q(hs)).unflatten(2, (attn.heads, -1))
    k = attn.norm_k(attn.to_k(hs)).unflatten(2, (attn.heads, -1))
    v = attn.to_v(hs).unflatten(2, (attn.heads, -1))
    n = k.shape[1]
    nf = n // TPF
    current_start = start_frame * TPF
    current_end = current_start + n
    cos, sin = rope_at(policy["rope"], nf, [start_frame + j + policy["t_offset"] for j in range(nf)])
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    has_pin = cache.pinned_start >= 0 and cache.pinned_len > 0
    g = cache.sink
    eff = g + cache.pinned_len if (has_pin and cache.pinned_start == g) else g
    # The buffer holds the decoded cache (dequantize_kv_cache).
    temp_k, temp_v = cache.k.clone(), cache.v.clone()
    if current_end > cache.global_end and n + cache.local_end > cache.cap:
        ev = n + cache.local_end - cache.cap
        rolled = cache.local_end - ev - eff
        assert eff % BLK == 0 and ev % BLK == 0 and rolled % BLK == 0, "the roll moves whole blocks"
        temp_k[:, eff:eff + rolled] = temp_k[:, eff + ev:eff + ev + rolled].clone()
        temp_v[:, eff:eff + rolled] = temp_v[:, eff + ev:eff + ev + rolled].clone()
        local_end = cache.local_end + current_end - cache.global_end - ev
        shift = ev if (has_pin and cache.pinned_start >= eff) else 0
    else:
        local_end = cache.local_end + current_end - cache.global_end
        shift = 0
    local_start = local_end - n
    # The forward's own keys / values are attended unquantized.
    temp_k[:, local_start:local_end] = k
    temp_v[:, local_start:local_end] = v
    kk, vv = temp_k[:, :local_end], temp_v[:, :local_end]
    out = F.scaled_dot_product_attention(q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2)).transpose(1, 2)
    # _apply_cache_updates: whole blocks, quantized one by one.
    assert local_start % BLK == 0 and n % BLK == 0
    for bi in range(n // BLK):
        a, b = local_start + bi * BLK, local_start + (bi + 1) * BLK
        temp_k[:, a:b] = kv4_roundtrip(k[0, bi * BLK:(bi + 1) * BLK])[None]
        temp_v[:, a:b] = kv4_roundtrip(v[0, bi * BLK:(bi + 1) * BLK])[None]
    cache.k, cache.v = temp_k, temp_v
    cache.global_end = max(cache.global_end, current_end)
    cache.local_end = local_end
    if shift:
        cache.pinned_start -= shift
    return attn.to_out[1](attn.to_out[0](out.flatten(2, 3).type_as(q)))


def cross_attn(attn, hs, enc):
    q = attn.norm_q(attn.to_q(hs)).unflatten(2, (attn.heads, -1))
    k = attn.norm_k(attn.to_k(enc)).unflatten(2, (attn.heads, -1))
    v = attn.to_v(enc).unflatten(2, (attn.heads, -1))
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    return attn.to_out[1](attn.to_out[0](out.flatten(2, 3).type_as(q)))


def causal_forward(tr, x, tframes, enc, caches, start_frame, policy):
    b, c, nf, h, w = x.shape
    _, p_h, p_w = tr.config.patch_size
    hs = tr.patch_embedding(x).flatten(2).transpose(1, 2)
    ts = torch.tensor(tframes, dtype=torch.float32).repeat_interleave(TPF)
    temb, tproj, enc_, _ = tr.condition_embedder(ts, enc, None, timestep_seq_len=nf * TPF)
    tproj = tproj.unflatten(2, (6, -1))
    for blk, cache in zip(tr.blocks, caches):
        sm, scm, gm, cs, csc, cg = (blk.scale_shift_table.unsqueeze(0) + tproj.float()).chunk(6, dim=2)
        sm, scm, gm, cs, csc, cg = (z.squeeze(2) for z in (sm, scm, gm, cs, csc, cg))
        norm = (blk.norm1(hs.float()) * (1 + scm) + sm).type_as(hs)
        hs = (hs.float() + self_attn_cached(blk.attn1, norm, cache, start_frame, policy) * gm).type_as(hs)
        hs = hs + cross_attn(blk.attn2, blk.norm2(hs.float()).type_as(hs), enc_)
        norm = (blk.norm3(hs.float()) * (1 + csc) + cs).type_as(hs)
        hs = (hs.float() + blk.ffn(norm).float() * cg).type_as(hs)
    shift, scale = (tr.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
    hs = (tr.norm_out(hs.float()) * (1 + scale.squeeze(2)) + shift.squeeze(2)).type_as(hs)
    hs = tr.proj_out(hs)
    pp = (nf, h // p_h, w // p_w)
    hs = hs.reshape(b, *pp, 1, p_h, p_w, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return hs.flatten(6, 7).flatten(4, 5).flatten(2, 3)


dit = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=HEADS, attention_head_dim=HD,
                            in_channels=4, out_channels=4, text_dim=16, freq_dim=16, ffn_dim=40,
                            num_layers=2, cross_attn_norm=True, qk_norm="rms_norm_across_heads",
                            eps=1e-6, rope_max_seq_len=64).eval()
with torch.no_grad():
    for name, p in dit.named_parameters():
        if "norm" in name and name.endswith("weight"):
            p.copy_(1 + 0.1 * torch.randn_like(p))
        else:
            p.copy_(0.2 * torch.randn_like(p))
ctx = {"a": torch.randn(1, 8, 16), "b": torch.randn(1, 8, 16)}
PROMPT = {"a": 0, "b": 1}
out = {"input.context.a": ctx["a"][0], "input.context.b": ctx["b"][0]}

with torch.no_grad():
    caches = [Cache(6, 2) for _ in dit.blocks]
    policy = {"rope": dit.rope}
    k = 0

    def record(kind, start, frames, prompt, t0, tf0, trest, x=None, v=None):
        global k
        out[f"kv4.{k}.meta"] = torch.tensor([kind, start, frames, PROMPT[prompt], t0, tf0, trest], dtype=torch.float32)
        if x is not None:
            out[f"kv4.{k}.x"], out[f"kv4.{k}.v"] = x[0], v[0]
        k += 1

    start, shot, phi = 0, 0, 1.5
    for chunk in range(6):
        cut = chunk in (2, 4)
        if cut:
            shot += 1
        prompt = "b" if shot % 2 else "a"
        t0 = start + shot * phi
        policy["t_offset"] = t0 - start
        for t in (757.0, 500.0, 0.0):
            x = torch.randn(1, 4, BLOCK, H, W)
            v = causal_forward(dit, x, [t] * BLOCK, ctx[prompt], caches, start, policy)
            record(0, start, BLOCK, prompt, t0, t, t, x, v)
        if cut:
            for c in caches:
                c.pinned_start = c.local_end - BLOCK * TPF
                c.pinned_len = BLOCK * TPF
            record(2, start, BLOCK, "a", 0.0, 0.0, 0.0)
        start += BLOCK

sd = {k_: v.detach().float().contiguous().clone() for k_, v in dit.state_dict().items()}
sd.update({k_: v.detach().float().contiguous() for k_, v in out.items()})
dst = root / "crates/longlive-model/tests/fixtures/longlive_kv4_tiny.safetensors"
save_file(sd, str(dst))
print("wrote", dst, len(out), "tensors")
