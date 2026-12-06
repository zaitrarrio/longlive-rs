"""Reference fixture for LongLive's KV-cache policies on the causal block forward.

    pip install torch diffusers safetensors      (made with diffusers 0.43.0, torch 2.15.0+cpu)
    python scripts/reference/make_longlive_fixture.py

The block forward is the one of make_causal_fixture.py (strobe's
`causal_forward` on a tiny random diffusers `WanTransformer3DModel`); the
cache is a transcription of LongLive's token buffer, not of longlive-rs's
ring:

* LongLive 1.0 (`LongLive1.0/wan/modules/causal_model.py`, `CausalWanSelfAttention`
  with a KV cache): `global_end` / `local_end` indices, a roll past the
  `sink` prefix when a new block does not fit, `is_recompute = current_end
  <= global_end and current_start > 0` protecting the sink from writes,
  attention over `[0, local_end)`; the prompt switch of
  `pipeline/interactive_causal_inference.py::_recache_after_switch` with
  `global_sink` (the cache is not zeroed; the last `min(cap, done)` frames
  run at t = 0 under the new prompt from `current_start = recache_start`).
* The Infinity-RoPE variant (`causal_model_infinity.py`): keys stored without
  RoPE, the cached keys rotated at their buffer index on every forward, the
  queries at `local_start / frame_seqlen ...`.
* LongLive 2.0 (`LongLive2.0/wan_5b/modules/causal_model.py`): the roll past
  `effective_sink` (global sink, plus a pinned shot chunk once it sits right
  after it), a floating pin following the roll (`pinned_shift`), the pin set
  after a scene cut's clean pass (`pipeline/causal_diffusion_inference.py::
  _pin_current_chunk`), the per-shot temporal RoPE offset (`shot · φ` added
  to every position, `utils/position_embedding_utils.py`), a one-frame first
  block, and per-frame timesteps (the I2V first frame at t = 0).

Scenarios (all on the 8×12 latent, 24 tokens per frame):
  switch   1-frame blocks, cache 4, sink 1, absolute RoPE; prompt B after
           block 1 (recache from frame 0) and A again after block 5.
  infinity the same with Infinity-RoPE; one switch after block 4.
  shots    a 1-frame first block then 2-frame blocks, cache 6, global sink
           2, scene cuts at chunks 2, 4, 6 (pins of 2 frames), φ = 1.5.
  i2v      2-frame blocks, cache 6, sink 2; the first block's frame 0 at
           t = 0 while frame 1 denoises.
  memory   Agentic LongLive (`backends/longlive.py`: `write_block`,
           `load_blocks`, `generate`): a 2-block shot, then the cache reset
           and two memory blocks (the shot's first and last latents) written
           clean at frames 0 and 2 under their texts, then a cut shot of three
           blocks from frame 4 at RoPE offset φ = 1.5 with its first chunk
           pinned (cache 6, global sink 2).

Writes crates/longlive-model/tests/fixtures/longlive_tiny.safetensors: the
weights, `input.context.{a,b}`, and per forward k of scenario s
`{s}.{k}.x`, `{s}.{k}.v` (expected) and `{s}.{k}.meta` =
[kind, start_frame, frames, prompt, rope_t0, t_frame0, t_rest] with kind 0 =
block, 1 = recache, 2 = pin (start, frames = len; no x / v), 3 = reset (no
x / v).
"""
import math
import pathlib

import torch
import torch.nn.functional as F
from diffusers import WanTransformer3DModel
from safetensors.torch import save_file

root = pathlib.Path(__file__).resolve().parents[2]
torch.manual_seed(3)

H, W = 8, 12
TPF = (H // 2) * (W // 2)
HEADS, HD = 2, 12


def rope_at(rope, nf, positions_t):
    """cos / sin `[1, nf·h·w, 1, HD]` with temporal positions `positions_t`
    (floats, one per frame) and the spatial table."""
    p_t, p_h, p_w = rope.patch_size
    pph, ppw = H // p_h, W // p_w
    split = [rope.t_dim, rope.h_dim, rope.w_dim]
    fc = rope.freqs_cos.split(split, dim=1)
    fs = rope.freqs_sin.split(split, dim=1)
    d = rope.t_dim
    theta = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float64)[: d // 2] / d))
    pos = torch.tensor(positions_t, dtype=torch.float64)
    ang = (pos[:, None] * theta[None, :]).repeat_interleave(2, dim=1)  # interleaved pairs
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


class Cache:
    """One layer's LongLive token buffer."""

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
    relative = policy["relative"]
    phi = policy.get("t_offset", 0.0)
    if not relative:
        cos, sin = rope_at(policy["rope"], nf, [start_frame + j + phi for j in range(nf)])
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    has_pin = cache.pinned_start >= 0 and cache.pinned_len > 0
    if policy["v2"]:
        g = cache.sink
        if has_pin and cache.pinned_start == g:
            eff = g + cache.pinned_len
        elif has_pin:
            eff = g
        else:
            eff = g
    else:
        eff = cache.sink
    is_recompute = (not policy["v2"]) and current_end <= cache.global_end and current_start > 0
    temp_k, temp_v = cache.k.clone(), cache.v.clone()
    if current_end > cache.global_end and n + cache.local_end > cache.cap:
        ev = n + cache.local_end - cache.cap
        rolled = cache.local_end - ev - eff
        temp_k[:, eff:eff + rolled] = temp_k[:, eff + ev:eff + ev + rolled].clone()
        temp_v[:, eff:eff + rolled] = temp_v[:, eff + ev:eff + ev + rolled].clone()
        local_end = cache.local_end + current_end - cache.global_end - ev
        shift = ev if (has_pin and cache.pinned_start >= eff) else 0
    else:
        local_end = cache.local_end + current_end - cache.global_end
        shift = 0
    local_start = local_end - n
    ws = max(local_start, cache.sink) if is_recompute else local_start
    off = ws - local_start
    if local_end - ws > 0:
        temp_k[:, ws:local_end] = k[:, off:]
        temp_v[:, ws:local_end] = v[:, off:]
    kk, vv = temp_k[:, :local_end], temp_v[:, :local_end]
    if relative:
        nc = local_end // TPF
        cos, sin = rope_at(policy["rope"], nc, list(range(nc)))
        kk = apply_rope(kk, cos, sin)
        q0 = local_start // TPF
        cos, sin = rope_at(policy["rope"], nf, list(range(q0, q0 + nf)))
        q = apply_rope(q, cos, sin)
    out = F.scaled_dot_product_attention(q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2)).transpose(1, 2)
    # _apply_cache_updates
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


def jitter(model):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.2 * torch.randn_like(p))


dit = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=HEADS, attention_head_dim=HD,
                            in_channels=4, out_channels=4, text_dim=16, freq_dim=16, ffn_dim=40,
                            num_layers=2, cross_attn_norm=True, qk_norm="rms_norm_across_heads",
                            eps=1e-6, rope_max_seq_len=64).eval()
jitter(dit)
ctx = {"a": torch.randn(1, 8, 16), "b": torch.randn(1, 8, 16)}
PROMPT = {"a": 0, "b": 1}
out = {"input.context.a": ctx["a"][0], "input.context.b": ctx["b"][0]}


class Run:
    def __init__(self, name, cap, sink, policy):
        self.name, self.policy, self.k = name, policy, 0
        self.caches = [Cache(cap, sink) for _ in dit.blocks]
        self.latents = {}

    def record(self, kind, start, frames, prompt, t0, tf0, trest, x=None, v=None):
        p = f"{self.name}.{self.k}"
        out[f"{p}.meta"] = torch.tensor([kind, start, frames, PROMPT[prompt], t0, tf0, trest], dtype=torch.float32)
        if x is not None:
            out[f"{p}.x"], out[f"{p}.v"] = x[0], v[0]
        self.k += 1

    def forward(self, kind, x, tframes, prompt, start, t0):
        self.policy["t_offset"] = t0 - start
        v = causal_forward(dit, x, tframes, ctx[prompt], self.caches, start, self.policy)
        self.record(kind, start, x.shape[2], prompt, t0, tframes[0], tframes[-1], x, v)
        return v

    def block(self, start, nf, prompt, t0=None, first_t0=False):
        t0 = start if t0 is None else t0
        for t in (757.0, 500.0):
            x = torch.randn(1, 4, nf, H, W)
            tf = [t] * nf
            if first_t0:
                tf[0] = 0.0
            self.forward(0, x, tf, prompt, start, t0)
        x = torch.randn(1, 4, nf, H, W)  # the clean pass: its x is the block's latent
        self.forward(0, x, [0.0] * nf, prompt, start, t0)
        for j in range(nf):
            self.latents[start + j] = x[:, :, j:j + 1]

    def recache(self, done, cap_frames, prompt):
        n = min(cap_frames, done)
        start = done - n
        x = torch.cat([self.latents[f] for f in range(start, done)], dim=2)
        self.forward(1, x, [0.0] * n, prompt, start, start)

    def reset(self):
        for c in self.caches:
            c.global_end = c.local_end = 0
            c.pinned_start, c.pinned_len = -1, 0
        self.record(3, 0, 0, "a", 0.0, 0.0, 0.0)

    def memory_block(self, start, latent, prompt):
        self.forward(0, latent, [0.0] * latent.shape[2], prompt, start, start)

    def pin(self, start, nf, sink_frames):
        ln = min(sink_frames, nf) * TPF
        for c in self.caches:
            chunk_tokens = nf * TPF
            c.pinned_start = c.local_end - chunk_tokens
            c.pinned_len = ln
        self.record(2, start, min(sink_frames, nf), "a", 0.0, 0.0, 0.0)


rope = dit.rope
with torch.no_grad():
    # switch: LongLive 1.0 interactive, absolute RoPE.
    r = Run("switch", 4, 1, {"v2": False, "relative": False, "rope": rope})
    prompt = "a"
    for b in range(8):
        r.block(b, 1, prompt)
        if b == 1:
            prompt = "b"
            r.recache(b + 1, 4, prompt)
        if b == 5:
            prompt = "a"
            r.recache(b + 1, 4, prompt)
    # infinity: LongLive 1.0 Infinity-RoPE.
    r = Run("infinity", 4, 1, {"v2": False, "relative": True, "rope": rope})
    prompt = "a"
    for b in range(7):
        r.block(b, 1, prompt)
        if b == 4:
            prompt = "b"
            r.recache(b + 1, 4, prompt)
    # shots: LongLive 2.0 multi-shot sinks with a RoPE offset per shot.
    r = Run("shots", 6, 2, {"v2": True, "relative": False, "rope": rope})
    start, shot, phi = 0, 0, 1.5
    for chunk, nf in enumerate([1, 2, 2, 2, 2, 2, 2, 2]):
        cut = chunk in (2, 4, 6)
        if cut:
            shot += 1
        prompt = "b" if shot % 2 else "a"
        r.block(start, nf, prompt, t0=start + shot * phi)
        if cut:
            r.pin(start, nf, 2)
        start += nf
    # i2v: per-frame timesteps on the first block.
    r = Run("i2v", 6, 2, {"v2": True, "relative": False, "rope": rope})
    for b in range(4):
        r.block(2 * b, 2, "a", first_t0=(b == 0))

    # memory: Agentic LongLive's sink prefill between shots.
    r = Run("memory", 6, 2, {"v2": True, "relative": False, "rope": rope})
    r.block(0, 2, "a")
    r.block(2, 2, "a")
    g = torch.cat([r.latents[0], r.latents[1]], dim=2)
    m = torch.cat([r.latents[2], r.latents[3]], dim=2)
    r.reset()
    r.memory_block(0, g, "a")
    r.memory_block(2, m, "a")
    for j, start in enumerate((4, 6, 8)):
        r.block(start, 2, "b", t0=start + 1.5)
        if j == 0:
            r.pin(start, 2, 2)

sd = {k: v.detach().float().contiguous().clone() for k, v in dit.state_dict().items()}
sd.update({k: v.detach().float().contiguous() for k, v in out.items()})
dst = root / "crates/longlive-model/tests/fixtures/longlive_tiny.safetensors"
save_file(sd, str(dst))
print("wrote", dst, len(out), "tensors")
