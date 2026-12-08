"""Reference fixture for Agentic LongLive's memory chain at the K/V level.

    pip install torch diffusers safetensors   (made with torch 2.15.0+cpu, diffusers 0.43.0)
    python3 -I scripts/reference/make_agentic_memory_fixture.py \
        <LongLive>/LongLive2.0/wan_5b/utils/fm_solvers_unipc.py

The DiT is the tiny `WanTransformer3DModel` of make_longlive_fixture.py,
loaded from crates/longlive-model/tests/fixtures/longlive_tiny.safetensors
(run that script first); the block forward and LongLive 2.0's token-buffer
cache (`global_end` / `local_end`, the roll past `effective_sink`, the
floating pin, `pinned_shift`) are the same transcription. On top of it,
transcribed from Agentic LongLive (`agentic_longlive/backends/longlive.py`):

* `_Engine.write_block(latent, text, position, context)`: reset, the
  context blocks' K/V copied to buffer blocks 0..n, `global_end =
  position · seq`, `local_end = n · tokens`, one clean forward (t = 0) at
  `position` with RoPE offset 0, the K/V of buffer block n returned;
* `_Engine.load_blocks(blocks, video_start)`: reset, the blocks copied in,
  `global_end = video_start · seq`, `local_end = n · tokens`;
* `MemoryChain.build` verbatim (G at frame 0; a new M one block after the
  newest M of a lower watermark, attending to G and the two newest of them;
  keep 4; restart on a new G or when the clock would pass `max_frames`);
* `LongLiveBackend._route`: keep `[G, M...]`, drop to `[G]` at
  `video_start = F`, recall `[G, M_loc]` with `M_loc` written at F
  attending to G;
* `LongLiveBackend.generate` with memory: the shot from `video_start` at
  RoPE offset φ, its first chunk pinned after its clean pass, the
  scene-cut text (here a second prompt) on the first block from shot 1 on,
  each block from noise through the release's own UniPC
  (`FlowUniPCMultistepScheduler`, loaded by path, a fresh scheduler per
  block, 4 steps at shift 5) then one clean forward.

Geometry: 8×12 latents (24 tokens per frame), 2-frame blocks, an 8-frame
cache (`local_attn_size`) with a 2-frame global sink (the release: 8 / 32 /
8), φ = 2, 3 blocks per shot (`video_frames` = 3·2 + 2), `max_frames` 22
so the clock restarts once.

Timeline (`shot` = generated, `build` = memory written only):
  0 shot  G1 + [M0]          keep    [G1, M0]
  1 shot  G1 + [M0, M1]      keep    [G1, M0, M1]
  2 shot  G1 + [M1, M2]      keep    [G1, M1, M2]    (4 blocks: Ms evicted, the pin reaches the front)
  3 shot  G1 + [M2, M3]      recall  [G1, M0']       (M0 rewritten at F after G1)
  4 build G1 + [M2, M3r]     a refinement of watermark 3 replaces M3
  5 shot  G1 + [M3r, M4]     keep    [G1, M3r, M4]   (written at 8 and 10, loaded behind 6 frames)
  6 shot  G1 + [M4]          drop    [G1]            (4 blocks)
  7 shot  G2 + [M4, M5]      new G: the chain restarts
  8 build G2 + [M5, M6]
  9 build G2 + [M6, M7]
 10 build G2 + [M7, M8]
 11 shot  G2 + [M8, M9]      the clock would pass max_frames: restart

Writes crates/longlive-model/tests/fixtures/agentic_memory_tiny.safetensors:
`ctx.{name}` [8, 16] text embeddings; `pic.{name}.latent` [4, 2, 8, 12] and
`pic.{name}.meta` = [watermark, ctx index]; per step s `step{s}.meta` =
[kind (0 shot, 1 build), g pic, route (0 keep, 1 drop, 2 recall, 3 new G),
recall pic, blocks, prompt ctx, cut ctx] (pics and ctxs as indexes into
the script's `PICS` / `CTX`, -1 none), `step{s}.ms` (pic indexes),
`step{s}.info` = [restart, video_start, n blocks loaded, written watermarks
(padded with -1 to 4), entry positions (padded with -1 to 4)],
`step{s}.noise{b}` and `step{s}.block{b}` (the clean latent) [4, 2, 8, 12];
`direct.*` the K/V of G1 and M0 written by `write_block` (`[heads, tokens,
d]` per layer) for a check of the write alone.
"""
import importlib.util
import pathlib
import sys

import torch
import torch.nn.functional as F
from diffusers import WanTransformer3DModel
from safetensors.torch import load_file, save_file

root = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fm_solvers_unipc", sys.argv[1])
unipc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unipc)

torch.manual_seed(11)

H, W = 8, 12
TPF = (H // 2) * (W // 2)
HEADS, HD = 2, 12
C = 4
FB = 2  # latent frames per block
CAP, SINK = 8, 2  # local_attn_size, sink_size (= global_sink_size) in frames
PHI = 2.0
BLOCKS_PER_SHOT = 3
MAX_FRAMES = 22
STEPS, SHIFT = 4, 5.0


# ---------------------------------------------------------------- the DiT and its cache
# (make_longlive_fixture.py's transcription of LongLive 2.0's token buffer)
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


class Cache:
    """One layer's LongLive 2.0 token buffer."""

    def __init__(self):
        self.k = torch.zeros(1, CAP * TPF, HEADS, HD)
        self.v = torch.zeros(1, CAP * TPF, HEADS, HD)
        self.cap = CAP * TPF
        self.sink = SINK * TPF
        self.global_end = 0
        self.local_end = 0
        self.pinned_start = -1
        self.pinned_len = 0


def self_attn_cached(attn, hs, cache, start_frame, t_offset):
    q = attn.norm_q(attn.to_q(hs)).unflatten(2, (attn.heads, -1))
    k = attn.norm_k(attn.to_k(hs)).unflatten(2, (attn.heads, -1))
    v = attn.to_v(hs).unflatten(2, (attn.heads, -1))
    n = k.shape[1]
    nf = n // TPF
    current_start = start_frame * TPF
    current_end = current_start + n
    cos, sin = rope_at(dit.rope, nf, [start_frame + j + t_offset for j in range(nf)])
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    has_pin = cache.pinned_start >= 0 and cache.pinned_len > 0
    g = cache.sink
    eff = g + cache.pinned_len if (has_pin and cache.pinned_start == g) else g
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
    temp_k[:, local_start:local_end] = k
    temp_v[:, local_start:local_end] = v
    kk, vv = temp_k[:, :local_end], temp_v[:, :local_end]
    out = F.scaled_dot_product_attention(q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2)).transpose(1, 2)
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


def causal_forward(x, t, enc, caches, start_frame, t_offset):
    tr = dit
    b, c, nf, h, w = x.shape
    _, p_h, p_w = tr.config.patch_size
    hs = tr.patch_embedding(x).flatten(2).transpose(1, 2)
    ts = torch.full([nf * TPF], float(t), dtype=torch.float32)
    temb, tproj, enc_, _ = tr.condition_embedder(ts, enc, None, timestep_seq_len=nf * TPF)
    tproj = tproj.unflatten(2, (6, -1))
    for blk, cache in zip(tr.blocks, caches):
        sm, scm, gm, cs, csc, cg = (blk.scale_shift_table.unsqueeze(0) + tproj.float()).chunk(6, dim=2)
        sm, scm, gm, cs, csc, cg = (z.squeeze(2) for z in (sm, scm, gm, cs, csc, cg))
        norm = (blk.norm1(hs.float()) * (1 + scm) + sm).type_as(hs)
        hs = (hs.float() + self_attn_cached(blk.attn1, norm, cache, start_frame, t_offset) * gm).type_as(hs)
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
weights = load_file(str(root / "crates/longlive-model/tests/fixtures/longlive_tiny.safetensors"))
dit.load_state_dict({k: v for k, v in weights.items() if k in dit.state_dict()}, strict=True)


# ---------------------------------------------------------------- Agentic LongLive's engine
class Engine:
    """`_Engine`'s cache operations (`reset_cache`, `write_block`, `load_blocks`, `forward`)."""

    def __init__(self):
        self.caches = [Cache() for _ in dit.blocks]
        self.tokens = FB * TPF
        self.rope_offset = 0.0

    def reset_cache(self):
        for c in self.caches:
            c.global_end = c.local_end = 0
            c.pinned_start, c.pinned_len = -1, 0

    def _copy_in(self, blocks):
        for j, block in enumerate(blocks):
            for c, (k, v) in zip(self.caches, block):
                c.k[:, j * self.tokens:(j + 1) * self.tokens] = k
                c.v[:, j * self.tokens:(j + 1) * self.tokens] = v

    def forward(self, x, t, enc, start_frame):
        return causal_forward(x, t, enc, self.caches, start_frame, self.rope_offset)

    def write_block(self, latent, text, position, context):
        n = len(context)
        assert (n + 1) * FB <= CAP, "memory context does not fit the attention window"
        self.reset_cache()
        self._copy_in(context)
        for c in self.caches:
            c.global_end = position * TPF
            c.local_end = n * self.tokens
        self.rope_offset = 0.0
        self.forward(latent, 0.0, text, position)
        return [(c.k[:, n * self.tokens:(n + 1) * self.tokens].clone(),
                 c.v[:, n * self.tokens:(n + 1) * self.tokens].clone()) for c in self.caches]

    def load_blocks(self, blocks, video_start):
        self.reset_cache()
        self._copy_in(blocks)
        for c in self.caches:
            c.global_end = video_start * TPF
            c.local_end = len(blocks) * self.tokens

    def pin_current_chunk(self, nf):
        chunk = nf * TPF
        pin_len = min(SINK * TPF, chunk)
        for c in self.caches:
            c.pinned_start = c.local_end - chunk
            c.pinned_len = pin_len


class MemoryChain:
    """`agentic_longlive/backends/longlive.py::MemoryChain`, verbatim but for the lock."""

    def __init__(self, frames_per_block, max_frames, keep=4):
        self.F = frames_per_block
        self.max_frames = max_frames
        self.keep = keep
        self.g_key = None
        self.g_kv = None
        self.entries = []
        self.restarts = 0

    def build(self, write, g, ms, video_frames):
        g_key = g[0] if g else None
        restart = g_key != self.g_key or self.g_kv is None and g is not None
        last = max([e["pos"] for e in self.entries], default=0)
        if last + (len(ms) + 1) * self.F + video_frames > self.max_frames:
            restart = True
        if restart:
            self.entries, self.g_key, self.g_kv = [], g_key, None
            self.restarts += 1
            if g is not None:
                self.g_kv = write(g[1], g[2], 0, [])
        base = [self.g_kv] if self.g_kv is not None else []
        blocks, written, newest_pos = list(base), [], None
        for key, watermark, latent, text in ms:
            entry = next((e for e in self.entries if e["key"] == key), None)
            if entry is None:
                kept = [e for e in self.entries if e["watermark"] < watermark]
                pos = kept[-1]["pos"] + self.F if kept else (self.F if base else 0)
                kv = write(latent, text, pos, base + [e["kv"] for e in kept[-2:]])
                entry = {"key": key, "watermark": watermark, "pos": pos, "kv": kv}
                self.entries = (kept + [entry])[-self.keep:]
                written.append(watermark)
            blocks.append(entry["kv"])
            newest_pos = entry["pos"]
        video_start = (newest_pos + self.F) if newest_pos is not None else (self.F if base else 0)
        return blocks, video_start, {"restart": restart, "written": written, "video_start": video_start,
                                     "positions": [e["pos"] for e in self.entries]}


# ---------------------------------------------------------------- inputs
CTX = ["g1", "g2"] + [f"m{i}" for i in range(10)] + ["m3r"] + [f"p{s}" for s in range(12)] + \
    [f"cut{s}" for s in range(12)]
ctx = {name: torch.randn(1, 8, 16) for name in CTX}
PICS = ["G1", "G2"] + [f"M{i}" for i in range(10)] + ["M3r"]
pic_ctx = {"G1": "g1", "G2": "g2", "M3r": "m3r", **{f"M{i}": f"m{i}" for i in range(10)}}
pic_wm = {"G1": -1, "G2": -1, "M3r": 3, **{f"M{i}": i for i in range(10)}}
pic_latent = {p: torch.randn(1, C, FB, H, W) for p in PICS}
out = {}
for name in CTX:
    out[f"ctx.{name}"] = ctx[name][0]
for p in PICS:
    out[f"pic.{p}.latent"] = pic_latent[p][0]
    out[f"pic.{p}.meta"] = torch.tensor([pic_wm[p], CTX.index(pic_ctx[p])], dtype=torch.float32)


def item(p):
    """An M as `build` takes it: (key, watermark, latent, text)."""
    return (p, pic_wm[p], pic_latent[p], ctx[pic_ctx[p]])


def g_item(p):
    """G as `build` takes it: (key, latent, text)."""
    return (p, pic_latent[p], ctx[pic_ctx[p]])


# ---------------------------------------------------------------- the session
KEEP, DROP, RECALL, NEW_G = 0, 1, 2, 3
STEPS_PLAN = [
    # kind, G, ms, route, recall pic, blocks
    ("shot", "G1", ["M0"], KEEP, None, 3),
    ("shot", "G1", ["M0", "M1"], KEEP, None, 3),
    ("shot", "G1", ["M1", "M2"], KEEP, None, 4),
    ("shot", "G1", ["M2", "M3"], RECALL, "M0", 3),
    ("build", "G1", ["M2", "M3r"], KEEP, None, 0),
    ("shot", "G1", ["M3r", "M4"], KEEP, None, 3),
    ("shot", "G1", ["M4"], DROP, None, 4),
    ("shot", "G2", ["M4", "M5"], NEW_G, None, 3),
    ("build", "G2", ["M5", "M6"], KEEP, None, 0),
    ("build", "G2", ["M6", "M7"], KEEP, None, 0),
    ("build", "G2", ["M7", "M8"], KEEP, None, 0),
    ("shot", "G2", ["M8", "M9"], KEEP, None, 3),
]

engine = Engine()
chain = MemoryChain(FB, MAX_FRAMES)
video_frames = BLOCKS_PER_SHOT * FB + int(PHI)
shot = 0
with torch.no_grad():
    # write_block alone: G1 at 0, M0 at F after it.
    g_kv = engine.write_block(pic_latent["G1"], ctx["g1"], 0, [])
    m_kv = engine.write_block(pic_latent["M0"], ctx["m0"], FB, [g_kv])
    for name, kv in (("g", g_kv), ("m", m_kv)):
        for li, (k, v) in enumerate(kv):
            out[f"direct.{name}.{li}.k"] = k[0].transpose(0, 1).contiguous()
            out[f"direct.{name}.{li}.v"] = v[0].transpose(0, 1).contiguous()

    for s, (kind, g, ms, route, recall, nblocks) in enumerate(STEPS_PLAN):
        blocks, video_start, info = chain.build(engine.write_block, g_item(g), [item(m) for m in ms], video_frames)
        if kind == "shot":
            if route == DROP:
                blocks, video_start = blocks[:1], FB
            elif route == RECALL:
                kv = engine.write_block(pic_latent[recall], ctx[pic_ctx[recall]], FB, blocks[:1])
                blocks, video_start = blocks[:1] + [kv], 2 * FB
            engine.load_blocks(blocks, video_start)
            engine.rope_offset = PHI
            prompt, cut = ctx[f"p{s}"], ctx[f"cut{s}"]
            for b in range(nblocks):
                noise = torch.randn(1, C, FB, H, W)
                out[f"step{s}.noise{b}"] = noise[0]
                latents = noise
                frame = video_start + b * FB
                cond = cut if (b == 0 and shot > 0) else prompt
                sch = unipc.FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1,
                                                        use_dynamic_shifting=False)
                sch.set_timesteps(STEPS, device="cpu", shift=SHIFT)
                for t in sch.timesteps:
                    flow = engine.forward(latents, float(t), cond, frame)
                    latents = sch.step(flow, t, latents, return_dict=False)[0]
                engine.forward(latents, 0.0, cond, frame)
                if b == 0:
                    engine.pin_current_chunk(FB)
                out[f"step{s}.block{b}"] = latents[0]
            shot += 1
        pad = lambda xs: (list(xs) + [-1] * 4)[:4]  # noqa: E731
        out[f"step{s}.meta"] = torch.tensor([
            0 if kind == "shot" else 1, PICS.index(g), route, PICS.index(recall) if recall else -1, nblocks,
            CTX.index(f"p{s}"), CTX.index(f"cut{s}")], dtype=torch.float32)
        out[f"step{s}.ms"] = torch.tensor([PICS.index(m) for m in ms], dtype=torch.float32)
        loaded = len(blocks) if kind == "shot" else 0
        out[f"step{s}.info"] = torch.tensor(
            [float(info["restart"]), video_start if kind == "shot" else info["video_start"], loaded]
            + pad(info["written"]) + pad(info["positions"]), dtype=torch.float32)
        print(f"step {s}: {kind} {g} {ms} route {route} -> {info}, video_start {video_start}, {loaded} blocks")

dst = root / "crates/longlive-model/tests/fixtures/agentic_memory_tiny.safetensors"
save_file({k: v.detach().float().contiguous() for k, v in out.items()}, str(dst))
dst.chmod(0o644)
print("wrote", dst, len(out), "tensors")
