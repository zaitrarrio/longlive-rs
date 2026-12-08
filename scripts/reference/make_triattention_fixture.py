"""Reference fixture for TriAttention's KV compression of LongLive 1.0's cache.

    pip install torch safetensors            (fixture made with torch 2.15.0+cpu)
    git clone https://github.com/WeianMao/triattention /tmp/triattention   # commit ee5e2f8 (2026-12-08)
    python3 -I scripts/reference/make_triattention_fixture.py /tmp/triattention

TriAttention (Mao et al., arXiv 2604.04921, Apache-2.0) prunes LongLive's
local-attention window to a token budget with a trigonometric score of every
cached key against the model's calibrated mean query (`longlive/kv_compression.py`,
`LongLiveKVCompressor`). This script runs that class as released on a tiny
random cache and records what `longlive_core::triattn` must reproduce:

  * the raw per-(layer, head, token) scores of the dynamic region
    (`_compute_layer_head_scores`: RoPE inverted analytically from the
    tail-anchored positions, `q_mean · conj(k)` phase, the geometric frame
    offsets, mean or max over them);
  * the kept slot indices after normalisation and top-k (`_compress_perhead`
    / `_compress_layer_perhead` with `tie_break_noise` off: the Rust port
    breaks ties to the lower index instead of torch's CPU noise), sink and
    tail included, sorted;
  * the compacted K / V caches.

Four cases: layer_perhead with mean offsets; perhead with max offsets and
mean-of-layers; perhead with max-over-layers; and layer_perhead without a
sink. Writes crates/longlive-model/tests/fixtures/triattention_tiny.safetensors
(`stats.*`, `cache.k.{l}` / `cache.v.{l}` as `[S, H, D]`, `{case}.scores`
`[L, H, T]`, `{case}.keep` `[L, H, new]`, `{case}.k.{l}` / `.v.{l}` `[new, H, D]`),
the geometry in `__metadata__`.
"""
import json
import pathlib
import sys
import tempfile

import torch
from safetensors.torch import save_file

root = pathlib.Path(__file__).resolve().parents[2]
release = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(release))
from longlive.kv_compression import KVCompressionConfig, LongLiveKVCompressor  # noqa: E402

torch.manual_seed(7)

L, H, D = 2, 2, 12            # layers, heads, head_dim (F = 6: 2 temporal + 2 + 2)
GH, GW = 2, 3                 # token grid per frame
TPF = GH * GW
CAP_FRAMES = 8                # cache capacity (frames)
S_FRAMES = 7                  # valid slots (local_end_index)
G_FRAMES = 10                 # absolute end (global_end_index)
CUR_END_FRAME = 10
OFFSET_MAX = 4                # offsets 1, 2, 4
F = D // 2

q_mean = torch.randn(L, H, F, dtype=torch.float32) + 1j * torch.randn(L, H, F, dtype=torch.float32)
q_abs = q_mean.abs() + torch.rand(L, H, F) * 0.5
stats_dir = tempfile.mkdtemp()
stats_path = pathlib.Path(stats_dir) / "stats.pt"
torch.save({"metadata": {"model_name": "tiny"}, "q_mean_real": q_mean.real.clone(), "q_mean_imag": q_mean.imag.clone(),
            "q_abs_mean": q_abs.clone(), "token_count": torch.ones(L, dtype=torch.float64)}, stats_path)

S, G = S_FRAMES * TPF, G_FRAMES * TPF
ks = [torch.randn(1, CAP_FRAMES * TPF, H, D) for _ in range(L)]
vs = [torch.randn(1, CAP_FRAMES * TPF, H, D) for _ in range(L)]
for t in ks + vs:
    t[:, S:] = 0.0   # beyond local_end the reference holds zeros


def cache():
    return [{"k": ks[l].clone(), "v": vs[l].clone(),
             "global_end_index": torch.tensor([G], dtype=torch.long),
             "local_end_index": torch.tensor([S], dtype=torch.long)} for l in range(L)]


CASES = {
    # name: (pruning_mode, score_aggregation, perhead_layer_aggregation, sink_size, budget_tokens, keep_last_frames)
    "lp_mean": ("layer_perhead", "mean", "mean_of_layer_max", 1, 5 * TPF, 2),
    "ph_max": ("perhead", "max", "mean_of_layer_max", 1, 5 * TPF, 2),
    "ph_layermax": ("perhead", "mean", "max", 1, 4 * TPF + 3, 1),
    "nosink": ("layer_perhead", "mean", "mean_of_layer_max", 0, 3 * TPF + 2, 1),
}

out = {
    "stats.q_mean_real": q_mean.real.contiguous(),
    "stats.q_mean_imag": q_mean.imag.contiguous(),
    "stats.q_abs_mean": q_abs.contiguous(),
}
for l in range(L):
    out[f"cache.k.{l}"] = ks[l][0, :S].contiguous()
    out[f"cache.v.{l}"] = vs[l][0, :S].contiguous()
meta = {"layers": L, "heads": H, "head_dim": D, "grid_h": GH, "grid_w": GW, "cap_frames": CAP_FRAMES,
        "local_end": S, "global_end": G, "current_end_frame": CUR_END_FRAME, "offset_max_frames": OFFSET_MAX,
        "cases": {}}
for name, (mode, agg, lagg, sink, budget, keep_last) in CASES.items():
    cfg = KVCompressionConfig(stats_path=stats_path, budget_tokens=budget, compress_every_n_frames=1,
                              keep_last_frames=keep_last, frame_seq_length=TPF, mode="compress", pruning_mode=mode,
                              score_aggregation=agg, perhead_layer_aggregation=lagg, offset_max_frames=OFFSET_MAX,
                              normalize_scores=True, tie_break_noise=False, grid_h=GH, grid_w=GW, sink_size=sink,
                              protect_sink=True)
    comp = LongLiveKVCompressor(cfg)
    kv = cache()
    comp._load_stats(torch.device("cpu"))
    comp._sync_position_state(kv, L, H, torch.device("cpu"))
    sink_tokens = sink * TPF
    keep_last_tokens = min(min(budget, S), keep_last * TPF)
    if sink_tokens + keep_last_tokens > min(budget, S):
        keep_last_tokens = max(0, min(budget, S) - sink_tokens)
    dyn = S - keep_last_tokens - sink_tokens
    scores = comp._compute_layer_head_scores(kv, dynamic_len=dyn, current_end_frame=CUR_END_FRAME, dynamic_offset=sink_tokens)
    out[f"{name}.scores"] = scores.clone()
    # The kept indices, read back from the compacted cache: the reference
    # does not return them, so record them from the position state instead.
    before = [(kv[l]["k"].clone(), kv[l]["v"].clone()) for l in range(L)]
    ok = comp.maybe_compress(kv, current_end_frame=CUR_END_FRAME, force=True)
    assert ok, name
    new = int(kv[0]["local_end_index"].item())
    keep = torch.empty(L, H, new, dtype=torch.long)
    for l in range(L):
        for h in range(H):
            for j in range(new):
                row = kv[l]["k"][0, j, h]
                hits = (before[l][0][0, :S, h] == row).all(dim=1).nonzero().flatten()
                assert hits.numel() == 1, (name, l, h, j, hits)
                keep[l, h, j] = hits[0]
                assert torch.equal(kv[l]["v"][0, j, h], before[l][1][0, hits[0], h])
        out[f"{name}.k.{l}"] = kv[l]["k"][0, :new].contiguous()
        out[f"{name}.v.{l}"] = kv[l]["v"][0, :new].contiguous()
        assert (kv[l]["k"][0, new:] == 0).all()
    out[f"{name}.keep"] = keep.to(torch.float32)
    meta["cases"][name] = {"pruning_mode": mode, "score_aggregation": agg, "perhead_layer_aggregation": lagg,
                           "sink_size": sink, "budget_tokens": budget, "keep_last_frames": keep_last, "new_len": new,
                           "dynamic_len": dyn}
    print(f"{name}: {S} -> {new} tokens, dynamic {dyn}, scores {tuple(scores.shape)}")

dest = root / "crates/longlive-model/tests/fixtures/triattention_tiny.safetensors"
save_file(out, str(dest), metadata={"geometry": json.dumps(meta), "torch": torch.__version__,
                                    "triattention": "github.com/WeianMao/triattention"})
print(f"wrote {dest}")
