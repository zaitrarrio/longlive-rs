"""LoRA merge fixture: LongLive-Plug's own `scripts/merge_lora.py` on a tiny
native-Wan-named DiT, for `longlive_core::lora` to match.

    python3 scripts/reference/make_plug_merge_fixture.py /path/to/LongLive/LongLive-Plug/scripts/merge_lora.py

Writes crates/longlive-core/tests/fixtures/plug_merge/: `base.safetensors`
(Diffusers names, through convert_self_forcing.py's renames), `few_step.safetensors`
and `cfg.safetensors` (PEFT keys exactly as released: `base_model.model.` and
native Wan module names, `.default` on one of them), and
`expected.safetensors` (merge_lora.py's merge at weights 1.0 / 0.5, alpha =
rank, renamed). Made with torch 2.15.0+cpu.
"""
import importlib.util
import pathlib
import sys

import torch
from safetensors.torch import save_file

root = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("merge_lora", sys.argv[1])
ml = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ml)
spec = importlib.util.spec_from_file_location("csf", root / "scripts/convert_self_forcing.py")
csf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(csf)

torch.manual_seed(7)
D, F = 12, 20
base = {}
for b in range(2):
    for m in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
              "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o"):
        base[f"blocks.{b}.{m}.weight"] = torch.randn(D, D)
    base[f"blocks.{b}.ffn.0.weight"] = torch.randn(F, D)
    base[f"blocks.{b}.ffn.2.weight"] = torch.randn(D, F)
    base[f"blocks.{b}.norm3.weight"] = torch.randn(D)  # not a LoRA target


def adapter(rank, default, modules):
    out = {}
    for name in modules:
        w = base[name + ".weight"]
        tag = ".default" if default else ""
        out[f"base_model.model.{name}.lora_A{tag}.weight"] = 0.3 * torch.randn(rank, w.shape[1])
        out[f"base_model.model.{name}.lora_B{tag}.weight"] = 0.3 * torch.randn(w.shape[0], rank)
    return out


linears = sorted(k[:-len(".weight")] for k, v in base.items() if v.ndim == 2)
few = adapter(4, False, linears)
cfg = adapter(3, True, [m for m in linears if "ffn" in m or "self_attn" in m])
d = root / "crates/longlive-core/tests/fixtures/plug_merge"
d.mkdir(parents=True, exist_ok=True)
save_file(few, str(d / "few_step.safetensors"))
save_file(cfg, str(d / "cfg.safetensors"))
merged = {k: v.clone() for k, v in base.items()}
ml.merge(merged, [ml.adapter_updates(d / "few_step.safetensors", 1.0, None),
                  ml.adapter_updates(d / "cfg.safetensors", 0.5, None)])
save_file({csf.rename(k): v.contiguous() for k, v in base.items()}, str(d / "base.safetensors"))
save_file({csf.rename(k): v.float().contiguous() for k, v in merged.items()}, str(d / "expected.safetensors"))
print("wrote", d)
