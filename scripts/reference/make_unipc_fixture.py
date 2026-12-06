"""Reference fixture for LongLive 2.0's sampler: `FlowUniPCMultistepScheduler`.

    pip install torch diffusers            (made with torch 2.15.0+cpu, diffusers 0.43.0)
    python3 scripts/reference/make_unipc_fixture.py \
        <LongLive>/LongLive2.0/wan_5b/utils/fm_solvers_unipc.py

The scheduler is the release's own file, loaded by path, driven exactly as
`pipeline/causal_diffusion_inference.py::_initialize_sample_scheduler` does:
`FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1,
use_dynamic_shifting=False)` then `set_timesteps(steps, shift=5)`, a fresh
scheduler per block. The "model" is a fixed list of random flow predictions
(one per step), so the fixture pins the update rule alone. A second case
clamps the first element to a fixed value before and after every step, as the I2V
block does (`_overwrite_i2v_context`).

Writes crates/longlive-model/tests/fixtures/unipc.safetensors: per case k,
`case{k}.meta` = [steps, shift, clamp, image], `.sigmas`, `.timesteps`,
`.x` (the start sample), `.flows` [steps, n] and `.samples` [steps, n] (the
sample after each step).
"""
import importlib.util
import pathlib
import sys

import torch
from safetensors.torch import save_file

root = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fm_solvers_unipc", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

torch.manual_seed(7)
N = 16
SHAPE = (1, 2, 8)  # [batch, channels, ...]: the scheduler's einsums need both
tensors = {}
k = 0
for steps, shift, clamp in [(4, 5.0, False), (4, 5.0, True), (6, 3.0, False), (2, 5.0, False), (8, 5.0, False)]:
    sch = mod.FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
    sch.set_timesteps(steps, device="cpu", shift=shift)
    x = torch.randn(SHAPE)
    x0 = x.clone()
    flows = [torch.randn(SHAPE) for _ in range(steps)]
    image = 0.25
    out = []
    for i, t in enumerate(sch.timesteps):
        if clamp:
            x[0, 0, 0] = image
        x = sch.step(flows[i], t, x, return_dict=False)[0]
        if clamp:
            x[0, 0, 0] = image
        out.append(x.flatten())
    tensors[f"case{k}.meta"] = torch.tensor([steps, shift, float(clamp), image])
    tensors[f"case{k}.sigmas"] = sch.sigmas.float()
    tensors[f"case{k}.timesteps"] = sch.timesteps.float()
    tensors[f"case{k}.x"] = x0.flatten()
    tensors[f"case{k}.flows"] = torch.stack([f.flatten() for f in flows])
    tensors[f"case{k}.samples"] = torch.stack(out)
    k += 1
dst = root / "crates/longlive-model/tests/fixtures/unipc.safetensors"
save_file({n: t.contiguous() for n, t in tensors.items()}, str(dst))
print("wrote", dst, k, "cases")
