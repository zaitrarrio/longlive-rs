# 2026-12-12: TPU backend, `check` through the JAX bridge (agent sandbox, no TPU)

What ran: `cargo test --release -p longlive-tpu --test check` with
`LONGLIVE_TPU_BRIDGE_PYTHON` pointing at a venv with `jax[cpu]==0.12.1`
(jaxlib 0.12.1, Python 3.13.18). The `Tpu` backend emits the same StableHLO
programs it would hand to libtpu; `scripts/reference/jax_bridge.py` compiles
and runs them on jaxlib's CPU PJRT client in a child process. Host: the
agent sandbox (4 vCPUs, Intel Xeon @ 2.10 GHz). No TPU, no libtpu.

| mode | tolerance | result | worst case | programs compiled | wall |
|---|---|---|---|---|---|
| bf16 activations (default) | 3e-2 | 211 / 211 | 1.43e-2 (tiny DiT, 3 DMD steps, nvfp4-4o6) | 1045 in 66.2 s | 200 s |
| f32 + HIGHEST (`f32 activations`) | 2e-3 | 211 / 211 | 5.78e-4 (tiny causal rollout d64 qk8+pv8) | 1045 in 53.0 s | 200 s |

Ops that ran on the host through the CPU reference (counted in the profile
report at the end of each log): `attention_kv_qk8`, `attention_qk8`,
`kv4_load` / `kv4_store`, `kv_gather`, `kv_tri_scores`, the 8- / 4-bit
activation linears (MXFP8, NVFP4 W4A4), `vsa_attention`.

What this does not cover: the PJRT C API layer (`pjrt.rs`: plugin load,
client, compile options, buffer transfers, events) and libtpu's compiler.
Those run only with `LONGLIVE_PJRT_PLUGIN` set (the `pjrt_plugin` test) or
`--backend tpu` on a TPU VM. No speed number: the times above are a CPU
emulation in a sandbox.

Logs: `bridge_bf16.log`, `bridge_f32.log` (cargo's build lines removed).
