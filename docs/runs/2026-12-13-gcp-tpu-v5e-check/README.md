# 2026-12-13: `longlive check --backend tpu` on a Cloud TPU v5e

Hardware: Google Cloud TPU v5e, `v5litepod-1` (one chip, TPU v5 lite),
zone us-south1-a, runtime `v2-alpha-tpuv5-lite` (Ubuntu 22.04, kernel
6.5.0-gcp, Python 3.10.12). The chip shows up as `/dev/vfio/vfio` (no
`/dev/accel*`). libtpu 0.0.21 from PyPI (`pip install libtpu`), PJRT C API
0.75, "TFRT TPU v5 lite, Built on Aug 15 2025". Rust 1.100.1. The VM ran
`startup.sh` (this folder; bucket and service account redacted): build,
both checks, upload the logs, delete itself.

| commit | mode | tolerance | result | worst | wall | exit |
|---|---|---|---|---|---|---|
| ce928db | bf16 | 3e-2 | 211 / 211 | 1.43e-2 | 5 m 15 s | **139 (segfault after the last check)** |
| ce928db | f32 (`LONGLIVE_TPU_F32=1`) | 2e-3 | 211 / 211 | 5.78e-4 | 6 m 04 s | 139 |
| e4b0ae4 | bf16 | 3e-2 | 211 / 211 | 1.43e-2 (tiny DiT, nvfp4-4o6) | 4 m 28 s | 0 |
| e4b0ae4 | f32 | 2e-3 | 211 / 211 | 5.78e-4 (tiny rollout d64 qk8+pv8) | 6 m 09 s | 0 |

The worst cases and their errors are the jaxlib-CPU bridge run's
(`2026-12-12-sandbox-tpu-jax-bridge`). The segfault at exit
(`segfault-before-fix_bf16.log`) came from teardown: `Tpu` dropped its
PJRT client before its cache of executables, buffers held by the model can
outlive the backend, and libtpu was `dlclose`d with its threads running.
e4b0ae4 makes buffers, executables and events hold an `Arc` of the client
and never unloads the plugin.

The wall times are the whole suite, mostly first-call compiles of ~1000
small programs plus the host-fallback ops; they are not a speed number.

Logs: `check_bf16.log`, `check_f32.log` (e4b0ae4).
