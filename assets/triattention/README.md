# TriAttention calibration statistics

`longlive-1.3b-calibration-81f.safetensors` is TriAttention's released
calibration of LongLive 1.0's generator (Wan2.1-T2V-1.3B), converted with
`scripts/convert_triattention_stats.py` from
`longlive/assets/calibration_stats_81f.pt` of
[WeianMao/triattention](https://github.com/WeianMao/triattention) at commit
`ee5e2f8` (2026-12-08), Apache-2.0 (the repository's licence; the file carries
no licence of its own). Mao et al., *TriAttention: Trigonometric Attention
for Efficient Long Video Generation*, arXiv 2604.04921.

SHA-256 `908781aee02c5cd3dbf7a3486e7813a9cb4d240ed2fdcefe0f3a81f5131f4b5a`
(277,264 bytes); the one `*.safetensors` checked in outside the test
fixtures, compiled into the binary (`TriStats::longlive_1_3b`).

Tensors (`[30 layers, 12 heads, 64 frequency pairs]` f32): `q_mean_real` /
`q_mean_imag` (the mean RoPE-inverted query per frequency pair, as a complex
number), `q_abs_mean` (the mean query magnitude per pair), and `token_count`
(`[30]` f64, the calibration's samples per layer, unused). The metadata is
the pickle's: 81-frame clips, 3-frame blocks, the LongLive interactive
checkpoint, denoising steps 1000 / 937 / 833 / 625.

Used by `longlive long --variant longlive --kv-compress
assets/triattention/longlive-1.3b-calibration-81f.safetensors` (and `serve
--kv-compress`). The stats are tied to the generator they were calibrated on:
`TriStats::check` refuses a model of another layer / head / head_dim count.
