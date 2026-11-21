# GB10 (DGX Spark) and RTX PRO 5000 Blackwell results, 2026-11-18 to 2026-11-21

Protocol: gated sessions (idle gate, canary, 2e-2 correctness gate, L2 rotation, CUDA graphs). Sessions are named in the results folders.

## GB10 (dgxspark_gb10, sm_121)
B0: 255.85 GB/s (e1_gb), 254.78 GB/s (e1_gb2); nominal 273 GB/s. % of ideal = bytes / (B0 x time).

| Per token (graph) | Llama-3.1-8B | Qwen2.5-7B |
|---|---|---|
| cuBLAS BF16 | 66.23 ms (88.6%) | 73.09 ms (75.6%) |
| ours BF16 | 59.29 ms (99.0%), 1.12x | 55.65 ms (99.3%), 1.31x |
| _scaled_mm FP8 per-tensor (W8A8) | 32.12 ms (91.4%) | 31.27 ms (88.4%) |
| ours FP8 W8A16 | 29.53 ms (99.5%) | 27.59 ms (100.3%) |
| tinygemm INT4 g128 | 16.35 ms (95.4%) | 15.37 ms (95.7%) |
| Marlin INT4 g128 | 16.00 ms (94.6%) | 15.11 ms (94.4%) |
| ours INT4 fused | 14.85 ms (101.9%) | 14.04 ms (101.7%) |

Ours INT4 vs Marlin: 1.08x on both models; per-shape 1.04x to 1.12x on the large shapes.
Small shapes are not at the ceiling (Qwen k_proj INT4 67% of B0, Llama 88%).
B0 (255.85 GB/s) is the best torch/Triton read and is a conservative ceiling: plain torch reads reach 246-256 GB/s, while our streaming kernels sustain 260-275 GB/s (INT4 gate_up 274-275 GB/s at rotations from 116 to 462 MiB; FP8 lm_head 262 GB/s), close to the 273 GB/s nominal. Percent of B0 above 100% therefore means B0 is conservative, not that the kernel beats DRAM; against the nominal 273 GB/s, ours INT4 is about 95% per token (Llama), ours FP8 93%, ours BF16 93%, Marlin 89%, tinygemm 89%, cuBLAS BF16 83%. Sensitivity (dev check): INT4 lm_head drops from 274.8 to 260.4 GB/s as the rotation grows from 2 to 8 copies (1.8 GiB reuse distance); INT4 gate_up and FP8/BF16 shapes move by 2% or less.
tinygemm baseline fairness (dev sweep, innerKTiles 2/4/8): the gated default (8) is on average 1.1% slower than the best setting (max 6.1%, k_proj).

Tuned vs untuned (mean of 2 passes each, graph, over all model cells): BF16 x1.021, FP8 x1.029 (per shape 0.4% to 3.9%).
Defaults were already near-optimal; tuning is not claimed as a contribution.

Repeatability, pass 1 vs pass 2 (per-shape medians): median |deviation| 0.6% to 1.5%, 95th percentile 1.5% to 5.8%, worst cell 15.4% (INT4). Pass 2 is about 1% faster on average.

Not available: vLLM CUTLASS FP8 fails with "Error Internal" on sm_121 (vLLM 0.11.0 aarch64 wheel, torch 2.8.0+cu129). Marlin and _scaled_mm full run fine.

## RTX PRO 5000 Blackwell (rtxpro5000, sm_120), partial
B0: 1240.3 GB/s. Sessions available: e1_vt1, s4_vt1 (INT4), e4_vt1 (partial; vLLM impls failed, vLLM not installed). No cuBLAS BF16 (e2), s1, s3, Marlin or CUTLASS on this platform, so no per-token comparison.
INT4 fused vs tinygemm, 13 shapes: median 1.21x, range 1.07x to 1.64x (one outlier 3.12x, tinygemm Qwen qkv_fused).
Large shapes 91% to 102% of B0; small shapes launch-bound (k_proj 40% and 18% of B0; o_proj 73% to 82%).
Nsight Compute (INT4, default variant): dram__throughput 90% (28672x4096), 64% (4096x4096); BF16 78% to 95%, FP8 78% to 95%. dram__bytes_read is n/a on this GPU.
Only BF16 was tuned on this platform; INT4 and FP8 ran at defaults.
