# Summary: e2_vt2_20261031

Cells: 218 total; clean 218

Schema v2: 5 allocations per cell; spread of per-allocation medians (max - min) / median: median 0.06%, p90 0.73%, max 63.69%.

Clean cells flagged noisy (CV > 3%): 20. With the tail-insensitive robust CV (IQR/1.349/median): 1 above 3%, median 0.06%.

## E2 (B1) cuBLAS BF16 GEMV

B0 = 891.71 GB/s (from the E1 session). `%E1` compares with the cold E1 Triton read of the same byte size and mode (bandwidth on GB10 depends slightly on footprint).

### Per real shape, M=1

| model | layer | N x K | MiB | isolated us | eager us | graph us | graph GB/s | %B0 | %E1 same size | kernel (M=1) | model eff BF16 | model eff 4-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | v_proj | 1024 x 4096 | 8.0 | 23.65 | 12.35 | 11.75 | 714.9 | 80.2 | 90.7 |  | 80.2% | 50.3% |
| llama31_8b | k_proj | 1024 x 4096 | 8.0 | 23.81 | 12.35 | 11.74 | 715.4 | 80.2 | 90.8 |  | 80.2% | 50.3% |
| llama31_8b | o_proj | 4096 x 4096 | 32.0 | 52.32 | 40.79 | 40.22 | 834.6 | 93.6 | 97.0 |  | 94.2% | 80.2% |
| llama31_8b | q_proj | 4096 x 4096 | 32.0 | 52.29 | 40.80 | 40.23 | 834.6 | 93.6 | 97.0 |  | 94.2% | 80.2% |
| llama31_8b | qkv_fused | 6144 x 4096 | 48.0 | 70.66 | 59.10 | 58.54 | 860.1 | 96.5 | 98.9 |  | 96.0% | 85.8% |
| llama31_8b | gate_proj | 14336 x 4096 | 112.0 | 145.98 | 134.51 | 133.96 | 877.0 | 98.3 | 99.4 |  | 98.3% | 93.4% |
| llama31_8b | up_proj | 14336 x 4096 | 112.0 | 145.94 | 134.51 | 133.96 | 877.0 | 98.3 | 99.4 |  | 98.3% | 93.4% |
| llama31_8b | down_proj | 4096 x 14336 | 112.0 | 146.34 | 135.25 | 134.71 | 872.1 | 97.8 | 98.8 |  | 98.3% | 93.4% |
| llama31_8b | gate_up_fused | 28672 x 4096 | 224.0 | 277.79 | 266.24 | 265.74 | 884.1 | 99.1 | 99.7 |  | 99.1% | 96.6% |
| llama31_8b | lm_head | 128256 x 4096 | 1002.0 | 1195.78 | 1182.38 | 1179.64 | 890.9 | 99.9 | 100.0 |  | 99.8% | 99.2% |
| qwen25_7b | v_proj | 512 x 3584 | 3.5 | 21.07 | 9.82 | 5.84 | 629.4 | 70.6 | 92.9 |  | 63.9% | 30.8% |
| qwen25_7b | k_proj | 512 x 3584 | 3.5 | 21.50 | 9.75 | 5.85 | 628.5 | 70.5 | 92.7 |  | 63.9% | 30.8% |
| qwen25_7b | o_proj | 3584 x 3584 | 24.5 | 43.49 | 32.49 | 31.98 | 803.8 | 90.1 | 94.4 | gemvx/v6 | - | - |
| qwen25_7b | q_proj | 3584 x 3584 | 24.5 | 43.78 | 32.55 | 31.98 | 803.8 | 90.1 | 94.4 | gemvx/v6 | - | - |
| qwen25_7b | qkv_fused | 4608 x 3584 | 31.5 | 52.13 | 40.68 | 40.07 | 824.7 | 92.5 | 95.9 |  | 94.1% | 79.9% |
| qwen25_7b | gate_proj | 18944 x 3584 | 129.5 | 166.37 | 154.97 | 154.41 | 879.7 | 98.7 | 99.5 |  | 98.5% | 94.2% |
| qwen25_7b | up_proj | 18944 x 3584 | 129.5 | 166.14 | 154.96 | 154.40 | 879.8 | 98.7 | 99.5 |  | 98.5% | 94.2% |
| qwen25_7b | down_proj | 3584 x 18944 | 129.5 | 167.94 | 156.51 | 155.89 | 871.3 | 97.7 | 98.6 |  | 98.5% | 94.2% |
| qwen25_7b | gate_up_fused | 37888 x 3584 | 259.0 | 319.04 | 307.34 | 306.29 | 887.0 | 99.5 | 99.9 | gemvx/v7 | - | - |
| qwen25_7b | lm_head | 152064 x 3584 | 1039.5 | 1240.22 | 1226.89 | 1223.81 | 890.9 | 99.9 | 100.0 |  | 99.8% | 99.2% |

Model efficiency uses the graph-mode fit of the kernel cuBLAS dispatched for that shape (only fits with <= 5% residual): eff = B / (B + B_half), i.e. the tau-only loss relative to that kernel's own R_inf. 4-bit replaces weight bytes by a quarter, activations and output unchanged (no scale metadata). The per-byte loss of a kernel shows up in %B0, not here.

**Non-GEMV kernel at M=1:** llama31_8b/v_proj, llama31_8b/k_proj, llama31_8b/o_proj, llama31_8b/q_proj, llama31_8b/qkv_fused, llama31_8b/gate_proj, llama31_8b/up_proj, llama31_8b/down_proj, llama31_8b/gate_up_fused, llama31_8b/lm_head, qwen25_7b/v_proj, qwen25_7b/k_proj, qwen25_7b/qkv_fused, qwen25_7b/gate_proj, qwen25_7b/up_proj, qwen25_7b/down_proj, qwen25_7b/lm_head

### Fits t = tau + B / R (M=1)

| fit | tau us | tau CI95 | R_inf GB/s | B_half MiB | rms rel resid | Theil-Sen tau | Theil-Sen R |
|---|---|---|---|---|---|---|---|
| K14336/eager | 8.82 | 4.98 to 10.65 | 976.6 | 8.216 | 13.3% misfit | 5.26 | 898.6 |
| K14336/graph | 2.97 | 2.52 to 3.89 | 878.3 | 2.485 | 6.5% misfit | 3.75 | 892.7 |
| K14336/isolated | 20.49 | 17.38 to 22.54 | 941.2 | 18.388 | 7.9% misfit | 16.82 | 903.1 |
| K4096/eager | 7.50 | 5.48 to 8.70 | 1006.8 | 7.197 | 15.1% misfit | 2.83 | 904.6 |
| K4096/graph | 2.38 | 2.05 to 2.57 | 903.8 | 2.055 | 4.1% | 2.27 | 892.7 |
| K4096/isolated | 18.54 | 16.57 to 19.85 | 944.4 | 16.697 | 7.7% misfit | 14.46 | 907.6 |
| kernel:/eager | 6.45 | 4.92 to 7.77 | 951.3 | 5.847 | 12.6% misfit | 4.20 | 894.1 |
| kernel:/graph | 2.34 | 2.08 to 2.55 | 889.0 | 1.983 | 4.3% | 3.19 | 892.4 |
| kernel:/isolated | 17.66 | 16.20 to 19.03 | 922.9 | 15.548 | 6.7% misfit | 15.67 | 893.9 |
| pooled_M1/eager | 7.06 | 5.69 to 8.24 | 965.6 | 6.499 | 13.5% misfit | 3.06 | 896.2 |
| pooled_M1/graph | 2.44 | 2.20 to 2.71 | 890.9 | 2.077 | 5.8% misfit | 2.32 | 892.6 |
| pooled_M1/isolated | 18.28 | 16.91 to 19.55 | 932.2 | 16.253 | 7.5% misfit | 14.61 | 895.9 |

### Launch-cost split

| K | tau_graph | tau_eager | tau_isolated | eager - graph (exposed launch) | isolated - graph |
|---|---|---|---|---|---|
| K4096 | 2.38 | 7.50 | 18.54 | 5.11 | 16.15 |
| K14336 | 2.97 | 8.82 | 20.49 | 5.85 | 17.52 |
| pooled_M1 | 2.44 | 7.06 | 18.28 | 4.61 | 15.84 |

### M sweep (graph mode): t(M) / t(1) and dispatched kernel family

| model | layer | M=2 | M=4 | M=8 | M=16 | kernels at M=2 / 16 |
|---|---|---|---|---|---|---|
| llama31_8b | down_proj | 1.01 | 1.01 | 1.01 | 1.01 |  /  |
| llama31_8b | gate_proj | 1.02 | 1.02 | 1.02 | 1.03 |  /  |
| llama31_8b | gate_up_fused | 1.01 | 1.01 | 1.01 | 1.02 |  /  |
| llama31_8b | k_proj | 1.05 | 1.05 | 1.06 | 1.08 |  /  |
| llama31_8b | lm_head | 1.00 | 1.01 | 1.01 | 1.02 |  /  |
| llama31_8b | o_proj | 1.00 | 0.99 | 0.99 | 1.00 |  /  |
| llama31_8b | q_proj | 1.00 | 1.00 | 0.99 | 1.00 |  /  |
| llama31_8b | qkv_fused | 1.02 | 1.02 | 1.02 | 1.02 |  /  |
| llama31_8b | up_proj | 1.02 | 1.02 | 1.02 | 1.03 |  /  |
| llama31_8b | v_proj | 1.06 | 1.05 | 1.07 | 1.08 |  /  |
| qwen25_7b | down_proj | 1.01 | 1.02 | 1.02 | 1.02 |  /  |
| qwen25_7b | gate_proj | 1.01 | 1.01 | 1.01 | 1.02 |  /  |
| qwen25_7b | gate_up_fused | 1.01 | 1.01 | 1.01 | 1.02 |  /  |
| qwen25_7b | k_proj | 1.22 | 1.23 | 1.25 | 1.27 | splitK /  |
| qwen25_7b | lm_head | 1.00 | 1.01 | 1.02 | 1.02 |  /  |
| qwen25_7b | o_proj | 0.98 | 0.98 | 0.98 | 0.99 |  /  |
| qwen25_7b | q_proj | 0.98 | 0.98 | 0.98 | 0.99 |  /  |
| qwen25_7b | qkv_fused | 0.98 | 0.98 | 0.99 | 0.99 |  /  |
| qwen25_7b | up_proj | 1.01 | 1.01 | 1.01 | 1.02 |  /  |
| qwen25_7b | v_proj | 1.22 | 1.23 | 1.25 | 1.26 | splitK /  |

## Canary

- reference 2026-11-01T03:55:36+05:30: 825.52 GB/s, CV 0.02%
- per-cell canary over clean cells: median 825.81 GB/s, CV 0.76%, range 780.12 to 830.27 (n=436)

## Telemetry (clean cells)

- SM clock median per cell: {'min': 2505, 'median': 2715.0, 'max': 2790.0}
- max temperature: 63 C
- clock-event reasons seen: ['sw_power_cap']

## Plots

- [e2_bandwidth](e2_bandwidth.png)
- [e2_efficiency](e2_efficiency.png)
- [e2_msweep](e2_msweep.png)

Files: `fits.json`, `cells.csv` (clean cells), `unclean.csv` (contaminated / failed / exhausted).
