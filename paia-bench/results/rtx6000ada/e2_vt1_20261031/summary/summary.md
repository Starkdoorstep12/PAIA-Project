# Summary: e2_vt1_20261031

Cells: 218 total; clean 218

Schema v2: 5 allocations per cell; spread of per-allocation medians (max - min) / median: median 0.07%, p90 0.79%, max 178.21%.

Clean cells flagged noisy (CV > 3%): 19. With the tail-insensitive robust CV (IQR/1.349/median): 1 above 3%, median 0.06%.

## E2 (B1) cuBLAS BF16 GEMV

B0 = 891.70 GB/s (from the E1 session). `%E1` compares with the cold E1 Triton read of the same byte size and mode (bandwidth on GB10 depends slightly on footprint).

### Per real shape, M=1

| model | layer | N x K | MiB | isolated us | eager us | graph us | graph GB/s | %B0 | %E1 same size | kernel (M=1) | model eff BF16 | model eff 4-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | k_proj | 1024 x 4096 | 8.0 | 22.72 | 12.29 | 11.65 | 720.7 | 80.8 | 91.5 |  | 80.2% | 50.3% |
| llama31_8b | v_proj | 1024 x 4096 | 8.0 | 22.78 | 12.30 | 11.80 | 711.9 | 79.8 | 90.3 |  | 80.2% | 50.3% |
| llama31_8b | o_proj | 4096 x 4096 | 32.0 | 51.10 | 40.92 | 40.24 | 834.4 | 93.6 | 97.0 |  | 94.2% | 80.2% |
| llama31_8b | q_proj | 4096 x 4096 | 32.0 | 51.20 | 40.89 | 40.27 | 833.7 | 93.5 | 96.9 |  | 94.2% | 80.2% |
| llama31_8b | qkv_fused | 6144 x 4096 | 48.0 | 69.44 | 59.09 | 58.53 | 860.3 | 96.5 | 98.9 |  | 96.0% | 85.8% |
| llama31_8b | gate_proj | 14336 x 4096 | 112.0 | 144.74 | 134.54 | 133.96 | 876.9 | 98.3 | 99.4 |  | 98.3% | 93.4% |
| llama31_8b | down_proj | 4096 x 14336 | 112.0 | 145.31 | 135.32 | 134.70 | 872.2 | 97.8 | 98.8 |  | 98.3% | 93.4% |
| llama31_8b | up_proj | 14336 x 4096 | 112.0 | 144.70 | 134.48 | 133.96 | 876.9 | 98.3 | 99.4 |  | 98.3% | 93.4% |
| llama31_8b | gate_up_fused | 28672 x 4096 | 224.0 | 276.83 | 266.26 | 265.68 | 884.3 | 99.2 | 99.7 |  | 99.1% | 96.6% |
| llama31_8b | lm_head | 128256 x 4096 | 1002.0 | 1194.74 | 1182.41 | 1181.94 | 889.2 | 99.7 | 99.8 |  | 99.8% | 99.2% |
| qwen25_7b | k_proj | 512 x 3584 | 3.5 | 19.84 | 9.77 | 5.84 | 629.7 | 70.6 | 92.9 |  | 63.9% | 30.8% |
| qwen25_7b | v_proj | 512 x 3584 | 3.5 | 19.79 | 9.78 | 5.84 | 629.4 | 70.6 | 92.8 |  | 63.9% | 30.8% |
| qwen25_7b | o_proj | 3584 x 3584 | 24.5 | 42.69 | 32.52 | 31.85 | 807.0 | 90.5 | 94.8 | gemvx/v6 | - | - |
| qwen25_7b | q_proj | 3584 x 3584 | 24.5 | 42.69 | 32.25 | 31.95 | 804.5 | 90.2 | 94.5 | gemvx/v6 | - | - |
| qwen25_7b | qkv_fused | 4608 x 3584 | 31.5 | 50.91 | 40.71 | 40.09 | 824.3 | 92.4 | 95.9 |  | 94.1% | 79.9% |
| qwen25_7b | gate_proj | 18944 x 3584 | 129.5 | 165.15 | 155.00 | 154.41 | 879.7 | 98.7 | 99.5 |  | 98.5% | 94.2% |
| qwen25_7b | down_proj | 3584 x 18944 | 129.5 | 166.78 | 156.67 | 155.94 | 871.1 | 97.7 | 98.6 |  | 98.5% | 94.2% |
| qwen25_7b | up_proj | 18944 x 3584 | 129.5 | 165.20 | 154.98 | 154.38 | 879.9 | 98.7 | 99.6 |  | 98.5% | 94.2% |
| qwen25_7b | gate_up_fused | 37888 x 3584 | 259.0 | 317.73 | 307.31 | 306.28 | 887.0 | 99.5 | 99.9 |  | 99.2% | 97.0% |
| qwen25_7b | lm_head | 152064 x 3584 | 1039.5 | 1239.68 | 1227.00 | 1223.71 | 891.0 | 99.9 | 100.0 |  | 99.8% | 99.2% |

Model efficiency uses the graph-mode fit of the kernel cuBLAS dispatched for that shape (only fits with <= 5% residual): eff = B / (B + B_half), i.e. the tau-only loss relative to that kernel's own R_inf. 4-bit replaces weight bytes by a quarter, activations and output unchanged (no scale metadata). The per-byte loss of a kernel shows up in %B0, not here.

**Non-GEMV kernel at M=1:** llama31_8b/k_proj, llama31_8b/v_proj, llama31_8b/o_proj, llama31_8b/q_proj, llama31_8b/qkv_fused, llama31_8b/gate_proj, llama31_8b/down_proj, llama31_8b/up_proj, llama31_8b/gate_up_fused, llama31_8b/lm_head, qwen25_7b/k_proj, qwen25_7b/v_proj, qwen25_7b/qkv_fused, qwen25_7b/gate_proj, qwen25_7b/down_proj, qwen25_7b/up_proj, qwen25_7b/gate_up_fused, qwen25_7b/lm_head

### Fits t = tau + B / R (M=1)

| fit | tau us | tau CI95 | R_inf GB/s | B_half MiB | rms rel resid | Theil-Sen tau | Theil-Sen R |
|---|---|---|---|---|---|---|---|
| K14336/eager | 8.82 | 5.10 to 10.58 | 976.1 | 8.211 | 12.9% misfit | 5.20 | 899.2 |
| K14336/graph | 2.97 | 2.53 to 3.89 | 878.7 | 2.488 | 6.5% misfit | 3.69 | 892.8 |
| K14336/isolated | 19.44 | 16.65 to 21.34 | 941.9 | 17.463 | 7.8% misfit | 15.78 | 902.0 |
| K4096/eager | 7.49 | 5.50 to 8.71 | 1006.2 | 7.187 | 15.0% misfit | 2.82 | 904.3 |
| K4096/graph | 2.38 | 2.04 to 2.57 | 904.1 | 2.053 | 4.2% | 2.24 | 892.6 |
| K4096/isolated | 17.15 | 15.22 to 18.43 | 944.8 | 15.454 | 7.9% misfit | 13.23 | 905.6 |
| kernel:/eager | 6.49 | 4.93 to 7.90 | 958.8 | 5.933 | 12.9% misfit | 2.81 | 896.2 |
| kernel:/graph | 2.34 | 2.07 to 2.55 | 890.0 | 1.983 | 4.3% | 2.08 | 892.2 |
| kernel:/isolated | 16.46 | 15.02 to 17.82 | 924.2 | 14.509 | 7.0% misfit | 14.53 | 894.7 |
| kernel:gemvx/v6/eager | 3.55 | -7.12 to 3.70 | 891.4 | 3.019 | 0.3% | 3.42 | 891.4 |
| pooled_M1/eager | 7.05 | 5.69 to 8.22 | 965.4 | 6.488 | 13.5% misfit | 3.14 | 896.2 |
| pooled_M1/graph | 2.44 | 2.20 to 2.71 | 891.1 | 2.075 | 5.9% misfit | 2.31 | 892.4 |
| pooled_M1/isolated | 17.02 | 15.70 to 18.27 | 931.6 | 15.123 | 7.7% misfit | 13.35 | 895.7 |

### Launch-cost split

| K | tau_graph | tau_eager | tau_isolated | eager - graph (exposed launch) | isolated - graph |
|---|---|---|---|---|---|
| K4096 | 2.38 | 7.49 | 17.15 | 5.11 | 14.77 |
| K14336 | 2.97 | 8.82 | 19.44 | 5.85 | 16.47 |
| pooled_M1 | 2.44 | 7.05 | 17.02 | 4.61 | 14.58 |

### M sweep (graph mode): t(M) / t(1) and dispatched kernel family

| model | layer | M=2 | M=4 | M=8 | M=16 | kernels at M=2 / 16 |
|---|---|---|---|---|---|---|
| llama31_8b | down_proj | 1.01 | 1.00 | 1.01 | 1.01 |  /  |
| llama31_8b | gate_proj | 1.01 | 1.02 | 1.02 | 1.03 |  /  |
| llama31_8b | gate_up_fused | 1.01 | 1.01 | 1.01 | 1.02 |  /  |
| llama31_8b | k_proj | 1.05 | 1.06 | 1.07 | 1.09 |  / cutlass_sm80+splitK |
| llama31_8b | lm_head | 1.00 | 1.01 | 1.01 | 1.02 |  / cutlass_sm80 |
| llama31_8b | o_proj | 1.00 | 1.01 | 1.01 | 1.01 |  /  |
| llama31_8b | q_proj | 1.00 | 1.00 | 1.01 | 1.02 |  /  |
| llama31_8b | qkv_fused | 1.01 | 1.01 | 1.01 | 1.02 |  /  |
| llama31_8b | up_proj | 1.02 | 1.02 | 1.02 | 1.03 |  /  |
| llama31_8b | v_proj | 1.04 | 1.04 | 1.05 | 1.07 |  /  |
| qwen25_7b | down_proj | 1.01 | 1.02 | 1.02 | 1.03 |  /  |
| qwen25_7b | gate_proj | 1.01 | 1.01 | 1.01 | 1.02 |  /  |
| qwen25_7b | gate_up_fused | 1.01 | 1.01 | 1.01 | 1.02 |  /  |
| qwen25_7b | k_proj | 1.22 | 1.23 | 1.25 | 1.27 |  /  |
| qwen25_7b | lm_head | 1.01 | 1.01 | 1.02 | 1.02 |  /  |
| qwen25_7b | o_proj | 0.99 | 0.99 | 0.99 | 1.00 |  /  |
| qwen25_7b | q_proj | 0.98 | 0.98 | 0.99 | 0.99 |  /  |
| qwen25_7b | qkv_fused | 0.98 | 0.98 | 0.99 | 0.99 |  /  |
| qwen25_7b | up_proj | 1.01 | 1.01 | 1.01 | 1.02 |  /  |
| qwen25_7b | v_proj | 1.23 | 1.23 | 1.25 | 1.25 |  /  |

## Canary

- reference 2026-10-31T23:49:39+05:30: 825.22 GB/s, CV 0.03%
- reference 2026-11-01T01:15:41+05:30: 825.28 GB/s, CV 0.02%, drift +0.01%
- per-cell canary over clean cells: median 825.58 GB/s, CV 0.46%, range 780.64 to 830.31 (n=436)

## Telemetry (clean cells)

- SM clock median per cell: {'min': 2505, 'median': 2730.0, 'max': 2805.0}
- max temperature: 64 C
- clock-event reasons seen: ['gpu_idle', 'sw_power_cap']

## Plots

- [e2_bandwidth](e2_bandwidth.png)
- [e2_efficiency](e2_efficiency.png)
- [e2_msweep](e2_msweep.png)

Files: `fits.json`, `cells.csv` (clean cells), `unclean.csv` (contaminated / failed / exhausted).
