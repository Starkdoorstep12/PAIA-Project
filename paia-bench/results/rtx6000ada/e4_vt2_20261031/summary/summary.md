# Summary: e4_vt2_20261031

Cells: 576 total; clean 436, failed 140

Schema v2: 5 allocations per cell; spread of per-allocation medians (max - min) / median: median 0.25%, p90 1.77%, max 15.14%.

Clean cells flagged noisy (CV > 3%): 70. With the tail-insensitive robust CV (IQR/1.349/median): 20 above 3%, median 0.17%.

## E4 library FP8 / INT4 vs cuBLAS BF16

B0 = 891.71 GB/s. BF16 reference: E2 session(s) e2_vt2_20261031 (mean of medians). Theoretical speedup = stored bytes ratio (weights + metadata + x + y). Identity check, max |efficiency - BW ratio| over all rows: 3.33e-16.

### Per real shape, M=1, graph mode

| model | layer | impl | kernel | graph us | BF16 us | GB/s | %B0 | S measured | S theory | efficiency | eager S | isolated S | excess us | per-op us | per-byte us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | k_proj | FP8 pt (_scaled_mm) | ? | 10.58 | 11.74 | 396.9 | 44.5 | 1.11 | 2.00 | 55.5% | 0.53 | 0.52 | 5.87 | 5.70 | 0.18 |
| llama31_8b | k_proj | INT4 tinygemm | ? | 5.22 | 11.74 | 429.0 | 48.1 | 2.25 | 3.75 | 60.0% | 1.32 | 1.27 | 2.71 | 2.70 | 0.01 |
| llama31_8b | v_proj | FP8 pt (_scaled_mm) | ? | 10.59 | 11.75 | 396.6 | 44.5 | 1.11 | 2.00 | 55.5% | 0.53 | 0.53 | 5.88 | 5.70 | 0.18 |
| llama31_8b | v_proj | INT4 tinygemm | ? | 5.22 | 11.75 | 428.7 | 48.1 | 2.25 | 3.75 | 60.0% | 1.32 | 1.27 | 2.71 | 2.70 | 0.01 |
| llama31_8b | o_proj | FP8 pt (_scaled_mm) | ? | 20.93 | 40.22 | 802.3 | 90.0 | 1.92 | 2.00 | 96.1% | 1.88 | 1.06 | 2.10 | 1.39 | 0.71 |
| llama31_8b | o_proj | INT4 tinygemm | ? | 11.74 | 40.22 | 760.8 | 85.3 | 3.43 | 3.76 | 91.2% | 3.26 | 2.63 | 1.72 | 1.68 | 0.04 |
| llama31_8b | q_proj | FP8 pt (_scaled_mm) | ? | 20.92 | 40.23 | 802.6 | 90.0 | 1.92 | 2.00 | 96.2% | 1.88 | 1.05 | 2.09 | 1.38 | 0.71 |
| llama31_8b | q_proj | INT4 tinygemm | ? | 11.58 | 40.23 | 771.3 | 86.5 | 3.47 | 3.76 | 92.4% | 3.24 | 2.63 | 1.56 | 1.52 | 0.04 |
| llama31_8b | qkv_fused | FP8 pt (_scaled_mm) | ? | 30.52 | 58.54 | 825.0 | 92.5 | 1.92 | 2.00 | 95.9% | 1.87 | 1.19 | 2.28 | 1.22 | 1.06 |
| llama31_8b | qkv_fused | INT4 tinygemm | ? | 16.66 | 58.54 | 803.9 | 90.2 | 3.51 | 3.76 | 93.5% | 3.37 | 2.85 | 1.64 | 1.58 | 0.06 |
| llama31_8b | up_proj | FP8 pt (_scaled_mm) | ? | 70.32 | 133.96 | 835.5 | 93.7 | 1.90 | 2.00 | 95.3% | 1.88 | 1.47 | 4.43 | 1.95 | 2.48 |
| llama31_8b | up_proj | INT4 tinygemm | ? | 37.47 | 133.96 | 833.6 | 93.5 | 3.58 | 3.76 | 95.0% | 3.52 | 3.21 | 2.44 | 2.30 | 0.15 |
| llama31_8b | gate_proj | FP8 pt (_scaled_mm) | ? | 69.69 | 133.96 | 843.1 | 94.5 | 1.92 | 2.00 | 96.1% | 1.88 | 1.47 | 3.80 | 1.32 | 2.48 |
| llama31_8b | gate_proj | INT4 tinygemm | ? | 37.48 | 133.96 | 833.2 | 93.4 | 3.57 | 3.76 | 95.0% | 3.53 | 3.21 | 2.46 | 2.31 | 0.15 |
| llama31_8b | down_proj | FP8 pt (_scaled_mm) | ? | 71.82 | 134.71 | 817.9 | 91.7 | 1.88 | 2.00 | 93.8% | 1.89 | 1.44 | 5.95 | 3.46 | 2.48 |
| llama31_8b | down_proj | INT4 tinygemm | ? | 37.40 | 134.71 | 835.1 | 93.6 | 3.60 | 3.76 | 95.8% | 3.53 | 3.21 | 2.38 | 2.23 | 0.15 |
| llama31_8b | gate_up_fused | FP8 pt (_scaled_mm) | ? | 144.49 | 265.74 | 813.2 | 91.2 | 1.84 | 2.00 | 92.0% | 1.82 | 1.60 | 12.72 | 7.75 | 4.97 |
| llama31_8b | gate_up_fused | INT4 tinygemm | ? | 71.77 | 265.74 | 870.2 | 97.6 | 3.70 | 3.76 | 98.4% | 3.65 | 3.45 | 1.73 | 1.44 | 0.30 |
| llama31_8b | lm_head | FP8 pt (_scaled_mm) | ? | 614.03 | 1179.64 | 856.0 | 96.0 | 1.92 | 2.00 | 96.1% | 1.92 | 1.85 | 24.60 | 2.39 | 22.21 |
| llama31_8b | lm_head | INT4 tinygemm | ? | 316.29 | 1179.64 | 883.2 | 99.0 | 3.73 | 3.76 | 99.1% | 3.72 | 3.68 | 3.02 | 1.69 | 1.33 |
| qwen25_7b | v_proj | FP8 pt (_scaled_mm) | ? | 9.11 | 5.84 | 201.8 | 22.6 | 0.64 | 2.00 | 32.1% | 0.42 | 0.47 | 7.05 | 6.97 | 0.08 |
| qwen25_7b | v_proj | INT4 tinygemm | ? | 4.44 | 5.84 | 221.4 | 24.8 | 1.32 | 3.74 | 35.2% | 1.04 | 1.11 | 3.34 | 3.33 | 0.00 |
| qwen25_7b | k_proj | FP8 pt (_scaled_mm) | ? | 9.11 | 5.85 | 202.0 | 22.7 | 0.64 | 2.00 | 32.1% | 0.42 | 0.47 | 7.04 | 6.96 | 0.08 |
| qwen25_7b | k_proj | INT4 tinygemm | ? | 4.46 | 5.85 | 220.5 | 24.7 | 1.31 | 3.74 | 35.1% | 1.04 | 1.14 | 3.36 | 3.35 | 0.00 |
| qwen25_7b | q_proj | FP8 pt (_scaled_mm) | ? | 16.50 | 31.98 | 779.1 | 87.4 | 1.94 | 2.00 | 96.9% | 1.55 | 0.97 | 2.08 | 1.54 | 0.54 |
| qwen25_7b | q_proj | INT4 tinygemm | ? | 9.53 | 31.98 | 717.4 | 80.5 | 3.36 | 3.76 | 89.3% | 3.15 | 2.33 | 1.86 | 1.83 | 0.03 |
| qwen25_7b | o_proj | FP8 pt (_scaled_mm) | ? | 16.50 | 31.98 | 779.0 | 87.4 | 1.94 | 2.00 | 96.9% | 1.57 | 0.95 | 2.09 | 1.54 | 0.54 |
| qwen25_7b | o_proj | INT4 tinygemm | ? | 9.51 | 31.98 | 718.9 | 80.6 | 3.36 | 3.76 | 89.4% | 3.14 | 2.32 | 1.84 | 1.81 | 0.03 |
| qwen25_7b | qkv_fused | FP8 pt (_scaled_mm) | ? | 20.64 | 40.07 | 800.7 | 89.8 | 1.94 | 2.00 | 97.1% | 1.90 | 1.06 | 2.11 | 1.41 | 0.70 |
| qwen25_7b | qkv_fused | INT4 tinygemm | ? | 12.70 | 40.07 | 692.2 | 77.6 | 3.16 | 3.76 | 83.9% | 3.03 | 2.53 | 2.84 | 2.80 | 0.04 |
| qwen25_7b | gate_proj | FP8 pt (_scaled_mm) | ? | 79.30 | 154.41 | 856.7 | 96.1 | 1.95 | 2.00 | 97.4% | 1.93 | 1.53 | 3.11 | 0.24 | 2.87 |
| qwen25_7b | gate_proj | INT4 tinygemm | ? | 42.59 | 154.41 | 847.9 | 95.1 | 3.63 | 3.76 | 96.4% | 3.57 | 3.28 | 2.09 | 1.92 | 0.17 |
| qwen25_7b | down_proj | FP8 pt (_scaled_mm) | ? | 80.65 | 155.89 | 842.1 | 94.4 | 1.93 | 2.00 | 96.6% | 1.90 | 1.52 | 4.49 | 1.61 | 2.87 |
| qwen25_7b | down_proj | INT4 tinygemm | ? | 42.88 | 155.89 | 842.3 | 94.5 | 3.64 | 3.76 | 96.7% | 3.55 | 3.27 | 2.38 | 2.20 | 0.17 |
| qwen25_7b | up_proj | FP8 pt (_scaled_mm) | ? | 79.30 | 154.40 | 856.7 | 96.1 | 1.95 | 2.00 | 97.4% | 1.93 | 1.53 | 3.11 | 0.24 | 2.87 |
| qwen25_7b | up_proj | INT4 tinygemm | ? | 42.58 | 154.40 | 848.2 | 95.1 | 3.63 | 3.76 | 96.4% | 3.57 | 3.28 | 2.08 | 1.90 | 0.17 |
| qwen25_7b | gate_up_fused | FP8 pt (_scaled_mm) | ? | 157.19 | 306.29 | 864.4 | 96.9 | 1.95 | 2.00 | 97.5% | 1.94 | 1.71 | 4.82 | -0.92 | 5.74 |
| qwen25_7b | gate_up_fused | INT4 tinygemm | ? | 82.95 | 306.29 | 870.6 | 97.6 | 3.69 | 3.76 | 98.2% | 3.67 | 3.50 | 1.96 | 1.62 | 0.34 |
| qwen25_7b | lm_head | FP8 pt (_scaled_mm) | ? | 621.79 | 1223.81 | 877.0 | 98.3 | 1.97 | 2.00 | 98.4% | 1.97 | 1.90 | 10.27 | -12.78 | 23.05 |
| qwen25_7b | lm_head | INT4 tinygemm | ? | 328.00 | 1223.81 | 883.7 | 99.1 | 3.73 | 3.76 | 99.2% | 3.73 | 3.68 | 2.96 | 1.58 | 1.38 |

%B0 is also the efficiency against an ideal BF16 kernel at B0 (cuBLAS BF16 itself runs at about 70% of B0 on 13 of 20 shapes, so efficiency against cuBLAS can exceed 100%). excess = t - B / B0; per-byte = B (1/R_asym - 1/B0) with the asymptotic rate of the kernel dispatched for that shape (below; '-' when that kernel has fewer than 3 ops >= 64 MiB); per-op = excess - per-byte.

### Asymptotic streaming rate per implementation (graph, M=1, ops >= 64 MiB)

| impl | R_asym GB/s | CI95 | %B0 | intercept us | points | kernels |
|---|---|---|---|---|---|---|
| INT4 tinygemm (?) | 888.0 | 882.2 to 902.7 | 99.6 | 2.74 | 8 | ? |
| FP8 pt (_scaled_mm) (?) | 859.3 | 852.2 to 879.8 | 96.4 | -2.04 | 15 | ? |

### Per-kernel fits t = tau + B / R (M=1; informational, misfits are expected for tiled kernels)

| impl | kernel | mode | points | tau us | tau CI95 | R_inf GB/s | R_inf %B0 | B_half MiB | rms rel resid |
|---|---|---|---|---|---|---|---|---|---|
| INT4 tinygemm | ? | eager | 44 | 7.43 | 6.55 to 8.11 | 1067.9 | 119.8 | 7.571 | 15.9% misfit |
| INT4 tinygemm | ? | graph | 44 | 3.31 | 2.96 to 3.94 | 923.1 | 103.5 | 2.917 | 16.9% misfit |
| INT4 tinygemm | ? | isolated | 44 | 15.87 | 14.66 to 16.89 | 1033.2 | 115.9 | 15.637 | 12.0% misfit |
| FP8 pt (_scaled_mm) | ? | eager | 44 | 16.93 | 14.12 to 19.19 | 1136.8 | 127.5 | 18.351 | 21.8% misfit |
| FP8 pt (_scaled_mm) | ? | graph | 44 | 6.90 | 6.44 to 7.24 | 954.8 | 107.1 | 6.281 | 9.3% misfit |
| FP8 pt (_scaled_mm) | ? | isolated | 44 | 39.88 | 37.64 to 41.81 | 950.6 | 106.6 | 36.150 | 8.8% misfit |

### Per-token GEMV cost (graph, M=1; all layers + lm_head)

| model | layers | impl | ms/token | GiB/token | ideal ms at B0 | % of ideal | speedup vs BF16 | theory |
|---|---|---|---|---|---|---|---|---|
| llama31_8b | unfused | cuBLAS BF16 | 17.39 | 13.98 | 16.84 | 96.8 | 1.00 | 1.00 |
| llama31_8b | unfused | FP8 pt (_scaled_mm) | 9.41 | 6.99 | 8.42 | 89.5 | 1.85 | 2.00 |
| llama31_8b | unfused | INT4 tinygemm | 4.99 | 3.72 | 4.48 | 89.7 | 3.48 | 3.76 |
| llama31_8b | fused | cuBLAS BF16 | 17.15 | 13.98 | 16.84 | 98.2 | 1.00 | 1.00 |
| llama31_8b | fused | FP8 pt (_scaled_mm) | 9.18 | 6.99 | 8.42 | 91.7 | 1.87 | 2.00 |
| llama31_8b | fused | INT4 tinygemm | 4.72 | 3.72 | 4.48 | 94.9 | 3.64 | 3.76 |
| qwen25_7b | unfused | cuBLAS BF16 | 16.35 | 13.17 | 15.86 | 97.0 | 1.00 | 1.00 |
| qwen25_7b | unfused | FP8 pt (_scaled_mm) | 8.76 | 6.59 | 7.93 | 90.6 | 1.87 | 2.00 |
| qwen25_7b | unfused | INT4 tinygemm | 4.70 | 3.50 | 4.22 | 89.8 | 3.48 | 3.76 |
| qwen25_7b | fused | cuBLAS BF16 | 16.18 | 13.17 | 15.86 | 98.0 | 1.00 | 1.00 |
| qwen25_7b | fused | FP8 pt (_scaled_mm) | 8.32 | 6.59 | 7.93 | 95.3 | 1.94 | 2.00 |
| qwen25_7b | fused | INT4 tinygemm | 4.47 | 3.50 | 4.22 | 94.3 | 3.62 | 3.76 |

### M sweep (graph): t(M) / t(1)

| impl | model | layer | M=2 | M=4 | M=8 | M=16 | kernels M=1 / 16 |
|---|---|---|---|---|---|---|---|
| FP8 pt (_scaled_mm) | llama31_8b | down_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | gate_proj | 1.01 | 1.01 | 1.01 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | gate_up_fused | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | k_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | o_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | q_proj | 1.00 | 1.00 | 0.99 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | qkv_fused | 1.00 | 0.98 | 1.00 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | up_proj | 0.99 | 0.99 | 0.99 | 0.99 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | v_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | down_proj | 1.00 | 1.01 | 1.01 | 1.03 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | gate_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | gate_up_fused | 1.00 | 1.01 | 1.02 | 1.02 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | k_proj | 0.91 | 0.91 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | o_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | q_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | qkv_fused | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | up_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | v_proj | 0.91 | 0.91 | 1.00 | 1.01 | ? / ? |
| INT4 tinygemm | llama31_8b | down_proj | 1.01 | 1.08 | 1.41 | 2.87 | ? / ? |
| INT4 tinygemm | llama31_8b | gate_proj | 1.00 | 1.06 | 1.44 | 2.55 | ? / ? |
| INT4 tinygemm | llama31_8b | gate_up_fused | 1.01 | 1.15 | 1.57 | 2.60 | ? / ? |
| INT4 tinygemm | llama31_8b | k_proj | 1.06 | 1.07 | 1.18 | 1.63 | ? / ? |
| INT4 tinygemm | llama31_8b | lm_head | 1.01 | 1.24 | 1.60 | 2.72 | ? / ? |
| INT4 tinygemm | llama31_8b | o_proj | 1.00 | 1.01 | 1.19 | 2.20 | ? / ? |
| INT4 tinygemm | llama31_8b | q_proj | 1.02 | 1.03 | 1.17 | 2.25 | ? / ? |
| INT4 tinygemm | llama31_8b | qkv_fused | 1.02 | 1.04 | 1.29 | 2.45 | ? / ? |
| INT4 tinygemm | llama31_8b | up_proj | 1.00 | 1.05 | 1.45 | 2.55 | ? / ? |
| INT4 tinygemm | llama31_8b | v_proj | 1.06 | 1.08 | 1.17 | 1.64 | ? / ? |
| INT4 tinygemm | qwen25_7b | down_proj | 1.03 | 1.10 | 1.36 | 2.93 | ? / ? |
| INT4 tinygemm | qwen25_7b | gate_proj | 1.01 | 1.07 | 1.44 | 2.73 | ? / ? |
| INT4 tinygemm | qwen25_7b | gate_up_fused | 1.00 | 1.16 | 1.60 | 2.83 | ? / ? |
| INT4 tinygemm | qwen25_7b | k_proj | 1.06 | 1.11 | 1.22 | 1.64 | ? / ? |
| INT4 tinygemm | qwen25_7b | lm_head | 1.01 | 1.21 | 1.60 | 2.86 | ? / ? |
| INT4 tinygemm | qwen25_7b | o_proj | 1.02 | 1.04 | 1.17 | 2.14 | ? / ? |
| INT4 tinygemm | qwen25_7b | q_proj | 1.02 | 1.04 | 1.17 | 2.14 | ? / ? |
| INT4 tinygemm | qwen25_7b | qkv_fused | 1.01 | 1.03 | 1.15 | 2.14 | ? / ? |
| INT4 tinygemm | qwen25_7b | up_proj | 1.01 | 1.06 | 1.43 | 2.72 | ? / ? |
| INT4 tinygemm | qwen25_7b | v_proj | 1.07 | 1.11 | 1.21 | 1.65 | ? / ? |

## Canary

- reference 2026-11-01T04:57:37+05:30: 825.46 GB/s, CV 0.02%
- per-cell canary over clean cells: median 825.73 GB/s, CV 0.74%, range 776.97 to 830.37 (n=872)

## Telemetry (clean cells)

- SM clock median per cell: {'min': 1042.5, 'median': 2670.0, 'max': 2790}
- max temperature: 66 C
- clock-event reasons seen: ['gpu_idle', 'sw_power_cap']

## Plots

- [e4_bandwidth](e4_bandwidth.png)
- [e4_pct_b0](e4_pct_b0.png)

Files: `fits.json`, `cells.csv` (clean cells), `unclean.csv` (contaminated / failed / exhausted).
