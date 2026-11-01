# Summary: e4_vt1_20261031

Cells: 576 total; clean 436, failed 140

Schema v2: 5 allocations per cell; spread of per-allocation medians (max - min) / median: median 0.23%, p90 1.83%, max 20.47%.

Clean cells flagged noisy (CV > 3%): 71. With the tail-insensitive robust CV (IQR/1.349/median): 18 above 3%, median 0.16%.

## E4 library FP8 / INT4 vs cuBLAS BF16

B0 = 891.70 GB/s. BF16 reference: E2 session(s) e2_vt1_20261031 (mean of medians). Theoretical speedup = stored bytes ratio (weights + metadata + x + y). Identity check, max |efficiency - BW ratio| over all rows: 2.22e-16.

### Per real shape, M=1, graph mode

| model | layer | impl | kernel | graph us | BF16 us | GB/s | %B0 | S measured | S theory | efficiency | eager S | isolated S | excess us | per-op us | per-byte us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | k_proj | FP8 pt (_scaled_mm) | ? | 10.61 | 11.65 | 395.9 | 44.4 | 1.10 | 2.00 | 54.9% | 0.51 | 0.48 | 5.90 | 5.72 | 0.18 |
| llama31_8b | k_proj | INT4 tinygemm | ? | 5.20 | 11.65 | 430.7 | 48.3 | 2.24 | 3.75 | 59.8% | 1.33 | 1.23 | 2.69 | 2.67 | 0.01 |
| llama31_8b | v_proj | FP8 pt (_scaled_mm) | ? | 10.61 | 11.80 | 396.1 | 44.4 | 1.11 | 2.00 | 55.6% | 0.51 | 0.50 | 5.89 | 5.72 | 0.18 |
| llama31_8b | v_proj | INT4 tinygemm | ? | 5.20 | 11.80 | 430.6 | 48.3 | 2.27 | 3.75 | 60.5% | 1.33 | 1.23 | 2.69 | 2.68 | 0.01 |
| llama31_8b | o_proj | FP8 pt (_scaled_mm) | ? | 20.90 | 40.24 | 803.5 | 90.1 | 1.93 | 2.00 | 96.3% | 1.89 | 1.02 | 2.07 | 1.36 | 0.71 |
| llama31_8b | o_proj | INT4 tinygemm | ? | 11.58 | 40.24 | 771.3 | 86.5 | 3.48 | 3.76 | 92.4% | 3.27 | 2.59 | 1.56 | 1.51 | 0.05 |
| llama31_8b | q_proj | FP8 pt (_scaled_mm) | ? | 20.65 | 40.27 | 812.9 | 91.2 | 1.95 | 2.00 | 97.5% | 1.89 | 1.02 | 1.83 | 1.11 | 0.71 |
| llama31_8b | q_proj | INT4 tinygemm | ? | 11.66 | 40.27 | 766.1 | 85.9 | 3.45 | 3.76 | 91.9% | 3.26 | 2.60 | 1.64 | 1.59 | 0.05 |
| llama31_8b | qkv_fused | FP8 pt (_scaled_mm) | ? | 30.57 | 58.53 | 823.8 | 92.4 | 1.91 | 2.00 | 95.8% | 1.86 | 1.15 | 2.33 | 1.26 | 1.07 |
| llama31_8b | qkv_fused | INT4 tinygemm | ? | 16.67 | 58.53 | 803.2 | 90.1 | 3.51 | 3.76 | 93.4% | 3.37 | 2.81 | 1.65 | 1.58 | 0.07 |
| llama31_8b | up_proj | FP8 pt (_scaled_mm) | ? | 69.47 | 133.96 | 845.7 | 94.8 | 1.93 | 2.00 | 96.4% | 1.88 | 1.44 | 3.59 | 1.09 | 2.49 |
| llama31_8b | up_proj | INT4 tinygemm | ? | 37.46 | 133.96 | 833.8 | 93.5 | 3.58 | 3.76 | 95.1% | 3.52 | 3.19 | 2.43 | 2.26 | 0.17 |
| llama31_8b | gate_proj | FP8 pt (_scaled_mm) | ? | 70.24 | 133.96 | 836.4 | 93.8 | 1.91 | 2.00 | 95.4% | 1.88 | 1.44 | 4.36 | 1.86 | 2.49 |
| llama31_8b | gate_proj | INT4 tinygemm | ? | 37.45 | 133.96 | 833.9 | 93.5 | 3.58 | 3.76 | 95.1% | 3.52 | 3.20 | 2.43 | 2.26 | 0.17 |
| llama31_8b | down_proj | FP8 pt (_scaled_mm) | ? | 71.86 | 134.70 | 817.4 | 91.7 | 1.87 | 2.00 | 93.7% | 1.89 | 1.43 | 5.98 | 3.49 | 2.49 |
| llama31_8b | down_proj | INT4 tinygemm | ? | 37.37 | 134.70 | 835.8 | 93.7 | 3.60 | 3.76 | 95.8% | 3.53 | 3.20 | 2.34 | 2.17 | 0.17 |
| llama31_8b | gate_up_fused | FP8 pt (_scaled_mm) | ? | 144.59 | 265.68 | 812.6 | 91.1 | 1.84 | 2.00 | 91.9% | 1.82 | 1.58 | 12.82 | 7.84 | 4.98 |
| llama31_8b | gate_up_fused | INT4 tinygemm | ? | 71.74 | 265.68 | 870.5 | 97.6 | 3.70 | 3.76 | 98.4% | 3.66 | 3.45 | 1.70 | 1.36 | 0.34 |
| llama31_8b | lm_head | FP8 pt (_scaled_mm) | ? | 613.38 | 1181.94 | 856.9 | 96.1 | 1.93 | 2.00 | 96.4% | 1.92 | 1.85 | 23.94 | 1.66 | 22.28 |
| llama31_8b | lm_head | INT4 tinygemm | ? | 316.47 | 1181.94 | 882.7 | 99.0 | 3.73 | 3.76 | 99.3% | 3.72 | 3.68 | 3.19 | 1.65 | 1.54 |
| qwen25_7b | v_proj | FP8 pt (_scaled_mm) | ? | 9.12 | 5.84 | 201.6 | 22.6 | 0.64 | 2.00 | 32.0% | 0.40 | 0.42 | 7.06 | 6.98 | 0.08 |
| qwen25_7b | v_proj | INT4 tinygemm | ? | 4.46 | 5.84 | 220.7 | 24.7 | 1.31 | 3.74 | 35.1% | 1.05 | 1.06 | 3.35 | 3.35 | 0.01 |
| qwen25_7b | k_proj | FP8 pt (_scaled_mm) | ? | 9.11 | 5.84 | 202.0 | 22.6 | 0.64 | 2.00 | 32.1% | 0.41 | 0.43 | 7.05 | 6.97 | 0.08 |
| qwen25_7b | k_proj | INT4 tinygemm | ? | 4.43 | 5.84 | 222.1 | 24.9 | 1.32 | 3.74 | 35.3% | 1.04 | 1.07 | 3.32 | 3.32 | 0.01 |
| qwen25_7b | o_proj | FP8 pt (_scaled_mm) | ? | 16.50 | 31.85 | 779.0 | 87.4 | 1.93 | 2.00 | 96.5% | 1.52 | 0.92 | 2.08 | 1.54 | 0.55 |
| qwen25_7b | o_proj | INT4 tinygemm | ? | 9.52 | 31.85 | 718.2 | 80.5 | 3.35 | 3.76 | 89.0% | 3.15 | 2.29 | 1.85 | 1.82 | 0.04 |
| qwen25_7b | q_proj | FP8 pt (_scaled_mm) | ? | 16.50 | 31.95 | 779.4 | 87.4 | 1.94 | 2.00 | 96.9% | 1.51 | 0.92 | 2.08 | 1.53 | 0.55 |
| qwen25_7b | q_proj | INT4 tinygemm | ? | 9.52 | 31.95 | 717.9 | 80.5 | 3.35 | 3.76 | 89.2% | 3.12 | 2.28 | 1.86 | 1.82 | 0.04 |
| qwen25_7b | qkv_fused | FP8 pt (_scaled_mm) | ? | 20.66 | 40.09 | 800.0 | 89.7 | 1.94 | 2.00 | 97.1% | 1.87 | 1.01 | 2.12 | 1.42 | 0.70 |
| qwen25_7b | qkv_fused | INT4 tinygemm | ? | 12.65 | 40.09 | 694.9 | 77.9 | 3.17 | 3.76 | 84.3% | 3.05 | 2.48 | 2.79 | 2.74 | 0.05 |
| qwen25_7b | gate_proj | FP8 pt (_scaled_mm) | ? | 79.39 | 154.41 | 855.8 | 96.0 | 1.95 | 2.00 | 97.3% | 1.93 | 1.51 | 3.20 | 0.32 | 2.88 |
| qwen25_7b | gate_proj | INT4 tinygemm | ? | 42.57 | 154.41 | 848.4 | 95.1 | 3.63 | 3.76 | 96.4% | 3.57 | 3.27 | 2.07 | 1.87 | 0.20 |
| qwen25_7b | down_proj | FP8 pt (_scaled_mm) | ? | 80.62 | 155.94 | 842.5 | 94.5 | 1.93 | 2.00 | 96.7% | 1.91 | 1.50 | 4.45 | 1.57 | 2.88 |
| qwen25_7b | down_proj | INT4 tinygemm | ? | 42.90 | 155.94 | 841.9 | 94.4 | 3.64 | 3.76 | 96.6% | 3.56 | 3.26 | 2.40 | 2.20 | 0.20 |
| qwen25_7b | up_proj | FP8 pt (_scaled_mm) | ? | 79.39 | 154.38 | 855.8 | 96.0 | 1.94 | 2.00 | 97.3% | 1.93 | 1.51 | 3.20 | 0.32 | 2.88 |
| qwen25_7b | up_proj | INT4 tinygemm | ? | 42.57 | 154.38 | 848.4 | 95.1 | 3.63 | 3.76 | 96.4% | 3.57 | 3.27 | 2.07 | 1.87 | 0.20 |
| qwen25_7b | gate_up_fused | FP8 pt (_scaled_mm) | ? | 157.20 | 306.28 | 864.3 | 96.9 | 1.95 | 2.00 | 97.4% | 1.94 | 1.69 | 4.82 | -0.94 | 5.76 |
| qwen25_7b | gate_up_fused | INT4 tinygemm | ? | 82.78 | 306.28 | 872.4 | 97.8 | 3.70 | 3.76 | 98.4% | 3.67 | 3.49 | 1.79 | 1.39 | 0.40 |
| qwen25_7b | lm_head | FP8 pt (_scaled_mm) | ? | 621.68 | 1223.71 | 877.2 | 98.4 | 1.97 | 2.00 | 98.4% | 1.97 | 1.90 | 10.14 | -12.98 | 23.12 |
| qwen25_7b | lm_head | INT4 tinygemm | ? | 328.14 | 1223.71 | 883.3 | 99.1 | 3.73 | 3.76 | 99.1% | 3.73 | 3.68 | 3.09 | 1.49 | 1.60 |

%B0 is also the efficiency against an ideal BF16 kernel at B0 (cuBLAS BF16 itself runs at about 70% of B0 on 13 of 20 shapes, so efficiency against cuBLAS can exceed 100%). excess = t - B / B0; per-byte = B (1/R_asym - 1/B0) with the asymptotic rate of the kernel dispatched for that shape (below; '-' when that kernel has fewer than 3 ops >= 64 MiB); per-op = excess - per-byte.

### Asymptotic streaming rate per implementation (graph, M=1, ops >= 64 MiB)

| impl | R_asym GB/s | CI95 | %B0 | intercept us | points | kernels |
|---|---|---|---|---|---|---|
| INT4 tinygemm (?) | 887.3 | 884.0 to 892.2 | 99.5 | 1.80 | 8 | ? |
| FP8 pt (_scaled_mm) (?) | 859.2 | 853.0 to 879.8 | 96.4 | -2.18 | 15 | ? |

### Per-kernel fits t = tau + B / R (M=1; informational, misfits are expected for tiled kernels)

| impl | kernel | mode | points | tau us | tau CI95 | R_inf GB/s | R_inf %B0 | B_half MiB | rms rel resid |
|---|---|---|---|---|---|---|---|---|---|
| INT4 tinygemm | ? | eager | 44 | 7.38 | 6.53 to 8.05 | 1066.4 | 119.6 | 7.509 | 15.7% misfit |
| INT4 tinygemm | ? | graph | 44 | 3.31 | 2.96 to 3.94 | 924.6 | 103.7 | 2.918 | 16.9% misfit |
| INT4 tinygemm | ? | isolated | 44 | 15.60 | 14.43 to 16.57 | 1030.5 | 115.6 | 15.331 | 11.8% misfit |
| FP8 pt (_scaled_mm) | ? | eager | 43 | 17.48 | 14.50 to 19.97 | 1141.5 | 128.0 | 19.028 | 22.3% misfit |
| FP8 pt (_scaled_mm) | ? | graph | 43 | 6.91 | 6.44 to 7.23 | 954.8 | 107.1 | 6.288 | 9.4% misfit |
| FP8 pt (_scaled_mm) | ? | isolated | 43 | 40.19 | 38.03 to 42.03 | 942.7 | 105.7 | 36.126 | 8.2% misfit |

### Per-token GEMV cost (graph, M=1; all layers + lm_head)

| model | layers | impl | ms/token | GiB/token | ideal ms at B0 | % of ideal | speedup vs BF16 | theory |
|---|---|---|---|---|---|---|---|---|
| llama31_8b | unfused | cuBLAS BF16 | 17.39 | 13.98 | 16.84 | 96.8 | 1.00 | 1.00 |
| llama31_8b | unfused | FP8 pt (_scaled_mm) | 9.39 | 6.99 | 8.42 | 89.7 | 1.85 | 2.00 |
| llama31_8b | unfused | INT4 tinygemm | 4.99 | 3.72 | 4.48 | 89.8 | 3.49 | 3.76 |
| llama31_8b | fused | cuBLAS BF16 | 17.15 | 13.98 | 16.84 | 98.2 | 1.00 | 1.00 |
| llama31_8b | fused | FP8 pt (_scaled_mm) | 9.19 | 6.99 | 8.42 | 91.7 | 1.87 | 2.00 |
| llama31_8b | fused | INT4 tinygemm | 4.71 | 3.72 | 4.48 | 95.0 | 3.64 | 3.76 |
| qwen25_7b | unfused | cuBLAS BF16 | 16.35 | 13.17 | 15.86 | 97.0 | 1.00 | 1.00 |
| qwen25_7b | unfused | FP8 pt (_scaled_mm) | 8.76 | 6.59 | 7.93 | 90.6 | 1.87 | 2.00 |
| qwen25_7b | unfused | INT4 tinygemm | 4.69 | 3.50 | 4.22 | 89.8 | 3.48 | 3.76 |
| qwen25_7b | fused | cuBLAS BF16 | 16.18 | 13.17 | 15.86 | 98.0 | 1.00 | 1.00 |
| qwen25_7b | fused | FP8 pt (_scaled_mm) | 8.32 | 6.59 | 7.93 | 95.3 | 1.94 | 2.00 |
| qwen25_7b | fused | INT4 tinygemm | 4.47 | 3.50 | 4.22 | 94.4 | 3.62 | 3.76 |

### M sweep (graph): t(M) / t(1)

| impl | model | layer | M=2 | M=4 | M=8 | M=16 | kernels M=1 / 16 |
|---|---|---|---|---|---|---|---|
| FP8 pt (_scaled_mm) | llama31_8b | down_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | gate_proj | 0.99 | 1.00 | 0.99 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | gate_up_fused | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | k_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | o_proj | 1.00 | 1.00 | 0.99 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | q_proj | 1.00 | 1.01 | 1.00 | 1.02 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | qkv_fused | 0.99 | 0.99 | 1.00 | 0.99 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | up_proj | 1.01 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | llama31_8b | v_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | down_proj | 1.00 | 1.01 | 1.01 | 1.02 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | gate_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | gate_up_fused | 1.00 | 1.01 | 1.01 | 1.02 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | k_proj | 0.91 | 0.91 | 1.01 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | o_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | q_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | qkv_fused | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | up_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 pt (_scaled_mm) | qwen25_7b | v_proj | 0.91 | 0.91 | 1.00 | 1.01 | ? / ? |
| INT4 tinygemm | llama31_8b | down_proj | 1.00 | 1.08 | 1.41 | 2.88 | ? / ? |
| INT4 tinygemm | llama31_8b | gate_proj | 1.00 | 1.05 | 1.46 | 2.54 | ? / ? |
| INT4 tinygemm | llama31_8b | gate_up_fused | 1.01 | 1.12 | 1.54 | 2.66 | ? / ? |
| INT4 tinygemm | llama31_8b | k_proj | 1.07 | 1.08 | 1.18 | 1.64 | ? / ? |
| INT4 tinygemm | llama31_8b | lm_head | 1.01 | 1.21 | 1.58 | 2.71 | ? / ? |
| INT4 tinygemm | llama31_8b | o_proj | 1.02 | 1.02 | 1.18 | 2.23 | ? / ? |
| INT4 tinygemm | llama31_8b | q_proj | 1.01 | 1.02 | 1.17 | 2.21 | ? / ? |
| INT4 tinygemm | llama31_8b | qkv_fused | 1.01 | 1.05 | 1.26 | 2.41 | ? / ? |
| INT4 tinygemm | llama31_8b | up_proj | 1.00 | 1.05 | 1.47 | 2.54 | ? / ? |
| INT4 tinygemm | llama31_8b | v_proj | 1.07 | 1.08 | 1.17 | 1.63 | ? / ? |
| INT4 tinygemm | qwen25_7b | down_proj | 1.02 | 1.11 | 1.34 | 2.92 | ? / ? |
| INT4 tinygemm | qwen25_7b | gate_proj | 1.01 | 1.06 | 1.45 | 2.72 | ? / ? |
| INT4 tinygemm | qwen25_7b | gate_up_fused | 1.00 | 1.23 | 1.50 | 2.84 | ? / ? |
| INT4 tinygemm | qwen25_7b | k_proj | 1.07 | 1.12 | 1.21 | 1.64 | ? / ? |
| INT4 tinygemm | qwen25_7b | lm_head | 1.00 | 1.21 | 1.57 | 2.86 | ? / ? |
| INT4 tinygemm | qwen25_7b | o_proj | 1.02 | 1.04 | 1.16 | 2.13 | ? / ? |
| INT4 tinygemm | qwen25_7b | q_proj | 1.02 | 1.04 | 1.15 | 2.13 | ? / ? |
| INT4 tinygemm | qwen25_7b | qkv_fused | 1.01 | 1.03 | 1.13 | 2.12 | ? / ? |
| INT4 tinygemm | qwen25_7b | up_proj | 1.01 | 1.05 | 1.48 | 2.70 | ? / ? |
| INT4 tinygemm | qwen25_7b | v_proj | 1.06 | 1.11 | 1.20 | 1.63 | ? / ? |

## Canary

- reference 2026-11-01T02:39:35+05:30: 825.48 GB/s, CV 0.02%
- per-cell canary over clean cells: median 825.69 GB/s, CV 0.72%, range 777.84 to 830.37 (n=872)

## Telemetry (clean cells)

- SM clock median per cell: {'min': 900.0, 'median': 2685.0, 'max': 2790}
- max temperature: 63 C
- clock-event reasons seen: ['gpu_idle', 'sw_power_cap']

## Plots

- [e4_bandwidth](e4_bandwidth.png)
- [e4_pct_b0](e4_pct_b0.png)

Files: `fits.json`, `cells.csv` (clean cells), `unclean.csv` (contaminated / failed / exhausted).
