# Summary: e4v_vt1_20261031

Cells: 710 total; clean 710

Schema v2: 5 allocations per cell; spread of per-allocation medians (max - min) / median: median 0.09%, p90 0.98%, max 160.67%.

Clean cells flagged noisy (CV > 3%): 69. With the tail-insensitive robust CV (IQR/1.349/median): 5 above 3%, median 0.06%.

## E4 library FP8 / INT4 vs cuBLAS BF16

B0 = 891.70 GB/s. BF16 reference: E2 session(s) e2_vt1_20261031 (mean of medians). Theoretical speedup = stored bytes ratio (weights + metadata + x + y). Identity check, max |efficiency - BW ratio| over all rows: 3.33e-16.

### Per real shape, M=1, graph mode

| model | layer | impl | kernel | graph us | BF16 us | GB/s | %B0 | S measured | S theory | efficiency | eager S | isolated S | excess us | per-op us | per-byte us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | v_proj | FP8 rw (CUTLASS) | ? | 7.72 | 11.80 | 544.6 | 61.1 | 1.53 | 2.00 | 76.5% | 0.71 | 0.74 | 3.00 | 2.99 | 0.01 |
| llama31_8b | v_proj | INT4 Marlin | ? | 13.10 | 11.80 | 165.9 | 18.6 | 0.90 | 3.87 | 23.3% | 0.52 | 0.58 | 10.66 | 10.60 | 0.06 |
| llama31_8b | v_proj | FP8 pt + act quant | ? | 19.34 | 11.80 | 217.4 | 24.4 | 0.61 | 2.00 | 30.5% | 0.28 | 0.35 | - | - | - |
| llama31_8b | v_proj | FP8 rw + act quant | ? | 9.64 | 11.80 | 436.4 | 48.9 | 1.22 | 2.00 | 61.3% | 0.41 | 0.53 | - | - | - |
| llama31_8b | k_proj | FP8 rw (CUTLASS) | ? | 7.72 | 11.65 | 544.7 | 61.1 | 1.51 | 2.00 | 75.6% | 0.70 | 0.76 | 3.00 | 2.99 | 0.01 |
| llama31_8b | k_proj | INT4 Marlin | ? | 13.12 | 11.65 | 165.6 | 18.6 | 0.89 | 3.87 | 23.0% | 0.52 | 0.58 | 10.69 | 10.63 | 0.06 |
| llama31_8b | k_proj | FP8 pt + act quant | ? | 19.33 | 11.65 | 217.5 | 24.4 | 0.60 | 2.00 | 30.2% | 0.28 | 0.34 | - | - | - |
| llama31_8b | k_proj | FP8 rw + act quant | ? | 9.64 | 11.65 | 436.4 | 48.9 | 1.21 | 2.00 | 60.5% | 0.41 | 0.52 | - | - | - |
| llama31_8b | q_proj | FP8 rw (CUTLASS) | ? | 21.50 | 40.27 | 781.5 | 87.6 | 1.87 | 2.00 | 93.7% | 1.84 | 1.27 | 2.66 | 2.61 | 0.04 |
| llama31_8b | q_proj | INT4 Marlin | ? | 13.68 | 40.27 | 633.5 | 71.0 | 2.94 | 3.87 | 76.0% | 2.07 | 1.54 | 3.96 | 3.74 | 0.22 |
| llama31_8b | q_proj | FP8 pt + act quant | ? | 29.85 | 40.27 | 562.7 | 63.1 | 1.35 | 2.00 | 67.5% | 0.98 | 0.72 | - | - | - |
| llama31_8b | q_proj | FP8 rw + act quant | ? | 22.96 | 40.27 | 732.2 | 82.1 | 1.75 | 2.00 | 87.8% | 1.33 | 0.97 | - | - | - |
| llama31_8b | qkv_fused | FP8 rw (CUTLASS) | ? | 31.03 | 58.53 | 812.4 | 91.1 | 1.89 | 2.00 | 94.4% | 1.86 | 1.39 | 2.76 | 2.69 | 0.07 |
| llama31_8b | qkv_fused | INT4 Marlin | ? | 17.53 | 58.53 | 741.3 | 83.1 | 3.34 | 3.87 | 86.2% | 2.98 | 1.88 | 2.96 | 2.62 | 0.33 |
| llama31_8b | qkv_fused | FP8 pt + act quant | ? | 39.43 | 58.53 | 638.7 | 71.6 | 1.48 | 2.00 | 74.2% | 1.43 | 0.86 | - | - | - |
| llama31_8b | qkv_fused | FP8 rw + act quant | ? | 32.81 | 58.53 | 768.3 | 86.2 | 1.78 | 2.00 | 89.3% | 1.73 | 1.12 | - | - | - |
| llama31_8b | o_proj | FP8 rw (CUTLASS) | ? | 21.51 | 40.24 | 781.4 | 87.6 | 1.87 | 2.00 | 93.7% | 1.85 | 1.27 | 2.66 | 2.61 | 0.04 |
| llama31_8b | o_proj | INT4 Marlin | ? | 13.68 | 40.24 | 633.6 | 71.1 | 2.94 | 3.87 | 75.9% | 2.08 | 1.53 | 3.96 | 3.74 | 0.22 |
| llama31_8b | o_proj | FP8 pt + act quant | ? | 29.84 | 40.24 | 562.8 | 63.1 | 1.35 | 2.00 | 67.5% | 0.98 | 0.72 | - | - | - |
| llama31_8b | o_proj | FP8 rw + act quant | ? | 23.30 | 40.24 | 721.3 | 80.9 | 1.73 | 2.00 | 86.5% | 1.34 | 0.97 | - | - | - |
| llama31_8b | gate_proj | FP8 rw (CUTLASS) | ? | 77.32 | 133.96 | 760.6 | 85.3 | 1.73 | 2.00 | 86.7% | 1.72 | 1.51 | 11.36 | 11.21 | 0.16 |
| llama31_8b | gate_proj | INT4 Marlin | ? | 36.75 | 133.96 | 824.9 | 92.5 | 3.65 | 3.88 | 94.1% | 3.61 | 2.56 | 2.75 | 1.98 | 0.78 |
| llama31_8b | gate_proj | FP8 pt + act quant | ? | 79.14 | 133.96 | 742.4 | 83.3 | 1.69 | 2.00 | 84.7% | 1.67 | 1.19 | - | - | - |
| llama31_8b | gate_proj | FP8 rw + act quant | ? | 79.07 | 133.96 | 743.8 | 83.4 | 1.69 | 2.00 | 84.8% | 1.67 | 1.33 | - | - | - |
| llama31_8b | down_proj | FP8 rw (CUTLASS) | ? | 73.14 | 134.70 | 803.3 | 90.1 | 1.84 | 2.00 | 92.1% | 1.83 | 1.58 | 7.25 | 7.09 | 0.16 |
| llama31_8b | down_proj | INT4 Marlin | ? | 38.06 | 134.70 | 796.5 | 89.3 | 3.54 | 3.88 | 91.3% | 3.50 | 2.52 | 4.06 | 3.29 | 0.78 |
| llama31_8b | down_proj | FP8 pt + act quant | ? | 91.71 | 134.70 | 640.7 | 71.9 | 1.47 | 2.00 | 73.5% | 1.48 | 1.19 | - | - | - |
| llama31_8b | down_proj | FP8 rw + act quant | ? | 77.16 | 134.70 | 761.8 | 85.4 | 1.75 | 2.00 | 87.3% | 1.72 | 1.39 | - | - | - |
| llama31_8b | up_proj | FP8 rw (CUTLASS) | ? | 77.35 | 133.96 | 760.3 | 85.3 | 1.73 | 2.00 | 86.7% | 1.72 | 1.50 | 11.40 | 11.25 | 0.16 |
| llama31_8b | up_proj | INT4 Marlin | ? | 36.76 | 133.96 | 824.7 | 92.5 | 3.64 | 3.88 | 94.0% | 3.60 | 2.57 | 2.76 | 1.98 | 0.78 |
| llama31_8b | up_proj | FP8 pt + act quant | ? | 79.16 | 133.96 | 742.3 | 83.2 | 1.69 | 2.00 | 84.6% | 1.67 | 1.20 | - | - | - |
| llama31_8b | up_proj | FP8 rw + act quant | ? | 79.06 | 133.96 | 743.9 | 83.4 | 1.69 | 2.00 | 84.8% | 1.67 | 1.33 | - | - | - |
| llama31_8b | gate_up_fused | FP8 rw (CUTLASS) | ? | 137.80 | 265.68 | 853.5 | 95.7 | 1.93 | 2.00 | 96.5% | 1.91 | 1.76 | 5.90 | 5.58 | 0.31 |
| llama31_8b | gate_up_fused | INT4 Marlin | ? | 70.95 | 265.68 | 854.4 | 95.8 | 3.74 | 3.88 | 96.6% | 3.72 | 3.05 | 2.97 | 1.42 | 1.55 |
| llama31_8b | gate_up_fused | FP8 pt + act quant | ? | 152.94 | 265.68 | 768.3 | 86.2 | 1.74 | 2.00 | 86.9% | 1.73 | 1.42 | - | - | - |
| llama31_8b | gate_up_fused | FP8 rw + act quant | ? | 139.58 | 265.68 | 842.7 | 94.5 | 1.90 | 2.00 | 95.3% | 1.88 | 1.63 | - | - | - |
| llama31_8b | lm_head | FP8 rw (CUTLASS) | ? | 597.16 | 1181.94 | 881.0 | 98.8 | 1.98 | 2.00 | 99.1% | 1.98 | 1.93 | 7.15 | 5.76 | 1.39 |
| llama31_8b | lm_head | INT4 Marlin | ? | 314.37 | 1181.94 | 862.5 | 96.7 | 3.76 | 3.88 | 97.0% | 3.75 | 3.57 | 10.29 | 3.34 | 6.95 |
| llama31_8b | lm_head | FP8 pt + act quant | xmma_sm89 | 620.28 | 1181.94 | 847.4 | 95.0 | 1.91 | 2.00 | 95.3% | 1.90 | 1.79 | - | - | - |
| llama31_8b | lm_head | FP8 rw + act quant | ? | 599.01 | 1181.94 | 878.3 | 98.5 | 1.97 | 2.00 | 98.8% | 1.97 | 1.90 | - | - | - |
| qwen25_7b | v_proj | FP8 rw (CUTLASS) | ? | 5.97 | 5.84 | 308.4 | 34.6 | 0.98 | 2.00 | 49.0% | 0.56 | 0.65 | 3.91 | 3.90 | 0.00 |
| qwen25_7b | v_proj | INT4 Marlin | ? | 18.11 | 5.84 | 52.7 | 5.9 | 0.32 | 3.85 | 8.4% | 0.41 | 0.45 | 17.04 | 17.02 | 0.02 |
| qwen25_7b | v_proj | FP8 pt + act quant | ? | 16.67 | 5.84 | 110.6 | 12.4 | 0.35 | 2.00 | 17.6% | 0.22 | 0.30 | - | - | - |
| qwen25_7b | v_proj | FP8 rw + act quant | ? | 7.73 | 5.84 | 238.6 | 26.8 | 0.76 | 1.99 | 37.9% | 0.32 | 0.45 | - | - | - |
| qwen25_7b | k_proj | FP8 rw (CUTLASS) | ? | 5.97 | 5.84 | 308.4 | 34.6 | 0.98 | 2.00 | 49.0% | 0.56 | 0.66 | 3.91 | 3.90 | 0.00 |
| qwen25_7b | k_proj | INT4 Marlin | ? | 18.11 | 5.84 | 52.7 | 5.9 | 0.32 | 3.85 | 8.4% | 0.41 | 0.46 | 17.04 | 17.01 | 0.02 |
| qwen25_7b | k_proj | FP8 pt + act quant | ? | 16.71 | 5.84 | 110.3 | 12.4 | 0.35 | 2.00 | 17.5% | 0.22 | 0.29 | - | - | - |
| qwen25_7b | k_proj | FP8 rw + act quant | ? | 7.73 | 5.84 | 238.6 | 26.8 | 0.76 | 1.99 | 37.9% | 0.32 | 0.46 | - | - | - |
| qwen25_7b | qkv_fused | FP8 rw (CUTLASS) | ? | 21.22 | 40.09 | 779.9 | 87.5 | 1.89 | 2.00 | 94.6% | 1.85 | 1.27 | 2.66 | 2.62 | 0.04 |
| qwen25_7b | qkv_fused | INT4 Marlin | ? | 13.28 | 40.09 | 642.6 | 72.1 | 3.02 | 3.87 | 78.0% | 2.06 | 1.54 | 3.71 | 3.49 | 0.22 |
| qwen25_7b | qkv_fused | FP8 pt + act quant | ? | 29.04 | 40.09 | 569.2 | 63.8 | 1.38 | 2.00 | 69.1% | 0.97 | 0.72 | - | - | - |
| qwen25_7b | qkv_fused | FP8 rw + act quant | ? | 22.99 | 40.09 | 719.9 | 80.7 | 1.74 | 2.00 | 87.3% | 1.34 | 0.97 | - | - | - |
| qwen25_7b | o_proj | FP8 rw (CUTLASS) | ? | 16.86 | 31.85 | 763.2 | 85.6 | 1.89 | 2.00 | 94.6% | 1.84 | 1.20 | 2.43 | 2.40 | 0.03 |
| qwen25_7b | o_proj | INT4 Marlin | ? | 11.82 | 31.85 | 561.7 | 63.0 | 2.70 | 3.87 | 69.6% | 1.66 | 1.34 | 4.37 | 4.20 | 0.17 |
| qwen25_7b | o_proj | FP8 pt + act quant | ? | 24.54 | 31.85 | 523.9 | 58.8 | 1.30 | 2.00 | 64.9% | 0.77 | 0.64 | - | - | - |
| qwen25_7b | o_proj | FP8 rw + act quant | ? | 18.52 | 31.85 | 695.2 | 78.0 | 1.72 | 2.00 | 86.2% | 1.07 | 0.88 | - | - | - |
| qwen25_7b | q_proj | FP8 rw (CUTLASS) | ? | 16.85 | 31.95 | 764.0 | 85.7 | 1.90 | 2.00 | 95.0% | 1.83 | 1.20 | 2.41 | 2.38 | 0.03 |
| qwen25_7b | q_proj | INT4 Marlin | ? | 11.80 | 31.95 | 562.4 | 63.1 | 2.71 | 3.87 | 69.9% | 1.63 | 1.33 | 4.36 | 4.19 | 0.17 |
| qwen25_7b | q_proj | FP8 pt + act quant | ? | 24.66 | 31.95 | 521.4 | 58.5 | 1.30 | 2.00 | 64.8% | 0.77 | 0.64 | - | - | - |
| qwen25_7b | q_proj | FP8 rw + act quant | ? | 18.48 | 31.95 | 696.6 | 78.1 | 1.73 | 2.00 | 86.6% | 1.06 | 0.88 | - | - | - |
| qwen25_7b | gate_proj | FP8 rw (CUTLASS) | ? | 82.17 | 154.41 | 827.7 | 92.8 | 1.88 | 2.00 | 94.1% | 1.87 | 1.63 | 5.90 | 5.72 | 0.18 |
| qwen25_7b | gate_proj | INT4 Marlin | ? | 42.14 | 154.41 | 831.9 | 93.3 | 3.66 | 3.88 | 94.6% | 3.63 | 2.67 | 2.83 | 1.93 | 0.90 |
| qwen25_7b | gate_proj | FP8 pt + act quant | ? | 87.60 | 154.41 | 775.6 | 87.0 | 1.76 | 2.00 | 88.2% | 1.74 | 1.27 | - | - | - |
| qwen25_7b | gate_proj | FP8 rw + act quant | ? | 82.92 | 154.41 | 820.3 | 92.0 | 1.86 | 2.00 | 93.2% | 1.82 | 1.43 | - | - | - |
| qwen25_7b | down_proj | FP8 rw (CUTLASS) | ? | 83.61 | 155.94 | 812.5 | 91.1 | 1.87 | 2.00 | 93.3% | 1.85 | 1.62 | 7.42 | 7.24 | 0.18 |
| qwen25_7b | down_proj | INT4 Marlin | ? | 43.67 | 155.94 | 802.7 | 90.0 | 3.57 | 3.88 | 92.2% | 3.54 | 2.62 | 4.36 | 3.46 | 0.90 |
| qwen25_7b | down_proj | FP8 pt + act quant | ? | 105.34 | 155.94 | 644.9 | 72.3 | 1.48 | 2.00 | 74.0% | 1.46 | 1.26 | - | - | - |
| qwen25_7b | down_proj | FP8 rw + act quant | ? | 88.38 | 155.94 | 768.9 | 86.2 | 1.76 | 2.00 | 88.3% | 1.75 | 1.45 | - | - | - |
| qwen25_7b | up_proj | FP8 rw (CUTLASS) | ? | 82.16 | 154.38 | 827.8 | 92.8 | 1.88 | 2.00 | 94.1% | 1.87 | 1.63 | 5.89 | 5.71 | 0.18 |
| qwen25_7b | up_proj | INT4 Marlin | ? | 42.13 | 154.38 | 832.0 | 93.3 | 3.66 | 3.88 | 94.6% | 3.63 | 2.67 | 2.82 | 1.92 | 0.90 |
| qwen25_7b | up_proj | FP8 pt + act quant | ? | 87.63 | 154.38 | 775.3 | 86.9 | 1.76 | 2.00 | 88.1% | 1.74 | 1.27 | - | - | - |
| qwen25_7b | up_proj | FP8 rw + act quant | ? | 83.92 | 154.38 | 810.5 | 90.9 | 1.84 | 2.00 | 92.1% | 1.82 | 1.45 | - | - | - |
| qwen25_7b | gate_up_fused | FP8 rw (CUTLASS) | ? | 158.37 | 306.28 | 858.9 | 96.3 | 1.93 | 2.00 | 96.8% | 1.93 | 1.79 | 5.83 | 5.47 | 0.36 |
| qwen25_7b | gate_up_fused | INT4 Marlin | ? | 81.93 | 306.28 | 855.7 | 96.0 | 3.74 | 3.88 | 96.5% | 3.72 | 3.12 | 3.31 | 1.52 | 1.80 |
| qwen25_7b | gate_up_fused | FP8 pt + act quant | xmma_sm89 | 165.73 | 306.28 | 819.8 | 91.9 | 1.85 | 2.00 | 92.4% | 1.84 | 1.52 | - | - | - |
| qwen25_7b | gate_up_fused | FP8 rw + act quant | ? | 160.14 | 306.28 | 849.4 | 95.3 | 1.91 | 2.00 | 95.8% | 1.90 | 1.67 | - | - | - |
| qwen25_7b | lm_head | FP8 rw (CUTLASS) | ? | 619.17 | 1223.71 | 881.7 | 98.9 | 1.98 | 2.00 | 99.0% | 1.98 | 1.94 | 6.95 | 5.51 | 1.44 |
| qwen25_7b | lm_head | INT4 Marlin | ? | 323.82 | 1223.71 | 868.8 | 97.4 | 3.78 | 3.88 | 97.5% | 3.78 | 3.60 | 8.32 | 1.11 | 7.21 |
| qwen25_7b | lm_head | FP8 pt + act quant | ? | 630.34 | 1223.71 | 865.1 | 97.0 | 1.94 | 2.00 | 97.1% | 1.94 | 1.83 | - | - | - |
| qwen25_7b | lm_head | FP8 rw + act quant | ? | 621.07 | 1223.71 | 879.0 | 98.6 | 1.97 | 2.00 | 98.7% | 1.97 | 1.90 | - | - | - |

%B0 is also the efficiency against an ideal BF16 kernel at B0 (cuBLAS BF16 itself runs at about 70% of B0 on 13 of 20 shapes, so efficiency against cuBLAS can exceed 100%). excess = t - B / B0; per-byte = B (1/R_asym - 1/B0) with the asymptotic rate of the kernel dispatched for that shape (below; '-' when that kernel has fewer than 3 ops >= 64 MiB); per-op = excess - per-byte.

### Asymptotic streaming rate per implementation (graph, M=1, ops >= 64 MiB)

| impl | R_asym GB/s | CI95 | %B0 | intercept us | points | kernels |
|---|---|---|---|---|---|---|
| INT4 Marlin (?) | 871.8 | 860.0 to 882.3 | 97.8 | 2.71 | 9 | ? |
| FP8 rw (CUTLASS) (?) | 889.6 | 848.8 to 892.4 | 99.8 | 6.63 | 15 | ? |

### Per-kernel fits t = tau + B / R (M=1; informational, misfits are expected for tiled kernels)

| impl | kernel | mode | points | tau us | tau CI95 | R_inf GB/s | R_inf %B0 | B_half MiB | rms rel resid |
|---|---|---|---|---|---|---|---|---|---|
| INT4 Marlin | ? | eager | 44 | 18.02 | 15.56 to 20.51 | 1269.3 | 142.3 | 21.811 | 25.4% misfit |
| INT4 Marlin | ? | graph | 44 | 10.74 | 8.63 to 13.14 | 1140.2 | 127.9 | 11.679 | 31.2% misfit |
| INT4 Marlin | ? | isolated | 44 | 33.91 | 30.33 to 37.90 | 1095.7 | 122.9 | 35.437 | 21.4% misfit |
| FP8 rw (CUTLASS) | ? | eager | 45 | 13.04 | 11.08 to 14.53 | 1065.4 | 119.5 | 13.253 | 19.3% misfit |
| FP8 rw (CUTLASS) | ? | graph | 45 | 5.02 | 4.28 to 5.91 | 915.5 | 102.7 | 4.379 | 20.3% misfit |
| FP8 rw (CUTLASS) | ? | isolated | 45 | 27.20 | 25.64 to 28.52 | 923.4 | 103.6 | 23.949 | 8.8% misfit |

### Activation quantization cost (full op minus GEMM only), M=1

| impl | mode | median us | min us | max us | shapes |
|---|---|---|---|---|---|
| FP8 rw + act quant | isolated | 12.59 | 12.35 | 13.70 | 20 |
| FP8 rw + act quant | eager | 4.86 | 2.21 | 13.08 | 20 |
| FP8 rw + act quant | graph | 1.77 | 0.75 | 4.76 | 20 |

### Per-token GEMV cost (graph, M=1; all layers + lm_head)

| model | layers | impl | ms/token | GiB/token | ideal ms at B0 | % of ideal | speedup vs BF16 | theory |
|---|---|---|---|---|---|---|---|---|
| llama31_8b | unfused | cuBLAS BF16 | 17.39 | 13.98 | 16.84 | 96.8 | 1.00 | 1.00 |
| llama31_8b | unfused | FP8 rw (CUTLASS) | 9.76 | 7.00 | 8.43 | 86.4 | 1.78 | 2.00 |
| llama31_8b | unfused | INT4 Marlin | 5.60 | 3.61 | 4.35 | 77.6 | 3.11 | 3.87 |
| llama31_8b | unfused | FP8 pt + act quant | 11.77 | 6.99 | 8.42 | 71.6 | 1.48 | 2.00 |
| llama31_8b | unfused | FP8 rw + act quant | 10.23 | 7.00 | 8.43 | 82.4 | 1.70 | 2.00 |
| llama31_8b | fused | cuBLAS BF16 | 17.15 | 13.98 | 16.84 | 98.2 | 1.00 | 1.00 |
| llama31_8b | fused | FP8 rw (CUTLASS) | 9.03 | 7.00 | 8.43 | 93.3 | 1.90 | 2.00 |
| llama31_8b | fused | INT4 Marlin | 4.80 | 3.61 | 4.34 | 90.5 | 3.57 | 3.88 |
| llama31_8b | fused | FP8 pt + act quant | 10.67 | 6.99 | 8.42 | 79.0 | 1.61 | 2.00 |
| llama31_8b | fused | FP8 rw + act quant | 9.33 | 7.00 | 8.43 | 90.3 | 1.84 | 2.00 |
| qwen25_7b | unfused | cuBLAS BF16 | 16.35 | 13.17 | 15.86 | 97.0 | 1.00 | 1.00 |
| qwen25_7b | unfused | FP8 rw (CUTLASS) | 8.84 | 6.59 | 7.94 | 89.8 | 1.85 | 2.00 |
| qwen25_7b | unfused | INT4 Marlin | 5.58 | 3.40 | 4.09 | 73.4 | 2.93 | 3.87 |
| qwen25_7b | unfused | FP8 pt + act quant | 10.80 | 6.59 | 7.94 | 73.5 | 1.51 | 2.00 |
| qwen25_7b | unfused | FP8 rw + act quant | 9.24 | 6.60 | 7.94 | 86.0 | 1.77 | 2.00 |
| qwen25_7b | fused | cuBLAS BF16 | 16.18 | 13.17 | 15.86 | 98.0 | 1.00 | 1.00 |
| qwen25_7b | fused | FP8 rw (CUTLASS) | 8.46 | 6.59 | 7.94 | 93.8 | 1.91 | 2.00 |
| qwen25_7b | fused | INT4 Marlin | 4.54 | 3.40 | 4.09 | 90.1 | 3.56 | 3.88 |
| qwen25_7b | fused | FP8 pt + act quant | 9.72 | 6.59 | 7.93 | 81.6 | 1.66 | 2.00 |
| qwen25_7b | fused | FP8 rw + act quant | 8.74 | 6.59 | 7.94 | 90.8 | 1.85 | 2.00 |

### M sweep (graph): t(M) / t(1)

| impl | model | layer | M=2 | M=4 | M=8 | M=16 | kernels M=1 / 16 |
|---|---|---|---|---|---|---|---|
| FP8 rw (CUTLASS) | llama31_8b | down_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | gate_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | gate_up_fused | 1.00 | 1.01 | 1.01 | 1.02 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | k_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | o_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | q_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | qkv_fused | 1.00 | 1.00 | 0.99 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | up_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | v_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | down_proj | 0.99 | 0.99 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | gate_proj | 1.00 | 0.99 | 1.01 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | gate_up_fused | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | k_proj | 1.00 | 1.00 | 1.01 | 1.03 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | o_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | q_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | qkv_fused | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | up_proj | 0.99 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | v_proj | 1.00 | 1.00 | 1.01 | 1.03 | ? / ? |
| INT4 Marlin | llama31_8b | down_proj | 1.00 | 1.00 | 1.01 | 1.04 | ? / ? |
| INT4 Marlin | llama31_8b | gate_proj | 1.00 | 1.00 | 1.00 | 1.02 | ? / ? |
| INT4 Marlin | llama31_8b | gate_up_fused | 1.00 | 0.99 | 0.99 | 1.02 | ? / ? |
| INT4 Marlin | llama31_8b | k_proj | 0.99 | 0.99 | 1.01 | 1.16 | ? / ? |
| INT4 Marlin | llama31_8b | lm_head | 1.00 | 1.01 | 1.02 | 1.04 | ? / ? |
| INT4 Marlin | llama31_8b | o_proj | 1.00 | 1.00 | 1.01 | 1.07 | ? / ? |
| INT4 Marlin | llama31_8b | q_proj | 1.00 | 1.00 | 1.01 | 1.06 | ? / ? |
| INT4 Marlin | llama31_8b | qkv_fused | 0.99 | 0.99 | 1.01 | 1.05 | ? / ? |
| INT4 Marlin | llama31_8b | up_proj | 1.00 | 1.00 | 1.00 | 1.02 | ? / ? |
| INT4 Marlin | llama31_8b | v_proj | 0.99 | 0.99 | 1.01 | 1.16 | ? / ? |
| INT4 Marlin | qwen25_7b | down_proj | 1.00 | 1.00 | 1.01 | 1.04 | ? / ? |
| INT4 Marlin | qwen25_7b | gate_proj | 1.00 | 1.00 | 1.00 | 1.02 | ? / ? |
| INT4 Marlin | qwen25_7b | gate_up_fused | 1.00 | 0.99 | 1.00 | 1.02 | ? / ? |
| INT4 Marlin | qwen25_7b | k_proj | 1.00 | 1.00 | 1.01 | 1.20 | ? / ? |
| INT4 Marlin | qwen25_7b | lm_head | 1.00 | 1.01 | 1.02 | 1.04 | ? / ? |
| INT4 Marlin | qwen25_7b | o_proj | 1.00 | 1.00 | 1.00 | 1.08 | ? / ? |
| INT4 Marlin | qwen25_7b | q_proj | 1.00 | 1.00 | 1.01 | 1.08 | ? / ? |
| INT4 Marlin | qwen25_7b | qkv_fused | 1.00 | 1.00 | 1.00 | 1.07 | ? / ? |
| INT4 Marlin | qwen25_7b | up_proj | 1.00 | 1.00 | 1.00 | 1.02 | ? / ? |
| INT4 Marlin | qwen25_7b | v_proj | 1.00 | 1.00 | 1.01 | 1.19 | ? / ? |
| FP8 pt + act quant | llama31_8b | down_proj | 1.00 | 1.01 | 1.01 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | gate_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | gate_up_fused | 1.00 | 1.01 | 1.01 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | k_proj | 1.01 | 1.01 | 1.02 | 1.02 | ? / ? |
| FP8 pt + act quant | llama31_8b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | xmma_sm89 / ? |
| FP8 pt + act quant | llama31_8b | o_proj | 1.00 | 1.01 | 1.01 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | q_proj | 1.00 | 1.01 | 1.01 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | qkv_fused | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | up_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | v_proj | 1.01 | 1.01 | 1.01 | 1.02 | ? / ? |
| FP8 pt + act quant | qwen25_7b | down_proj | 1.00 | 1.02 | 1.02 | 1.03 | ? / ? |
| FP8 pt + act quant | qwen25_7b | gate_proj | 1.00 | 1.00 | 1.01 | 1.01 | ? / ? |
| FP8 pt + act quant | qwen25_7b | gate_up_fused | 1.00 | 1.01 | 1.01 | 1.02 | xmma_sm89 / ? |
| FP8 pt + act quant | qwen25_7b | k_proj | 1.00 | 1.00 | 1.05 | 1.06 | ? / ? |
| FP8 pt + act quant | qwen25_7b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 pt + act quant | qwen25_7b | o_proj | 1.00 | 1.01 | 1.01 | 1.03 | ? / ? |
| FP8 pt + act quant | qwen25_7b | q_proj | 1.01 | 1.00 | 1.00 | 1.02 | ? / ? |
| FP8 pt + act quant | qwen25_7b | qkv_fused | 1.01 | 1.01 | 1.01 | 1.01 | ? / ? |
| FP8 pt + act quant | qwen25_7b | up_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt + act quant | qwen25_7b | v_proj | 1.00 | 1.00 | 1.06 | 1.06 | ? / ? |
| FP8 rw + act quant | llama31_8b | down_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | llama31_8b | gate_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | llama31_8b | gate_up_fused | 1.00 | 1.01 | 1.01 | 1.02 | ? / ? |
| FP8 rw + act quant | llama31_8b | k_proj | 0.99 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | llama31_8b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw + act quant | llama31_8b | o_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | llama31_8b | q_proj | 1.02 | 1.02 | 1.02 | 1.02 | ? / ? |
| FP8 rw + act quant | llama31_8b | qkv_fused | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw + act quant | llama31_8b | up_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | llama31_8b | v_proj | 0.99 | 0.99 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | qwen25_7b | down_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | qwen25_7b | gate_proj | 1.01 | 1.01 | 1.02 | 1.02 | ? / ? |
| FP8 rw + act quant | qwen25_7b | gate_up_fused | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw + act quant | qwen25_7b | k_proj | 1.00 | 1.01 | 1.01 | 1.02 | ? / ? |
| FP8 rw + act quant | qwen25_7b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw + act quant | qwen25_7b | o_proj | 1.00 | 1.00 | 1.00 | 1.02 | ? / ? |
| FP8 rw + act quant | qwen25_7b | q_proj | 1.00 | 1.01 | 1.00 | 1.02 | ? / ? |
| FP8 rw + act quant | qwen25_7b | qkv_fused | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw + act quant | qwen25_7b | up_proj | 1.00 | 0.99 | 1.01 | 1.01 | ? / ? |
| FP8 rw + act quant | qwen25_7b | v_proj | 1.00 | 1.01 | 1.01 | 1.02 | ? / ? |

## Canary

- reference 2026-11-01T08:28:55+05:30: 825.06 GB/s, CV 0.02%
- reference 2026-11-01T09:29:02+05:30: 825.38 GB/s, CV 0.02%, drift +0.04%
- per-cell canary over clean cells: median 825.45 GB/s, CV 0.58%, range 780.19 to 830.39 (n=1420)

## Telemetry (clean cells)

- SM clock median per cell: {'min': 2400, 'median': 2775.0, 'max': 2805.0}
- max temperature: 67 C
- clock-event reasons seen: ['sw_power_cap']

## Plots

- [e4_bandwidth](e4_bandwidth.png)
- [e4_pct_b0](e4_pct_b0.png)

Files: `fits.json`, `cells.csv` (clean cells), `unclean.csv` (contaminated / failed / exhausted).
