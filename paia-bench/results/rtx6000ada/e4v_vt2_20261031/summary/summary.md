# Summary: e4v_vt2_20261031

Cells: 710 total; clean 710

Schema v2: 5 allocations per cell; spread of per-allocation medians (max - min) / median: median 0.12%, p90 1.13%, max 47.26%.

Clean cells flagged noisy (CV > 3%): 67. With the tail-insensitive robust CV (IQR/1.349/median): 3 above 3%, median 0.07%.

## E4 library FP8 / INT4 vs cuBLAS BF16

B0 = 891.71 GB/s. BF16 reference: E2 session(s) e2_vt2_20261031 (mean of medians). Theoretical speedup = stored bytes ratio (weights + metadata + x + y). Identity check, max |efficiency - BW ratio| over all rows: 3.33e-16.

### Per real shape, M=1, graph mode

| model | layer | impl | kernel | graph us | BF16 us | GB/s | %B0 | S measured | S theory | efficiency | eager S | isolated S | excess us | per-op us | per-byte us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31_8b | v_proj | FP8 rw (CUTLASS) | ? | 7.74 | 11.75 | 543.3 | 60.9 | 1.52 | 2.00 | 76.0% | 0.71 | 0.80 | 3.02 | 3.01 | 0.01 |
| llama31_8b | v_proj | INT4 Marlin | ? | 12.92 | 11.75 | 168.2 | 18.9 | 0.91 | 3.87 | 23.5% | 0.51 | 0.59 | 10.48 | 10.42 | 0.05 |
| llama31_8b | v_proj | FP8 pt + act quant | ? | 19.33 | 11.75 | 217.5 | 24.4 | 0.61 | 2.00 | 30.4% | 0.29 | 0.36 | - | - | - |
| llama31_8b | v_proj | FP8 rw + act quant | ? | 9.59 | 11.75 | 439.0 | 49.2 | 1.23 | 2.00 | 61.4% | 0.41 | 0.55 | - | - | - |
| llama31_8b | k_proj | FP8 rw (CUTLASS) | ? | 7.74 | 11.74 | 543.3 | 60.9 | 1.52 | 2.00 | 75.9% | 0.71 | 0.80 | 3.02 | 3.01 | 0.01 |
| llama31_8b | k_proj | INT4 Marlin | ? | 12.91 | 11.74 | 168.3 | 18.9 | 0.91 | 3.87 | 23.5% | 0.51 | 0.60 | 10.48 | 10.42 | 0.05 |
| llama31_8b | k_proj | FP8 pt + act quant | ? | 19.33 | 11.74 | 217.5 | 24.4 | 0.61 | 2.00 | 30.4% | 0.29 | 0.36 | - | - | - |
| llama31_8b | k_proj | FP8 rw + act quant | ? | 9.64 | 11.74 | 436.4 | 48.9 | 1.22 | 2.00 | 61.0% | 0.42 | 0.55 | - | - | - |
| llama31_8b | q_proj | FP8 rw (CUTLASS) | ? | 21.53 | 40.23 | 780.8 | 87.6 | 1.87 | 2.00 | 93.6% | 1.84 | 1.31 | 2.68 | 2.63 | 0.05 |
| llama31_8b | q_proj | INT4 Marlin | ? | 13.65 | 40.23 | 634.8 | 71.2 | 2.95 | 3.87 | 76.1% | 2.02 | 1.54 | 3.93 | 3.72 | 0.21 |
| llama31_8b | q_proj | FP8 pt + act quant | ? | 29.82 | 40.23 | 563.1 | 63.2 | 1.35 | 2.00 | 67.5% | 0.99 | 0.74 | - | - | - |
| llama31_8b | q_proj | FP8 rw + act quant | ? | 23.32 | 40.23 | 721.0 | 80.9 | 1.73 | 2.00 | 86.4% | 1.35 | 0.99 | - | - | - |
| llama31_8b | qkv_fused | FP8 rw (CUTLASS) | ? | 30.89 | 58.54 | 816.0 | 91.5 | 1.90 | 2.00 | 94.9% | 1.86 | 1.43 | 2.62 | 2.55 | 0.08 |
| llama31_8b | qkv_fused | INT4 Marlin | ? | 17.46 | 58.54 | 744.5 | 83.5 | 3.35 | 3.87 | 86.6% | 2.96 | 1.87 | 2.88 | 2.56 | 0.32 |
| llama31_8b | qkv_fused | FP8 pt + act quant | ? | 39.61 | 58.54 | 635.9 | 71.3 | 1.48 | 2.00 | 73.9% | 1.44 | 0.87 | - | - | - |
| llama31_8b | qkv_fused | FP8 rw + act quant | ? | 32.84 | 58.54 | 767.6 | 86.1 | 1.78 | 2.00 | 89.2% | 1.73 | 1.14 | - | - | - |
| llama31_8b | o_proj | FP8 rw (CUTLASS) | ? | 21.52 | 40.22 | 780.8 | 87.6 | 1.87 | 2.00 | 93.6% | 1.84 | 1.31 | 2.68 | 2.62 | 0.05 |
| llama31_8b | o_proj | INT4 Marlin | ? | 13.65 | 40.22 | 634.9 | 71.2 | 2.95 | 3.87 | 76.1% | 2.03 | 1.52 | 3.93 | 3.72 | 0.21 |
| llama31_8b | o_proj | FP8 pt + act quant | ? | 29.82 | 40.22 | 563.3 | 63.2 | 1.35 | 2.00 | 67.5% | 0.99 | 0.74 | - | - | - |
| llama31_8b | o_proj | FP8 rw + act quant | ? | 23.32 | 40.22 | 720.8 | 80.8 | 1.72 | 2.00 | 86.4% | 1.35 | 0.99 | - | - | - |
| llama31_8b | down_proj | FP8 rw (CUTLASS) | ? | 73.39 | 134.71 | 800.7 | 89.8 | 1.84 | 2.00 | 91.8% | 1.82 | 1.59 | 7.49 | 7.31 | 0.18 |
| llama31_8b | down_proj | INT4 Marlin | ? | 38.16 | 134.71 | 794.4 | 89.1 | 3.53 | 3.88 | 91.1% | 3.50 | 2.50 | 4.17 | 3.42 | 0.75 |
| llama31_8b | down_proj | FP8 pt + act quant | ? | 91.72 | 134.71 | 640.6 | 71.8 | 1.47 | 2.00 | 73.5% | 1.48 | 1.20 | - | - | - |
| llama31_8b | down_proj | FP8 rw + act quant | ? | 77.33 | 134.71 | 760.0 | 85.2 | 1.74 | 2.00 | 87.1% | 1.72 | 1.39 | - | - | - |
| llama31_8b | up_proj | FP8 rw (CUTLASS) | ? | 77.41 | 133.96 | 759.7 | 85.2 | 1.73 | 2.00 | 86.6% | 1.72 | 1.52 | 11.46 | 11.28 | 0.18 |
| llama31_8b | up_proj | INT4 Marlin | ? | 36.75 | 133.96 | 824.8 | 92.5 | 3.64 | 3.88 | 94.1% | 3.60 | 2.55 | 2.76 | 2.01 | 0.75 |
| llama31_8b | up_proj | FP8 pt + act quant | ? | 79.28 | 133.96 | 741.1 | 83.1 | 1.69 | 2.00 | 84.5% | 1.67 | 1.20 | - | - | - |
| llama31_8b | up_proj | FP8 rw + act quant | ? | 79.20 | 133.96 | 742.6 | 83.3 | 1.69 | 2.00 | 84.7% | 1.67 | 1.34 | - | - | - |
| llama31_8b | gate_proj | FP8 rw (CUTLASS) | ? | 77.49 | 133.96 | 759.0 | 85.1 | 1.73 | 2.00 | 86.5% | 1.72 | 1.52 | 11.54 | 11.35 | 0.18 |
| llama31_8b | gate_proj | INT4 Marlin | ? | 36.75 | 133.96 | 824.8 | 92.5 | 3.64 | 3.88 | 94.1% | 3.60 | 2.54 | 2.76 | 2.01 | 0.75 |
| llama31_8b | gate_proj | FP8 pt + act quant | ? | 79.50 | 133.96 | 739.1 | 82.9 | 1.69 | 2.00 | 84.3% | 1.67 | 1.20 | - | - | - |
| llama31_8b | gate_proj | FP8 rw + act quant | ? | 79.14 | 133.96 | 743.1 | 83.3 | 1.69 | 2.00 | 84.7% | 1.67 | 1.34 | - | - | - |
| llama31_8b | gate_up_fused | FP8 rw (CUTLASS) | ? | 137.66 | 265.74 | 854.4 | 95.8 | 1.93 | 2.00 | 96.6% | 1.91 | 1.78 | 5.76 | 5.39 | 0.37 |
| llama31_8b | gate_up_fused | INT4 Marlin | ? | 70.17 | 265.74 | 863.9 | 96.9 | 3.79 | 3.88 | 97.7% | 3.72 | 3.04 | 2.19 | 0.69 | 1.50 |
| llama31_8b | gate_up_fused | FP8 pt + act quant | ? | 153.99 | 265.74 | 763.1 | 85.6 | 1.73 | 2.00 | 86.3% | 1.72 | 1.42 | - | - | - |
| llama31_8b | gate_up_fused | FP8 rw + act quant | ? | 139.52 | 265.74 | 843.1 | 94.5 | 1.90 | 2.00 | 95.4% | 1.88 | 1.64 | - | - | - |
| llama31_8b | lm_head | FP8 rw (CUTLASS) | ? | 596.91 | 1179.64 | 881.4 | 98.8 | 1.98 | 2.00 | 98.9% | 1.98 | 1.94 | 6.91 | 5.27 | 1.64 |
| llama31_8b | lm_head | INT4 Marlin | ? | 314.31 | 1179.64 | 862.7 | 96.7 | 3.75 | 3.88 | 96.8% | 3.75 | 3.56 | 10.24 | 3.53 | 6.71 |
| llama31_8b | lm_head | FP8 pt + act quant | xmma_sm89 | 620.94 | 1179.64 | 846.5 | 94.9 | 1.90 | 2.00 | 95.0% | 1.90 | 1.80 | - | - | - |
| llama31_8b | lm_head | FP8 rw + act quant | ? | 598.84 | 1179.64 | 878.6 | 98.5 | 1.97 | 2.00 | 98.6% | 1.97 | 1.90 | - | - | - |
| qwen25_7b | v_proj | FP8 rw (CUTLASS) | ? | 5.97 | 5.84 | 308.4 | 34.6 | 0.98 | 2.00 | 49.0% | 0.56 | 0.71 | 3.91 | 3.90 | 0.01 |
| qwen25_7b | v_proj | INT4 Marlin | ? | 18.15 | 5.84 | 52.6 | 5.9 | 0.32 | 3.85 | 8.4% | 0.41 | 0.48 | 17.08 | 17.06 | 0.02 |
| qwen25_7b | v_proj | FP8 pt + act quant | ? | 17.34 | 5.84 | 106.3 | 11.9 | 0.34 | 2.00 | 16.9% | 0.23 | 0.31 | - | - | - |
| qwen25_7b | v_proj | FP8 rw + act quant | ? | 7.74 | 5.84 | 238.4 | 26.7 | 0.76 | 1.99 | 37.9% | 0.33 | 0.49 | - | - | - |
| qwen25_7b | k_proj | FP8 rw (CUTLASS) | ? | 5.97 | 5.85 | 308.4 | 34.6 | 0.98 | 2.00 | 49.1% | 0.56 | 0.73 | 3.91 | 3.90 | 0.01 |
| qwen25_7b | k_proj | INT4 Marlin | ? | 18.15 | 5.85 | 52.6 | 5.9 | 0.32 | 3.85 | 8.4% | 0.39 | 0.49 | 17.08 | 17.05 | 0.02 |
| qwen25_7b | k_proj | FP8 pt + act quant | ? | 16.89 | 5.85 | 109.2 | 12.2 | 0.35 | 2.00 | 17.4% | 0.22 | 0.32 | - | - | - |
| qwen25_7b | k_proj | FP8 rw + act quant | ? | 7.74 | 5.85 | 238.5 | 26.7 | 0.76 | 1.99 | 37.9% | 0.32 | 0.50 | - | - | - |
| qwen25_7b | qkv_fused | FP8 rw (CUTLASS) | ? | 21.23 | 40.07 | 779.2 | 87.4 | 1.89 | 2.00 | 94.5% | 1.85 | 1.32 | 2.68 | 2.63 | 0.05 |
| qwen25_7b | qkv_fused | INT4 Marlin | ? | 13.26 | 40.07 | 643.6 | 72.2 | 3.02 | 3.87 | 78.0% | 2.03 | 1.55 | 3.69 | 3.48 | 0.21 |
| qwen25_7b | qkv_fused | FP8 pt + act quant | ? | 29.03 | 40.07 | 569.6 | 63.9 | 1.38 | 2.00 | 69.1% | 0.99 | 0.74 | - | - | - |
| qwen25_7b | qkv_fused | FP8 rw + act quant | ? | 23.00 | 40.07 | 719.7 | 80.7 | 1.74 | 2.00 | 87.3% | 1.35 | 1.00 | - | - | - |
| qwen25_7b | q_proj | FP8 rw (CUTLASS) | ? | 16.85 | 31.98 | 763.6 | 85.6 | 1.90 | 2.00 | 95.0% | 1.84 | 1.24 | 2.42 | 2.38 | 0.04 |
| qwen25_7b | q_proj | INT4 Marlin | ? | 11.80 | 31.98 | 562.6 | 63.1 | 2.71 | 3.87 | 70.0% | 1.63 | 1.33 | 4.35 | 4.19 | 0.16 |
| qwen25_7b | q_proj | FP8 pt + act quant | ? | 24.69 | 31.98 | 520.8 | 58.4 | 1.30 | 2.00 | 64.8% | 0.78 | 0.66 | - | - | - |
| qwen25_7b | q_proj | FP8 rw + act quant | ? | 18.47 | 31.98 | 697.0 | 78.2 | 1.73 | 2.00 | 86.7% | 1.07 | 0.91 | - | - | - |
| qwen25_7b | o_proj | FP8 rw (CUTLASS) | ? | 16.86 | 31.98 | 763.3 | 85.6 | 1.90 | 2.00 | 95.0% | 1.84 | 1.23 | 2.43 | 2.39 | 0.04 |
| qwen25_7b | o_proj | INT4 Marlin | ? | 11.78 | 31.98 | 563.4 | 63.2 | 2.71 | 3.87 | 70.1% | 1.63 | 1.32 | 4.34 | 4.17 | 0.16 |
| qwen25_7b | o_proj | FP8 pt + act quant | ? | 24.66 | 31.98 | 521.4 | 58.5 | 1.30 | 2.00 | 64.9% | 0.78 | 0.66 | - | - | - |
| qwen25_7b | o_proj | FP8 rw + act quant | ? | 18.55 | 31.98 | 694.0 | 77.8 | 1.72 | 2.00 | 86.3% | 1.08 | 0.90 | - | - | - |
| qwen25_7b | down_proj | FP8 rw (CUTLASS) | ? | 83.75 | 155.89 | 811.1 | 91.0 | 1.86 | 2.00 | 93.1% | 1.85 | 1.63 | 7.57 | 7.36 | 0.21 |
| qwen25_7b | down_proj | INT4 Marlin | ? | 43.74 | 155.89 | 801.4 | 89.9 | 3.56 | 3.88 | 92.0% | 3.53 | 2.62 | 4.43 | 3.56 | 0.87 |
| qwen25_7b | down_proj | FP8 pt + act quant | ? | 105.24 | 155.89 | 645.6 | 72.4 | 1.48 | 2.00 | 74.1% | 1.47 | 1.26 | - | - | - |
| qwen25_7b | down_proj | FP8 rw + act quant | ? | 88.54 | 155.89 | 767.5 | 86.1 | 1.76 | 2.00 | 88.1% | 1.74 | 1.46 | - | - | - |
| qwen25_7b | up_proj | FP8 rw (CUTLASS) | ? | 81.39 | 154.40 | 835.6 | 93.7 | 1.90 | 2.00 | 95.0% | 1.86 | 1.65 | 5.12 | 4.91 | 0.21 |
| qwen25_7b | up_proj | INT4 Marlin | ? | 42.13 | 154.40 | 832.0 | 93.3 | 3.66 | 3.88 | 94.6% | 3.63 | 2.65 | 2.82 | 1.96 | 0.87 |
| qwen25_7b | up_proj | FP8 pt + act quant | xmma_sm89 | 87.44 | 154.40 | 777.0 | 87.1 | 1.77 | 2.00 | 88.3% | 1.75 | 1.28 | - | - | - |
| qwen25_7b | up_proj | FP8 rw + act quant | ? | 84.05 | 154.40 | 809.2 | 90.8 | 1.84 | 2.00 | 92.0% | 1.82 | 1.46 | - | - | - |
| qwen25_7b | gate_proj | FP8 rw (CUTLASS) | ? | 82.31 | 154.41 | 826.3 | 92.7 | 1.88 | 2.00 | 93.9% | 1.87 | 1.65 | 6.04 | 5.83 | 0.21 |
| qwen25_7b | gate_proj | INT4 Marlin | ? | 42.14 | 154.41 | 831.9 | 93.3 | 3.66 | 3.88 | 94.6% | 3.63 | 2.66 | 2.83 | 1.96 | 0.87 |
| qwen25_7b | gate_proj | FP8 pt + act quant | xmma_sm89 | 87.47 | 154.41 | 776.7 | 87.1 | 1.77 | 2.00 | 88.3% | 1.75 | 1.28 | - | - | - |
| qwen25_7b | gate_proj | FP8 rw + act quant | ? | 83.95 | 154.41 | 810.2 | 90.9 | 1.84 | 2.00 | 92.1% | 1.81 | 1.46 | - | - | - |
| qwen25_7b | gate_up_fused | FP8 rw (CUTLASS) | ? | 158.35 | 306.29 | 859.0 | 96.3 | 1.93 | 2.00 | 96.8% | 1.92 | 1.80 | 5.81 | 5.39 | 0.42 |
| qwen25_7b | gate_up_fused | INT4 Marlin | ? | 81.94 | 306.29 | 855.5 | 95.9 | 3.74 | 3.88 | 96.5% | 3.73 | 3.12 | 3.32 | 1.59 | 1.73 |
| qwen25_7b | gate_up_fused | FP8 pt + act quant | xmma_sm89 | 165.61 | 306.29 | 820.4 | 92.0 | 1.85 | 2.00 | 92.5% | 1.84 | 1.53 | - | - | - |
| qwen25_7b | gate_up_fused | FP8 rw + act quant | ? | 160.08 | 306.29 | 849.7 | 95.3 | 1.91 | 2.00 | 95.8% | 1.90 | 1.68 | - | - | - |
| qwen25_7b | lm_head | FP8 rw (CUTLASS) | ? | 619.40 | 1223.81 | 881.4 | 98.8 | 1.98 | 2.00 | 98.9% | 1.98 | 1.94 | 7.19 | 5.49 | 1.70 |
| qwen25_7b | lm_head | INT4 Marlin | ? | 324.15 | 1223.81 | 867.9 | 97.3 | 3.78 | 3.88 | 97.4% | 3.78 | 3.59 | 8.67 | 1.70 | 6.96 |
| qwen25_7b | lm_head | FP8 pt + act quant | ? | 630.12 | 1223.81 | 865.4 | 97.0 | 1.94 | 2.00 | 97.1% | 1.94 | 1.84 | - | - | - |
| qwen25_7b | lm_head | FP8 rw + act quant | ? | 621.19 | 1223.81 | 878.8 | 98.6 | 1.97 | 2.00 | 98.6% | 1.97 | 1.90 | - | - | - |

%B0 is also the efficiency against an ideal BF16 kernel at B0 (cuBLAS BF16 itself runs at about 70% of B0 on 13 of 20 shapes, so efficiency against cuBLAS can exceed 100%). excess = t - B / B0; per-byte = B (1/R_asym - 1/B0) with the asymptotic rate of the kernel dispatched for that shape (below; '-' when that kernel has fewer than 3 ops >= 64 MiB); per-op = excess - per-byte.

### Asymptotic streaming rate per implementation (graph, M=1, ops >= 64 MiB)

| impl | R_asym GB/s | CI95 | %B0 | intercept us | points | kernels |
|---|---|---|---|---|---|---|
| INT4 Marlin (?) | 872.5 | 862.5 to 883.8 | 97.8 | 2.76 | 9 | ? |
| FP8 rw (CUTLASS) (?) | 889.2 | 843.9 to 892.3 | 99.7 | 6.50 | 15 | ? |

### Per-kernel fits t = tau + B / R (M=1; informational, misfits are expected for tiled kernels)

| impl | kernel | mode | points | tau us | tau CI95 | R_inf GB/s | R_inf %B0 | B_half MiB | rms rel resid |
|---|---|---|---|---|---|---|---|---|---|
| INT4 Marlin | ? | eager | 44 | 18.39 | 15.88 to 20.97 | 1278.0 | 143.3 | 22.409 | 25.4% misfit |
| INT4 Marlin | ? | graph | 44 | 10.67 | 8.56 to 13.05 | 1138.1 | 127.6 | 11.577 | 31.2% misfit |
| INT4 Marlin | ? | isolated | 44 | 34.56 | 31.04 to 38.52 | 1090.8 | 122.3 | 35.955 | 21.0% misfit |
| FP8 rw (CUTLASS) | ? | eager | 45 | 13.00 | 11.05 to 14.47 | 1063.1 | 119.2 | 13.177 | 19.1% misfit |
| FP8 rw (CUTLASS) | ? | graph | 45 | 5.02 | 4.28 to 5.91 | 915.2 | 102.6 | 4.381 | 20.3% misfit |
| FP8 rw (CUTLASS) | ? | isolated | 45 | 26.87 | 25.28 to 28.23 | 922.7 | 103.5 | 23.643 | 9.0% misfit |

### Activation quantization cost (full op minus GEMM only), M=1

| impl | mode | median us | min us | max us | shapes |
|---|---|---|---|---|---|
| FP8 rw + act quant | isolated | 12.82 | 12.38 | 13.63 | 20 |
| FP8 rw + act quant | eager | 4.81 | 2.18 | 12.75 | 20 |
| FP8 rw + act quant | graph | 1.79 | 1.62 | 4.78 | 20 |

### Per-token GEMV cost (graph, M=1; all layers + lm_head)

| model | layers | impl | ms/token | GiB/token | ideal ms at B0 | % of ideal | speedup vs BF16 | theory |
|---|---|---|---|---|---|---|---|---|
| llama31_8b | unfused | cuBLAS BF16 | 17.39 | 13.98 | 16.84 | 96.8 | 1.00 | 1.00 |
| llama31_8b | unfused | FP8 rw (CUTLASS) | 9.77 | 7.00 | 8.43 | 86.2 | 1.78 | 2.00 |
| llama31_8b | unfused | INT4 Marlin | 5.59 | 3.61 | 4.35 | 77.8 | 3.11 | 3.87 |
| llama31_8b | unfused | FP8 pt + act quant | 11.78 | 6.99 | 8.42 | 71.5 | 1.48 | 2.00 |
| llama31_8b | unfused | FP8 rw + act quant | 10.25 | 7.00 | 8.43 | 82.2 | 1.70 | 2.00 |
| llama31_8b | fused | cuBLAS BF16 | 17.15 | 13.98 | 16.84 | 98.2 | 1.00 | 1.00 |
| llama31_8b | fused | FP8 rw (CUTLASS) | 9.03 | 7.00 | 8.43 | 93.3 | 1.90 | 2.00 |
| llama31_8b | fused | INT4 Marlin | 4.78 | 3.61 | 4.34 | 91.0 | 3.59 | 3.88 |
| llama31_8b | fused | FP8 pt + act quant | 10.71 | 6.99 | 8.42 | 78.7 | 1.60 | 2.00 |
| llama31_8b | fused | FP8 rw + act quant | 9.34 | 7.00 | 8.43 | 90.3 | 1.84 | 2.00 |
| qwen25_7b | unfused | cuBLAS BF16 | 16.35 | 13.17 | 15.86 | 97.0 | 1.00 | 1.00 |
| qwen25_7b | unfused | FP8 rw (CUTLASS) | 8.83 | 6.59 | 7.94 | 90.0 | 1.85 | 2.00 |
| qwen25_7b | unfused | INT4 Marlin | 5.58 | 3.40 | 4.09 | 73.3 | 2.93 | 3.87 |
| qwen25_7b | unfused | FP8 pt + act quant | 10.81 | 6.59 | 7.93 | 73.4 | 1.51 | 2.00 |
| qwen25_7b | unfused | FP8 rw + act quant | 9.27 | 6.60 | 7.94 | 85.6 | 1.76 | 2.00 |
| qwen25_7b | fused | cuBLAS BF16 | 16.18 | 13.17 | 15.86 | 98.0 | 1.00 | 1.00 |
| qwen25_7b | fused | FP8 rw (CUTLASS) | 8.46 | 6.59 | 7.94 | 93.8 | 1.91 | 2.00 |
| qwen25_7b | fused | INT4 Marlin | 4.54 | 3.40 | 4.09 | 90.1 | 3.56 | 3.88 |
| qwen25_7b | fused | FP8 pt + act quant | 9.72 | 6.59 | 7.93 | 81.7 | 1.67 | 2.00 |
| qwen25_7b | fused | FP8 rw + act quant | 8.75 | 6.59 | 7.94 | 90.8 | 1.85 | 2.00 |

### M sweep (graph): t(M) / t(1)

| impl | model | layer | M=2 | M=4 | M=8 | M=16 | kernels M=1 / 16 |
|---|---|---|---|---|---|---|---|
| FP8 rw (CUTLASS) | llama31_8b | down_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | gate_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | gate_up_fused | 1.00 | 1.01 | 1.01 | 1.03 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | k_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | o_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | q_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | qkv_fused | 1.00 | 1.00 | 1.01 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | up_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | llama31_8b | v_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | down_proj | 0.99 | 1.00 | 0.99 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | gate_proj | 1.00 | 0.99 | 0.99 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | gate_up_fused | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | k_proj | 1.00 | 1.00 | 1.01 | 1.03 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | o_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | q_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | qkv_fused | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | up_proj | 1.00 | 1.00 | 1.02 | 1.01 | ? / ? |
| FP8 rw (CUTLASS) | qwen25_7b | v_proj | 1.00 | 1.00 | 1.01 | 1.03 | ? / ? |
| INT4 Marlin | llama31_8b | down_proj | 1.00 | 1.00 | 0.99 | 1.04 | ? / ? |
| INT4 Marlin | llama31_8b | gate_proj | 1.00 | 1.00 | 1.00 | 1.02 | ? / ? |
| INT4 Marlin | llama31_8b | gate_up_fused | 1.00 | 1.00 | 1.00 | 1.03 | ? / ? |
| INT4 Marlin | llama31_8b | k_proj | 1.01 | 1.03 | 1.01 | 1.16 | ? / ? |
| INT4 Marlin | llama31_8b | lm_head | 1.00 | 1.01 | 1.02 | 1.04 | ? / ? |
| INT4 Marlin | llama31_8b | o_proj | 1.00 | 1.01 | 1.00 | 1.07 | ? / ? |
| INT4 Marlin | llama31_8b | q_proj | 1.00 | 1.01 | 1.01 | 1.07 | ? / ? |
| INT4 Marlin | llama31_8b | qkv_fused | 1.00 | 0.99 | 1.00 | 1.05 | ? / ? |
| INT4 Marlin | llama31_8b | up_proj | 1.00 | 1.00 | 1.00 | 1.02 | ? / ? |
| INT4 Marlin | llama31_8b | v_proj | 1.01 | 1.03 | 1.01 | 1.16 | ? / ? |
| INT4 Marlin | qwen25_7b | down_proj | 1.00 | 1.00 | 1.01 | 1.04 | ? / ? |
| INT4 Marlin | qwen25_7b | gate_proj | 1.00 | 1.00 | 1.00 | 1.02 | ? / marlin |
| INT4 Marlin | qwen25_7b | gate_up_fused | 0.99 | 1.00 | 0.99 | 1.01 | ? / ? |
| INT4 Marlin | qwen25_7b | k_proj | 1.00 | 1.00 | 1.00 | 1.18 | ? / ? |
| INT4 Marlin | qwen25_7b | lm_head | 1.00 | 1.01 | 1.02 | 1.04 | ? / ? |
| INT4 Marlin | qwen25_7b | o_proj | 1.00 | 1.00 | 1.01 | 1.08 | ? / ? |
| INT4 Marlin | qwen25_7b | q_proj | 1.00 | 1.00 | 1.01 | 1.08 | ? / ? |
| INT4 Marlin | qwen25_7b | qkv_fused | 1.00 | 1.00 | 1.01 | 1.06 | ? / ? |
| INT4 Marlin | qwen25_7b | up_proj | 1.00 | 1.00 | 1.00 | 1.02 | ? / marlin |
| INT4 Marlin | qwen25_7b | v_proj | 1.00 | 1.00 | 1.00 | 1.18 | ? / ? |
| FP8 pt + act quant | llama31_8b | down_proj | 1.00 | 1.01 | 1.01 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | gate_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 pt + act quant | llama31_8b | gate_up_fused | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 pt + act quant | llama31_8b | k_proj | 1.01 | 1.01 | 1.01 | 1.02 | ? / ? |
| FP8 pt + act quant | llama31_8b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | xmma_sm89 / ? |
| FP8 pt + act quant | llama31_8b | o_proj | 1.00 | 1.01 | 1.01 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | q_proj | 1.00 | 1.01 | 1.01 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | qkv_fused | 1.00 | 1.00 | 1.01 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | up_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 pt + act quant | llama31_8b | v_proj | 1.01 | 1.01 | 1.01 | 1.02 | ? / ? |
| FP8 pt + act quant | qwen25_7b | down_proj | 1.00 | 1.02 | 1.02 | 1.03 | ? / ? |
| FP8 pt + act quant | qwen25_7b | gate_proj | 1.00 | 1.00 | 1.00 | 1.01 | xmma_sm89 / ? |
| FP8 pt + act quant | qwen25_7b | gate_up_fused | 1.00 | 1.01 | 1.01 | 1.02 | xmma_sm89 / ? |
| FP8 pt + act quant | qwen25_7b | k_proj | 0.99 | 0.99 | 1.04 | 1.05 | ? / ? |
| FP8 pt + act quant | qwen25_7b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 pt + act quant | qwen25_7b | o_proj | 1.01 | 1.01 | 1.01 | 1.00 | ? / ? |
| FP8 pt + act quant | qwen25_7b | q_proj | 1.00 | 1.00 | 1.00 | 1.02 | ? / ? |
| FP8 pt + act quant | qwen25_7b | qkv_fused | 1.00 | 1.01 | 1.01 | 1.01 | ? / ? |
| FP8 pt + act quant | qwen25_7b | up_proj | 1.00 | 1.00 | 1.00 | 1.01 | xmma_sm89 / ? |
| FP8 pt + act quant | qwen25_7b | v_proj | 0.96 | 0.96 | 1.01 | 1.02 | ? / ? |
| FP8 rw + act quant | llama31_8b | down_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | llama31_8b | gate_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | llama31_8b | gate_up_fused | 1.00 | 1.01 | 1.01 | 1.03 | ? / ? |
| FP8 rw + act quant | llama31_8b | k_proj | 0.99 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | llama31_8b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw + act quant | llama31_8b | o_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | llama31_8b | q_proj | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw + act quant | llama31_8b | qkv_fused | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw + act quant | llama31_8b | up_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | llama31_8b | v_proj | 1.01 | 1.01 | 1.01 | 1.01 | ? / ? |
| FP8 rw + act quant | qwen25_7b | down_proj | 1.00 | 1.00 | 1.00 | 1.00 | ? / ? |
| FP8 rw + act quant | qwen25_7b | gate_proj | 1.00 | 1.00 | 1.01 | 1.01 | ? / ? |
| FP8 rw + act quant | qwen25_7b | gate_up_fused | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw + act quant | qwen25_7b | k_proj | 1.00 | 1.00 | 1.01 | 1.02 | ? / ? |
| FP8 rw + act quant | qwen25_7b | lm_head | 1.00 | 1.01 | 1.02 | 1.03 | ? / ? |
| FP8 rw + act quant | qwen25_7b | o_proj | 1.00 | 1.01 | 1.00 | 1.02 | ? / ? |
| FP8 rw + act quant | qwen25_7b | q_proj | 1.01 | 1.00 | 1.01 | 1.02 | ? / ? |
| FP8 rw + act quant | qwen25_7b | qkv_fused | 1.00 | 1.00 | 1.00 | 1.01 | ? / ? |
| FP8 rw + act quant | qwen25_7b | up_proj | 1.00 | 1.00 | 1.01 | 1.01 | ? / ? |
| FP8 rw + act quant | qwen25_7b | v_proj | 1.00 | 1.01 | 1.01 | 1.02 | ? / ? |

## Canary

- reference 2026-11-01T09:34:48+05:30: 825.15 GB/s, CV 0.14%
- reference 2026-11-01T10:34:55+05:30: 825.41 GB/s, CV 0.20%, drift +0.03%
- per-cell canary over clean cells: median 825.51 GB/s, CV 0.56%, range 779.61 to 830.08 (n=1420)

## Telemetry (clean cells)

- SM clock median per cell: {'min': 1946.0, 'median': 2775.0, 'max': 2790}
- max temperature: 67 C
- clock-event reasons seen: ['sw_power_cap']

## Plots

- [e4_bandwidth](e4_bandwidth.png)
- [e4_pct_b0](e4_pct_b0.png)

Files: `fits.json`, `cells.csv` (clean cells), `unclean.csv` (contaminated / failed / exhausted).
