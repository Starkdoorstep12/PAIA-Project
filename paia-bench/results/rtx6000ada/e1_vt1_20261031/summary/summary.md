# Summary: e1_vt1_20261031

Cells: 360 total; clean 360

Schema v2: 5 allocations per cell; spread of per-allocation medians (max - min) / median: median 0.12%, p90 1.24%, max 8.85%.

Clean cells flagged noisy (CV > 3%): 62. With the tail-insensitive robust CV (IQR/1.349/median): 1 above 3%, median 0.17%.

## E1 (B0) achievable bandwidth

**R_inf_B0 = 891.70 GB/s** (read/triton_read/graph; median achieved GB/s of clean, l2-safe, cold, graph-mode reads with >= 960 MiB (10x L2); best read implementation).

**Probe tau = 1.44 us** (95% CI 1.28 to 1.55), fitted R 900.4 GB/s, B_half 1.240 MiB, rms residual 2.8% (read/triton_read/graph).

### Cold plateaus (>= 10x L2)

| op/impl/mode | median GB/s | min | max | n |
|---|---|---|---|---|
| copy/torch_copy_/eager | 800.22 | 799.74 | 801.07 | 4 |
| copy/torch_copy_/graph | 808.16 | 806.77 | 813.22 | 4 |
| copy/torch_copy_/isolated | 798.50 | 796.14 | 800.38 | 4 |
| read/torch_sum/eager | 889.98 | 887.90 | 890.02 | 3 |
| read/torch_sum/graph | 889.90 | 887.70 | 889.93 | 3 |
| read/torch_sum/isolated | 885.57 | 880.66 | 886.90 | 3 |
| read/triton_read/eager | 891.49 | 890.54 | 891.97 | 3 |
| read/triton_read/graph | 891.70 | 891.14 | 892.06 | 3 |
| read/triton_read/isolated | 886.99 | 882.32 | 889.17 | 3 |
| write/torch_fill_/eager | 891.79 | 891.78 | 891.81 | 3 |
| write/torch_fill_/graph | 891.69 | 891.66 | 891.71 | 3 |
| write/torch_fill_/isolated | 890.01 | 888.94 | 890.18 | 3 |

### Fits t = tau + B / R (cold, l2-safe; weighted LS, Theil-Sen cross-check, bootstrap 95% CI)

Fits with rms relative residual above 5% are marked `misfit`: the single-tau model does not describe that op.

| op/impl/mode | tau us | tau CI95 | R_inf GB/s | R CI95 | B_half MiB | R^2 | rms rel resid | Theil-Sen tau | Theil-Sen R |
|---|---|---|---|---|---|---|---|---|---|
| copy/torch_copy_/eager | 3.25 | 0.57 to 4.55 | 884.2 | 812.8 to 981.0 | 2.736 | 0.98901 | 17.3% misfit | -0.64 | 801.4 |
| copy/torch_copy_/graph | 0.89 | 0.13 to 0.95 | 835.5 | 811.3 to 862.8 | 0.708 | 0.99902 | 4.9% | 0.06 | 809.1 |
| copy/torch_copy_/isolated | 10.22 | 6.57 to 12.43 | 869.3 | 817.2 to 957.3 | 8.474 | 0.99231 | 14.6% misfit | 3.47 | 801.2 |
| read/torch_sum/eager | 8.01 | 6.18 to 9.31 | 942.2 | 905.3 to 1011.5 | 7.198 | 0.99645 | 11.5% misfit | 5.17 | 892.1 |
| read/torch_sum/graph | 5.90 | 5.26 to 7.39 | 902.9 | 887.8 to 939.8 | 5.077 | 0.99979 | 10.6% misfit | 5.57 | 891.5 |
| read/torch_sum/isolated | 16.33 | 14.64 to 17.46 | 919.6 | 900.3 to 955.2 | 14.326 | 0.99874 | 6.4% misfit | 13.29 | 891.2 |
| read/triton_read/eager | 7.27 | 4.96 to 8.72 | 992.6 | 921.0 to 1123.4 | 6.879 | 0.98761 | 16.1% misfit | 2.09 | 894.7 |
| read/triton_read/graph | 1.44 | 1.28 to 1.55 | 900.4 | 892.0 to 910.7 | 1.240 | 0.99990 | 2.8% | 1.40 | 892.2 |
| read/triton_read/isolated | 16.37 | 14.22 to 17.79 | 934.6 | 906.4 to 988.3 | 14.589 | 0.99747 | 8.3% misfit | 12.14 | 893.6 |
| write/torch_fill_/eager | 3.00 | 1.28 to 3.97 | 1003.0 | 915.0 to 1146.2 | 2.873 | 0.98488 | 19.5% misfit | 0.01 | 891.9 |
| write/torch_fill_/graph | 0.33 | 0.04 to 0.45 | 922.4 | 892.9 to 955.1 | 0.293 | 0.99862 | 7.4% misfit | 0.03 | 891.7 |
| write/torch_fill_/isolated | 9.98 | 7.19 to 11.70 | 1012.8 | 928.6 to 1169.7 | 9.643 | 0.98248 | 16.5% misfit | 1.63 | 897.7 |

### Hot (L2) behaviour, graph mode

| op/impl | peak GB/s | at buffer size | falls off at |
|---|---|---|---|
| copy/torch_copy_ | 4959.9 | 32 MiB | 64 MiB |
| read/torch_sum | 4208.8 | 64 MiB | 128 MiB |
| read/triton_read | 4740.6 | 64 MiB | 128 MiB |
| write/torch_fill_ | 3168.7 | 32 MiB | 128 MiB |

## Canary

- reference 2026-10-31T22:10:30+05:30: 825.45 GB/s, CV 0.21%
- reference 2026-10-31T23:11:06+05:30: 825.03 GB/s, CV 0.02%, drift -0.05%
- reference 2026-11-01T01:49:50+05:30: 825.20 GB/s, CV 0.26%, drift +0.02%
- per-cell canary over clean cells: median 825.17 GB/s, CV 1.31%, range 780.34 to 830.06 (n=720)

## Telemetry (clean cells)

- SM clock median per cell: {'min': 2505.0, 'median': 2775.0, 'max': 2805}
- max temperature: 65 C
- clock-event reasons seen: ['gpu_idle', 'sw_power_cap']

## Plots

- [e1_cold_bandwidth](e1_cold_bandwidth.png)
- [e1_hot_vs_cold](e1_hot_vs_cold.png)
- [e1_fit](e1_fit_residuals.png)

Files: `fits.json`, `cells.csv` (clean cells), `unclean.csv` (contaminated / failed / exhausted).
