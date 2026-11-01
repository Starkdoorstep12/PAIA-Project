# Summary: e1_vt2_20261031

Cells: 360 total; clean 360

Schema v2: 5 allocations per cell; spread of per-allocation medians (max - min) / median: median 0.14%, p90 1.49%, max 77.42%.

Clean cells flagged noisy (CV > 3%): 63. With the tail-insensitive robust CV (IQR/1.349/median): 2 above 3%, median 0.17%.

## E1 (B0) achievable bandwidth

**R_inf_B0 = 891.71 GB/s** (read/triton_read/graph; median achieved GB/s of clean, l2-safe, cold, graph-mode reads with >= 960 MiB (10x L2); best read implementation).

**Probe tau = 1.45 us** (95% CI 1.28 to 1.57), fitted R 900.6 GB/s, B_half 1.244 MiB, rms residual 2.9% (read/triton_read/graph).

### Cold plateaus (>= 10x L2)

| op/impl/mode | median GB/s | min | max | n |
|---|---|---|---|---|
| copy/torch_copy_/eager | 800.21 | 799.75 | 802.95 | 4 |
| copy/torch_copy_/graph | 808.40 | 806.82 | 814.04 | 4 |
| copy/torch_copy_/isolated | 798.63 | 796.32 | 803.46 | 4 |
| read/torch_sum/eager | 889.97 | 887.83 | 889.99 | 3 |
| read/torch_sum/graph | 889.90 | 887.70 | 889.95 | 3 |
| read/torch_sum/isolated | 885.63 | 880.44 | 887.20 | 3 |
| read/triton_read/eager | 891.48 | 890.49 | 891.96 | 3 |
| read/triton_read/graph | 891.71 | 891.11 | 892.04 | 3 |
| read/triton_read/isolated | 886.82 | 882.20 | 889.08 | 3 |
| write/torch_fill_/eager | 891.79 | 891.78 | 891.79 | 3 |
| write/torch_fill_/graph | 891.68 | 891.68 | 891.71 | 3 |
| write/torch_fill_/isolated | 889.94 | 888.72 | 890.32 | 3 |

### Fits t = tau + B / R (cold, l2-safe; weighted LS, Theil-Sen cross-check, bootstrap 95% CI)

Fits with rms relative residual above 5% are marked `misfit`: the single-tau model does not describe that op.

| op/impl/mode | tau us | tau CI95 | R_inf GB/s | R CI95 | B_half MiB | R^2 | rms rel resid | Theil-Sen tau | Theil-Sen R |
|---|---|---|---|---|---|---|---|---|---|
| copy/torch_copy_/eager | 3.22 | 0.62 to 4.49 | 882.5 | 812.6 to 977.3 | 2.706 | 0.98976 | 16.9% misfit | -0.54 | 802.6 |
| copy/torch_copy_/graph | 0.88 | 0.17 to 0.93 | 831.2 | 809.4 to 856.9 | 0.697 | 0.99938 | 4.7% | 0.36 | 808.4 |
| copy/torch_copy_/isolated | 10.30 | 6.70 to 12.45 | 868.9 | 817.7 to 954.9 | 8.538 | 0.99290 | 14.3% misfit | 3.83 | 803.7 |
| read/torch_sum/eager | 8.01 | 6.18 to 9.33 | 942.1 | 905.3 to 1011.5 | 7.194 | 0.99646 | 11.6% misfit | 5.16 | 892.1 |
| read/torch_sum/graph | 5.91 | 5.23 to 7.40 | 903.2 | 888.0 to 940.7 | 5.093 | 0.99978 | 10.6% misfit | 5.58 | 891.6 |
| read/torch_sum/isolated | 16.97 | 15.28 to 18.09 | 918.7 | 900.1 to 953.7 | 14.868 | 0.99885 | 6.2% misfit | 14.11 | 891.5 |
| read/triton_read/eager | 7.34 | 5.02 to 8.78 | 993.1 | 920.8 to 1123.0 | 6.955 | 0.98751 | 16.0% misfit | 2.10 | 894.7 |
| read/triton_read/graph | 1.45 | 1.28 to 1.57 | 900.6 | 892.0 to 911.4 | 1.244 | 0.99989 | 2.9% | 1.41 | 892.2 |
| read/triton_read/isolated | 16.32 | 14.24 to 17.71 | 932.6 | 905.5 to 984.3 | 14.517 | 0.99768 | 8.0% misfit | 12.22 | 893.3 |
| write/torch_fill_/eager | 3.00 | 1.28 to 3.95 | 1002.8 | 915.0 to 1146.0 | 2.867 | 0.98492 | 19.4% misfit | 0.01 | 891.9 |
| write/torch_fill_/graph | 0.33 | 0.04 to 0.45 | 920.7 | 892.0 to 952.5 | 0.293 | 0.99877 | 7.4% misfit | 0.03 | 891.7 |
| write/torch_fill_/isolated | 9.96 | 7.17 to 11.67 | 1011.6 | 928.2 to 1165.7 | 9.609 | 0.98281 | 16.5% misfit | 1.67 | 897.0 |

### Hot (L2) behaviour, graph mode

| op/impl | peak GB/s | at buffer size | falls off at |
|---|---|---|---|
| copy/torch_copy_ | 4928.3 | 32 MiB | 64 MiB |
| read/torch_sum | 4172.0 | 64 MiB | 128 MiB |
| read/triton_read | 4753.3 | 64 MiB | 128 MiB |
| write/torch_fill_ | 3167.6 | 32 MiB | 128 MiB |

## Canary

- reference 2026-11-01T03:25:10+05:30: 824.92 GB/s, CV 0.02%
- per-cell canary over clean cells: median 825.20 GB/s, CV 1.35%, range 779.57 to 830.04 (n=720)

## Telemetry (clean cells)

- SM clock median per cell: {'min': 2505.0, 'median': 2775.0, 'max': 2790}
- max temperature: 62 C
- clock-event reasons seen: ['sw_power_cap']

## Plots

- [e1_cold_bandwidth](e1_cold_bandwidth.png)
- [e1_hot_vs_cold](e1_hot_vs_cold.png)
- [e1_fit](e1_fit_residuals.png)

Files: `fits.json`, `cells.csv` (clean cells), `unclean.csv` (contaminated / failed / exhausted).
