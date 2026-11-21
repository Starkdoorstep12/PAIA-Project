# Summary: e1_vt1_20261118

Cells: 360 total; clean 360

Schema v2: 5 allocations per cell; spread of per-allocation medians (max - min) / median: median 0.12%, p90 2.47%, max 13.43%.

Clean cells flagged noisy (CV > 3%): 80. With the tail-insensitive robust CV (IQR/1.349/median): 40 above 3%, median 0.15%.

## E1 (B0) achievable bandwidth

**R_inf_B0 = 1240.27 GB/s** (read/triton_read/graph; median achieved GB/s of clean, l2-safe, cold, graph-mode reads with >= 960 MiB (10x L2); best read implementation).

**Probe tau = 1.70 us** (95% CI 1.41 to 1.85), fitted R 1263.2 GB/s, B_half 2.046 MiB, rms residual 4.6% (read/triton_read/graph).

### Cold plateaus (>= 10x L2)

| op/impl/mode | median GB/s | min | max | n |
|---|---|---|---|---|
| copy/torch_copy_/eager | 1106.71 | 1106.17 | 1107.31 | 4 |
| copy/torch_copy_/graph | 1112.31 | 1111.04 | 1115.34 | 4 |
| copy/torch_copy_/isolated | 1106.39 | 1106.13 | 1107.18 | 4 |
| read/torch_sum/eager | 1233.53 | 1227.95 | 1233.71 | 3 |
| read/torch_sum/graph | 1234.10 | 1228.41 | 1234.18 | 3 |
| read/torch_sum/isolated | 1230.36 | 1221.18 | 1231.57 | 3 |
| read/triton_read/eager | 1239.58 | 1237.70 | 1240.52 | 3 |
| read/triton_read/graph | 1240.27 | 1238.56 | 1240.62 | 3 |
| read/triton_read/isolated | 1235.23 | 1229.06 | 1237.88 | 3 |
| write/torch_fill_/eager | 1233.47 | 1233.20 | 1233.67 | 3 |
| write/torch_fill_/graph | 1233.22 | 1233.22 | 1233.32 | 3 |
| write/torch_fill_/isolated | 1233.75 | 1233.58 | 1235.25 | 3 |

### Fits t = tau + B / R (cold, l2-safe; weighted LS, Theil-Sen cross-check, bootstrap 95% CI)

Fits with rms relative residual above 5% are marked `misfit`: the single-tau model does not describe that op.

| op/impl/mode | tau us | tau CI95 | R_inf GB/s | R CI95 | B_half MiB | R^2 | rms rel resid | Theil-Sen tau | Theil-Sen R |
|---|---|---|---|---|---|---|---|---|---|
| copy/torch_copy_/eager | 1.86 | -0.14 to 2.73 | 1216.5 | 1112.7 to 1345.3 | 2.160 | 0.98995 | 17.8% misfit | -0.47 | 1107.3 |
| copy/torch_copy_/graph | 0.83 | -0.04 to 0.94 | 1163.1 | 1117.0 to 1213.0 | 0.917 | 0.99782 | 7.0% misfit | -0.83 | 1112.9 |
| copy/torch_copy_/isolated | 5.97 | 3.12 to 7.42 | 1281.6 | 1146.6 to 1520.9 | 7.292 | 0.97716 | 19.6% misfit | -1.27 | 1109.0 |
| read/torch_sum/eager | 6.32 | 5.48 to 8.01 | 1259.1 | 1231.6 to 1328.4 | 7.592 | 0.99957 | 14.3% misfit | 5.66 | 1236.6 |
| read/torch_sum/graph | 6.40 | 5.52 to 8.21 | 1264.9 | 1236.1 to 1338.4 | 7.723 | 0.99937 | 14.3% misfit | 5.65 | 1237.8 |
| read/torch_sum/isolated | 11.87 | 10.75 to 14.03 | 1253.7 | 1230.6 to 1311.0 | 14.196 | 0.99975 | 10.9% misfit | 10.46 | 1237.8 |
| read/triton_read/eager | 4.38 | 3.09 to 5.24 | 1347.7 | 1268.9 to 1483.9 | 5.623 | 0.99238 | 14.2% misfit | 1.72 | 1243.2 |
| read/triton_read/graph | 1.70 | 1.41 to 1.85 | 1263.2 | 1242.3 to 1288.5 | 2.046 | 0.99962 | 4.6% | 1.35 | 1241.3 |
| read/triton_read/isolated | 10.45 | 9.42 to 11.19 | 1265.5 | 1245.4 to 1297.2 | 12.609 | 0.99957 | 5.6% misfit | 9.17 | 1243.1 |
| write/torch_fill_/eager | 2.02 | 0.88 to 2.66 | 1379.3 | 1263.8 to 1569.0 | 2.656 | 0.98625 | 18.7% misfit | 0.06 | 1234.0 |
| write/torch_fill_/graph | 0.48 | 0.16 to 0.56 | 1272.6 | 1237.0 to 1313.7 | 0.583 | 0.99882 | 6.1% misfit | -0.24 | 1233.5 |
| write/torch_fill_/isolated | 6.10 | 3.51 to 7.39 | 1562.0 | 1305.1 to 2131.5 | 9.082 | 0.94604 | 25.2% misfit | -2.15 | 1245.8 |

### Hot (L2) behaviour, graph mode

| op/impl | peak GB/s | at buffer size | falls off at |
|---|---|---|---|
| copy/torch_copy_ | 5301.3 | 32 MiB | 128 MiB |
| read/torch_sum | 4092.7 | 64 MiB | 128 MiB |
| read/triton_read | 5631.4 | 64 MiB | 128 MiB |
| write/torch_fill_ | 3299.0 | 64 MiB | 128 MiB |

## Canary

- reference 2026-11-18T22:53:19+05:30: 1127.05 GB/s, CV 0.06%
- per-cell canary over clean cells: median 1125.91 GB/s, CV 0.46%, range 1102.36 to 1127.16 (n=720)

## Telemetry (clean cells)

- SM clock median per cell: {'min': 2377.0, 'median': 2587.0, 'max': 2595.0}
- max temperature: 73 C
- clock-event reasons seen: ['sw_power_cap']

## Plots

- [e1_cold_bandwidth](e1_cold_bandwidth.png)
- [e1_hot_vs_cold](e1_hot_vs_cold.png)
- [e1_fit](e1_fit_residuals.png)

Files: `fits.json`, `cells.csv` (clean cells), `unclean.csv` (contaminated / failed / exhausted).
