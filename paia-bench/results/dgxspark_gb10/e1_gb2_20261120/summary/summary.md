# Summary: e1_gb2_20261120

Cells: 360 total; clean 360

Schema v2: 5 allocations per cell; spread of per-allocation medians (max - min) / median: median 0.75%, p90 5.79%, max 24.62%.

Clean cells flagged noisy (CV > 3%): 234. With the tail-insensitive robust CV (IQR/1.349/median): 38 above 3%, median 0.85%.

## E1 (B0) achievable bandwidth

**R_inf_B0 = 254.78 GB/s** (read/torch_sum/graph; median achieved GB/s of clean, l2-safe, cold, graph-mode reads with >= 240 MiB (10x L2); best read implementation).

**Probe tau = 1.62 us** (95% CI 1.54 to 1.76), fitted R 254.2 GB/s, B_half 0.393 MiB, rms residual 1.3% (read/triton_read/graph).

### Cold plateaus (>= 10x L2)

| op/impl/mode | median GB/s | min | max | n |
|---|---|---|---|---|
| copy/torch_copy_/eager | 234.69 | 229.55 | 241.28 | 6 |
| copy/torch_copy_/graph | 245.03 | 230.39 | 249.13 | 6 |
| copy/torch_copy_/isolated | 234.24 | 229.60 | 241.44 | 6 |
| read/torch_sum/eager | 255.19 | 244.72 | 255.48 | 5 |
| read/torch_sum/graph | 254.78 | 249.30 | 255.88 | 5 |
| read/torch_sum/isolated | 251.16 | 244.63 | 254.53 | 5 |
| read/triton_read/eager | 254.06 | 244.44 | 254.82 | 5 |
| read/triton_read/graph | 254.10 | 247.11 | 255.61 | 5 |
| read/triton_read/isolated | 252.78 | 245.17 | 253.52 | 5 |
| write/torch_fill_/eager | 196.69 | 196.36 | 196.84 | 5 |
| write/torch_fill_/graph | 196.77 | 196.54 | 196.80 | 5 |
| write/torch_fill_/isolated | 196.62 | 195.87 | 196.81 | 5 |

### Fits t = tau + B / R (cold, l2-safe; weighted LS, Theil-Sen cross-check, bootstrap 95% CI)

Fits with rms relative residual above 5% are marked `misfit`: the single-tau model does not describe that op.

| op/impl/mode | tau us | tau CI95 | R_inf GB/s | R CI95 | B_half MiB | R^2 | rms rel resid | Theil-Sen tau | Theil-Sen R |
|---|---|---|---|---|---|---|---|---|---|
| copy/torch_copy_/eager | 3.22 | 3.08 to 3.34 | 234.3 | 232.1 to 236.7 | 0.720 | 0.99897 | 1.4% | 7.27 | 234.5 |
| copy/torch_copy_/graph | 1.39 | 1.29 to 1.95 | 236.8 | 232.3 to 241.6 | 0.314 | 0.99683 | 2.9% | 8.27 | 235.0 |
| copy/torch_copy_/isolated | 7.95 | 6.66 to 8.46 | 236.7 | 233.2 to 240.1 | 1.795 | 0.99955 | 3.1% | 10.67 | 234.4 |
| read/torch_sum/eager | 7.13 | 5.84 to 12.04 | 257.6 | 251.2 to 273.4 | 1.751 | 0.99715 | 15.2% misfit | 7.65 | 255.6 |
| read/torch_sum/graph | 7.98 | 6.35 to 12.10 | 259.8 | 253.9 to 274.3 | 1.977 | 0.99832 | 13.3% misfit | 7.57 | 255.1 |
| read/torch_sum/isolated | 13.71 | 12.10 to 18.27 | 255.4 | 250.1 to 266.6 | 3.340 | 0.99803 | 10.9% misfit | 12.59 | 253.9 |
| read/triton_read/eager | 4.79 | 3.47 to 5.59 | 258.9 | 252.4 to 266.4 | 1.183 | 0.99736 | 6.1% misfit | 3.73 | 255.0 |
| read/triton_read/graph | 1.62 | 1.54 to 1.76 | 254.2 | 252.2 to 255.9 | 0.393 | 0.99926 | 1.3% | 1.83 | 254.4 |
| read/triton_read/isolated | 11.17 | 9.76 to 12.16 | 256.0 | 251.5 to 261.3 | 2.728 | 0.99853 | 4.6% | 10.21 | 254.1 |
| write/torch_fill_/eager | 3.00 | 2.78 to 3.48 | 195.6 | 194.1 to 197.1 | 0.560 | 0.99995 | 2.6% | 3.47 | 196.8 |
| write/torch_fill_/graph | 0.65 | 0.60 to 0.86 | 195.9 | 194.8 to 197.0 | 0.121 | 0.99997 | 1.3% | 0.71 | 196.8 |
| write/torch_fill_/isolated | 7.41 | 5.88 to 8.48 | 199.0 | 195.5 to 202.3 | 1.406 | 0.99986 | 5.3% misfit | 6.68 | 196.9 |

### Hot (L2) behaviour, graph mode

| op/impl | peak GB/s | at buffer size | falls off at |
|---|---|---|---|
| copy/torch_copy_ | 1275.0 | 4 MiB | 16 MiB |
| read/torch_sum | 1092.6 | 16 MiB | 32 MiB |
| read/triton_read | 1698.7 | 16 MiB | 32 MiB |
| write/torch_fill_ | 781.9 | 4 MiB | 32 MiB |

## Canary

- reference 2026-11-20T19:07:53+05:30: 249.68 GB/s, CV 0.33%
- per-cell canary over clean cells: median 247.19 GB/s, CV 0.59%, range 236.99 to 247.99 (n=720)

## Telemetry (clean cells)

- SM clock median per cell: {'min': 2164.0, 'median': 2190.0, 'max': 2190}
- max temperature: 59 C
- clock-event reasons seen: none

## Plots

- [e1_cold_bandwidth](e1_cold_bandwidth.png)
- [e1_hot_vs_cold](e1_hot_vs_cold.png)
- [e1_fit](e1_fit_residuals.png)

Files: `fits.json`, `cells.csv` (clean cells), `unclean.csv` (contaminated / failed / exhausted).
