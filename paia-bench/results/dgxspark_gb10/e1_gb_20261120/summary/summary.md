# Summary: e1_gb_20261120

Cells: 360 total; clean 360

Schema v2: 5 allocations per cell; spread of per-allocation medians (max - min) / median: median 0.68%, p90 5.97%, max 30.23%.

Clean cells flagged noisy (CV > 3%): 238. With the tail-insensitive robust CV (IQR/1.349/median): 40 above 3%, median 0.84%.

## E1 (B0) achievable bandwidth

**R_inf_B0 = 255.85 GB/s** (read/torch_sum/graph; median achieved GB/s of clean, l2-safe, cold, graph-mode reads with >= 240 MiB (10x L2); best read implementation).

**Probe tau = 1.83 us** (95% CI 1.44 to 1.94), fitted R 255.9 GB/s, B_half 0.446 MiB, rms residual 2.3% (read/triton_read/graph).

### Cold plateaus (>= 10x L2)

| op/impl/mode | median GB/s | min | max | n |
|---|---|---|---|---|
| copy/torch_copy_/eager | 234.66 | 231.28 | 242.85 | 6 |
| copy/torch_copy_/graph | 245.24 | 231.90 | 250.09 | 6 |
| copy/torch_copy_/isolated | 234.52 | 230.69 | 242.41 | 6 |
| read/torch_sum/eager | 254.95 | 243.20 | 255.87 | 5 |
| read/torch_sum/graph | 255.85 | 248.34 | 256.19 | 5 |
| read/torch_sum/isolated | 252.28 | 243.82 | 255.61 | 5 |
| read/triton_read/eager | 254.79 | 244.25 | 255.91 | 5 |
| read/triton_read/graph | 253.96 | 247.17 | 256.29 | 5 |
| read/triton_read/isolated | 251.77 | 244.22 | 253.90 | 5 |
| write/torch_fill_/eager | 196.69 | 196.35 | 196.83 | 5 |
| write/torch_fill_/graph | 196.76 | 196.66 | 196.87 | 5 |
| write/torch_fill_/isolated | 196.62 | 195.86 | 196.81 | 5 |

### Fits t = tau + B / R (cold, l2-safe; weighted LS, Theil-Sen cross-check, bootstrap 95% CI)

Fits with rms relative residual above 5% are marked `misfit`: the single-tau model does not describe that op.

| op/impl/mode | tau us | tau CI95 | R_inf GB/s | R CI95 | B_half MiB | R^2 | rms rel resid | Theil-Sen tau | Theil-Sen R |
|---|---|---|---|---|---|---|---|---|---|
| copy/torch_copy_/eager | 3.18 | 3.12 to 3.52 | 233.9 | 231.3 to 236.9 | 0.711 | 0.99836 | 1.7% | 6.92 | 234.2 |
| copy/torch_copy_/graph | 1.34 | 1.13 to 1.70 | 238.2 | 233.9 to 242.7 | 0.304 | 0.99710 | 2.8% | 11.08 | 239.1 |
| copy/torch_copy_/isolated | 7.94 | 6.56 to 8.49 | 236.9 | 233.2 to 240.8 | 1.795 | 0.99939 | 3.3% | 11.87 | 235.0 |
| read/torch_sum/eager | 7.08 | 5.77 to 12.02 | 256.8 | 250.2 to 272.8 | 1.735 | 0.99729 | 15.3% misfit | 7.23 | 253.7 |
| read/torch_sum/graph | 7.52 | 6.23 to 12.02 | 257.9 | 251.8 to 273.1 | 1.850 | 0.99872 | 13.9% misfit | 8.04 | 256.4 |
| read/torch_sum/isolated | 13.72 | 12.00 to 18.10 | 256.5 | 250.7 to 267.9 | 3.356 | 0.99745 | 10.9% misfit | 13.15 | 255.3 |
| read/triton_read/eager | 4.62 | 3.09 to 5.57 | 259.6 | 252.0 to 268.2 | 1.144 | 0.99703 | 7.3% misfit | 4.92 | 255.6 |
| read/triton_read/graph | 1.83 | 1.44 to 1.94 | 255.9 | 252.9 to 258.7 | 0.446 | 0.99889 | 2.3% | 2.72 | 254.3 |
| read/triton_read/isolated | 11.13 | 9.60 to 12.24 | 255.9 | 251.0 to 261.2 | 2.715 | 0.99842 | 5.1% misfit | 9.58 | 254.3 |
| write/torch_fill_/eager | 3.00 | 2.78 to 3.48 | 195.6 | 194.1 to 197.1 | 0.560 | 0.99995 | 2.6% | 3.54 | 196.8 |
| write/torch_fill_/graph | 0.65 | 0.61 to 0.86 | 195.9 | 194.9 to 197.1 | 0.121 | 0.99997 | 1.3% | 0.61 | 196.8 |
| write/torch_fill_/isolated | 7.37 | 5.81 to 8.47 | 199.1 | 195.5 to 202.6 | 1.399 | 0.99985 | 5.5% misfit | 6.91 | 196.9 |

### Hot (L2) behaviour, graph mode

| op/impl | peak GB/s | at buffer size | falls off at |
|---|---|---|---|
| copy/torch_copy_ | 1279.9 | 4 MiB | 32 MiB |
| read/torch_sum | 1087.1 | 16 MiB | 32 MiB |
| read/triton_read | 1553.8 | 16 MiB | 32 MiB |
| write/torch_fill_ | 763.2 | 4 MiB | 32 MiB |

## Canary

- reference 2026-11-20T16:02:50+05:30: 250.76 GB/s, CV 0.60%
- per-cell canary over clean cells: median 248.45 GB/s, CV 0.64%, range 237.34 to 249.15 (n=720)

## Telemetry (clean cells)

- SM clock median per cell: {'min': 2171, 'median': 2190.0, 'max': 2190}
- max temperature: 58 C
- clock-event reasons seen: none

## Plots

- [e1_cold_bandwidth](e1_cold_bandwidth.png)
- [e1_hot_vs_cold](e1_hot_vs_cold.png)
- [e1_fit](e1_fit_residuals.png)

Files: `fits.json`, `cells.csv` (clean cells), `unclean.csv` (contaminated / failed / exhausted).
