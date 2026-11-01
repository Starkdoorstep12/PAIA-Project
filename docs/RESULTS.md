# PAIA Results (living document)

What we have measured so far, the numbers of record, and where the evidence lives. Detailed reasoning, caveats and
surprises are in `paia-bench/findings.md`; the chronological story is in `docs/PROGRESS.md`; what comes next is in
`docs/PLAN.md`. Update this file whenever a phase produces results of record.

Last updated: 2026-11-01 (gated RTX 6000 Ada runs added). The GB10 sections below are unchanged since 2026-10-22; GB10 E4 (two sessions)
lives on branch `p2/e4-results`, which has an unrelated history and is not merged into main.

## Status by experiment

| Experiment | GB10 (DGX Spark, P2) | RTX PRO 5000 Blackwell (P3) |
|---|---|---|
| E0 fingerprint + selfcheck | done (`phase0_20261016`) | done (`paia-results/rtxpro5000bw/env_20261016`) |
| E1 bandwidth ceiling (B0) | **done, schema v2, 2 sessions** (`e1v2_s1`, `e1v2_s2`) | preliminary: 80 of 360 cells, schema v1, different stack |
| E2 cuBLAS BF16 GEMV | **done, schema v2, 2 sessions** (`e2v2_s1`, `e2v2_s2`) | not started |
| E3 Nsight Compute | focused: v6 vs v7 GEMV (`e3_ncu_gemv_variants`); byte-match check done in Phase 0 | counters accessible; not run |
| E4 library FP8 / INT4 | **done, schema v2, 2 sessions** (`e4_s1`, `e4_s2`; on branch `p2/e4-results`, not on main) | not started (no vLLM, so no Marlin) |
| E5 whole-token decode | feasibility only (vLLM Llama-8B eager and graph decode; nsys works) | not started |

Results of record live under `paia-bench/results/dgxspark_gb10/<session>/summary/` (`summary.md`, `fits.json`,
`cells.csv`, plots). v1 sessions (`s1_20261016`, `s2_20261018`, `e2s1_20261019`, `e2s2_20261019`) are kept for the record
but superseded by v2. `debug_*` sessions are never results (git-ignored).

## E1: bandwidth ceiling and per-op cost (GB10, schema v2)

| Quantity | e1v2_s1 | e1v2_s2 |
|---|---|---|
| **R_inf_B0** (cold graph-mode read, >= 10x L2, median across allocations) | **239.0 GB/s** | **239.5 GB/s** |
| as % of 273 GB/s spec | 87.5% | 87.7% |
| **probe tau** (single-kernel Triton read, graph mode) | **1.70 us** [1.50, 1.80] | **1.66 us** [1.40, 1.76] |
| probe tau, eager / isolated | 4.85 / 11.31 us | 4.66 / 11.43 us |
| **B_half** (graph) | **0.39 MiB** | 0.38 MiB |
| copy plateau (2 B counted) / write (fill) plateau | 240.2 / 196.4 GB/s | 241.8 / 196.8 GB/s |
| hot L2 peak (Triton read) | 1407 GB/s at 16 MiB | 1520 GB/s at 16 MiB |
| L2 falloff | between 16 and 32 MiB (L2 = 24 MiB) | same |

- Writes are the slow direction on LPDDR5x (fill 0.81x read).
- Bandwidth is about 4% higher at <= 100 MiB footprints than at GiB scale (open question; TLB reach suspected).
- torch `sum` is not a valid tau probe (launch config changes with size); the Triton probe defines tau.

## E2: cuBLAS BF16 GEMV (GB10, schema v2)

Graph mode, M = 1, % of B0 (239.25 GB/s), mean of the two v2 sessions:

| Shape | Llama-3.1-8B | Qwen2.5-7B | cuBLAS kernel |
|---|---|---|---|
| q_proj | 70.6% | 67.9% | gemvx v6 |
| k_proj / v_proj | 70.7% / 68.6% | 87.0% / 87.1% | Llama v6, Qwen v7 |
| o_proj | 69.2% | 68.8% | v6 |
| qkv_fused | 70.3% | 69.5% | v6 |
| gate_proj / up_proj | 97.8% / 97.9% | 71.1% / 71.0% | Llama v7, Qwen v6 |
| down_proj | 96.5% | 96.7% | v7 |
| gate_up_fused | 98.4% | 71.5% | Llama v7, Qwen v6 |
| lm_head | 73.1% | 72.3% | v7 (slow regime at very large N) |

- **13 of 20 real shapes run at about 70% of B0.** 11 of them use `gemvx` v6; the 2 lm_heads use v7 in its slow large-N regime.
- **Per-kernel fits (graph):** v6 tau 0.38 us (CI includes 0), R_inf 167.8 GB/s (1.9% residual): the loss is per byte,
  not per op. v7 about 226 to 235 GB/s.
- **Exposed launch cost** (tau_eager - tau_graph): about 2 us (K = 4096) to 3.5 us (K = 14336); isolated - graph about 8 to 11 us.
- **M sweep:** from M = 2 cuBLAS switches to an sm80 CUTLASS GEMM; on the v6 shapes and lm_heads t(M=2..16) is 0.71 to
  0.82x t(M=1). Qwen k/v_proj at M >= 2 (split-K GEMM) is 1.2x slower.
- **Per-token cost** (GEMVs only, graph mode, from per-op times): Llama 70.3 ms vs 62.7 ms at B0 (+12%); Qwen 77.2 ms vs
  59.1 ms (+30%).
- cuBLAS dispatched a GEMV kernel (`gemvx`) for every real shape at M = 1 (none chose a GEMM).

## E3: why cuBLAS v6 is slow (GB10, Nsight Compute)

| | v6 (Llama q, Qwen gate) | v7 (Llama gate, down) |
|---|---|---|
| block | 64 threads (16 x 4) | 128 threads (32 x 4) |
| registers / occupancy | 164 / 25% (12 of 48 warps) | 164 / 25% |
| DRAM fills / weight bytes | 1.00 | 1.00 |
| long-scoreboard stall cycles per issue | 29 to 32 | 17 to 20 |
| issue active | 4.9% | 6.0 to 6.7% |

Same bytes, same register-limited occupancy, but v6's 16-lane rows keep about half the bytes in flight per warp, so it
waits on memory and loses about 30%. Byte accounting works on GB10 via `lts__d_sectors_fill_sysmem` x 32 B (no `dram__*`
metrics exist on GB10); measured/expected bytes = 1.00 to 1.002.

## Measurement quality (GB10)

- Cross-session agreement (v2): E2 median |diff| 0.27% (8 of 218 cells > 3%); E1 0.38% (outliers are hot L2-edge cells).
- Variance between allocations is real on GB10 (up to 6% for an 8 MiB GEMV across fresh allocations), which is why schema
  v2 measures 5 allocations per cell.
- Our monitor does not bias medians (< 0.2% in a controlled test); cold cells are truly cold (ncu DRAM fills = bytes).
- Canary reference about 238 to 244 GB/s with CV 0.2 to 0.8%; in-session canary runs about 1.3% below its reference.
- SM clock 2177 to 2190 MHz in every cell (max 3003); no throttle reasons; max 61 C.

## RTX 6000 Ada (turing cluster, gated harness, 2026-10-31 to 2026-11-01)

One NVIDIA RTX 6000 Ada (node01, ECC off, 960 GB/s spec), the same physical card for every session below (`results/rtx6000ada/card_vt_20261031.txt`;
the Slurm scripts exit 6 on a different card). Two passes of each session, date tag 20261031, all under `paia-bench/results/rtx6000ada/`.
Our kernels are the ones in `src/paia_gemv` with the variants chosen by the tune step (`src/tuned/rtx6000ada.json`).

| Experiment | Sessions | State |
|---|---|---|
| E1 bandwidth ceiling | `e1_vt1`, `e1_vt2` | done; **B0 = 891.7 GB/s** (92.9% of spec) |
| E2 cuBLAS BF16 | `e2_vt1`, `e2_vt2` | done |
| Our BF16 / FP8 W8A16 / INT4 W4A16 kernels | `s1_vt*`, `s3_vt*`, `s4_vt*` | done (harness phase `s4` is our INT4 kernel, not the guide's "S4" fusion step) |
| E4 torch-native baselines (`_scaled_mm` FP8, tinygemm INT4) | `e4_vt1`, `e4_vt2` | done |
| E4 vLLM baselines (CUTLASS FP8, Marlin INT4, `_full` variants) | `e4v_vt1`, `e4v_vt2` | done, separate venv (torch 2.8.0, vLLM 0.11.0) |
| E3 Nsight Compute, E5 whole-token decode | none | not run on Ada |

Provenance: `compare_quant_vt_20261031_with_vllm.txt` is the table below (all four E4 groups, both passes, median over passes);
`compare_quant_vt_20261031_pass1_from_log.txt` and `compare_quant_vt_20261031_after_pass2.txt` give the per-pass tables.

### Baselines

| Name | Definition |
|---|---|
| B0 | bytes moved / 891.7 GB/s; the E1 cold-read plateau at >= 960 MiB (10x the 96 MiB L2), Triton read, graph mode |
| BF16 baseline | cuBLAS through `F.linear` (`cublas_f_linear`) |
| FP8 baselines | `torch._scaled_mm`, per-tensor scales (`torch_scaled_mm_fp8_pt`, torch 2.11); vLLM CUTLASS row-wise (`vllm_cutlass_fp8_rw`, vLLM 0.11.0) |
| INT4 baselines | tinygemm (`tinygemm_int4_g128`, asymmetric, 4.25 bits per weight, 3807 MiB per Llama token); Marlin (`marlin_int4_g128`, symmetric uint4b8, same bytes as ours at 3695 MiB, so the format-matched baseline) |
| Controls | `ours_int4_naive` (one 128 B load in flight per warp), `ours_int4_unfused` (dequantize to BF16, then GEMV) |

Per-token time = (qkv_fused + o_proj + gate_up_fused + down_proj) x layers (32 Llama, 28 Qwen) + lm_head, M = 1, graph mode, median over the two passes.
"% of ideal" = bytes / B0 / measured time.

### Per-token GEMV time (graph, M = 1)

| Llama-3.1-8B | ms/token | % of ideal | vs cuBLAS BF16 | MiB |
|---|---|---|---|---|
| cuBLAS BF16 | 17.15 | 98.2 | 1.00x | 14319 |
| **ours BF16** | **17.01** | 99.0 | 1.01x | 14319 |
| torch `_scaled_mm` FP8 | 9.18 | 91.7 | 1.87x | 7161 |
| vLLM CUTLASS FP8 | 9.03 | 93.3 | 1.90x | 7166 |
| **ours FP8 W8A16** | **8.58** | 98.3 | 2.00x | 7167 |
| tinygemm INT4 | 4.72 | 94.9 | 3.64x | 3807 |
| Marlin INT4 | 4.79 | 90.7 | 3.58x | 3695 |
| **ours INT4 fused** | **4.36** | 99.7 | 3.94x | 3695 |
| ours INT4 naive (control) | 5.85 | 74.2 | 2.93x | 3695 |
| ours INT4 unfused (control) | 32.40 | 13.4 | 0.53x | 3695 |

| Qwen2.5-7B | ms/token | % of ideal | vs cuBLAS BF16 | MiB |
|---|---|---|---|---|
| cuBLAS BF16 | 16.18 | 98.0 | 1.00x | 13490 |
| **ours BF16** | **16.00** | 99.1 | 1.01x | 13490 |
| torch `_scaled_mm` FP8 | 8.32 | 95.3 | 1.94x | 6746 |
| vLLM CUTLASS FP8 | 8.46 | 93.8 | 1.91x | 6752 |
| **ours FP8 W8A16** | **8.06** | 98.6 | 2.01x | 6753 |
| tinygemm INT4 | 4.47 | 94.3 | 3.62x | 3587 |
| Marlin INT4 | 4.54 | 90.1 | 3.56x | 3481 |
| **ours INT4 fused** | **4.11** | 99.6 | 3.94x | 3481 |
| ours INT4 naive (control) | 5.33 | 76.8 | 3.03x | 3481 |
| ours INT4 unfused (control) | 32.74 | 12.5 | 0.49x | 3481 |

Speed of ours relative to each baseline (baseline time / our time, from the ms above):

| Format | vs library | Llama | Qwen |
|---|---|---|---|
| BF16 | cuBLAS | 1.01x | 1.01x |
| FP8 | torch `_scaled_mm` / vLLM CUTLASS | 1.07x / 1.05x | 1.03x / 1.05x |
| INT4 | tinygemm / Marlin | 1.08x / 1.10x | 1.09x / 1.10x |

The best FP8 library is CUTLASS on Llama and `_scaled_mm` on Qwen; the best INT4 library is tinygemm on both. Our FP8 and INT4 reach
2.00x / 2.01x and 3.94x over cuBLAS BF16 (bytes-ratio ideal 2.0x and 3.88x; INT4 exceeds it because cuBLAS BF16 itself runs at 98% of B0 and our INT4 at 99.7%).

### Per shape, Llama-3.1-8B (us, graph, M = 1; ratio = best library of that weight width / ours, > 1 means ours is faster)

| Kind | Layer | MiB | ours us | ours %B0 | best library | lib us | ratio |
|---|---|---|---|---|---|---|---|
| bf16 | k_proj | 8.0 | 10.44 | 90.2 | cuBLAS | 11.70 | 1.12 |
| bf16 | q_proj | 32.0 | 38.87 | 96.9 | cuBLAS | 40.25 | 1.04 |
| bf16 | qkv_fused | 48.0 | 57.74 | 97.8 | cuBLAS | 58.54 | 1.01 |
| bf16 | gate_proj | 112.0 | 133.16 | 98.9 | cuBLAS | 133.96 | 1.01 |
| bf16 | down_proj | 112.0 | 133.07 | 99.0 | cuBLAS | 134.70 | 1.01 |
| bf16 | gate_up_fused | 224.1 | 264.98 | 99.4 | cuBLAS | 265.71 | 1.00 |
| bf16 | lm_head | 1002.3 | 1179.98 | 99.9 | cuBLAS | 1180.79 | 1.00 |
| fp8 | k_proj | 4.0 | 5.97 | 79.1 | CUTLASS | 7.73 | 1.30 |
| fp8 | q_proj | 16.0 | 20.06 | 94.0 | `_scaled_mm` | 20.79 | 1.04 |
| fp8 | qkv_fused | 24.0 | 29.49 | 95.9 | `_scaled_mm` | 30.55 | 1.04 |
| fp8 | gate_proj | 56.1 | 67.12 | 98.3 | `_scaled_mm` | 69.97 | 1.04 |
| fp8 | down_proj | 56.1 | 67.43 | 97.7 | `_scaled_mm` | 71.84 | 1.07 |
| fp8 | gate_up_fused | 112.2 | 132.63 | 99.5 | CUTLASS | 137.73 | 1.04 |
| fp8 | lm_head | 501.7 | 588.22 | 100.3 | CUTLASS | 597.03 | 1.01 |
| int4 | k_proj | 2.1 | 3.72 | 65.5 | tinygemm | 5.21 | 1.40 |
| int4 | q_proj | 8.3 | 10.79 | 90.1 | tinygemm | 11.62 | 1.08 |
| int4 | qkv_fused | 12.4 | 15.64 | 93.2 | tinygemm | 16.66 | 1.07 |
| int4 | gate_proj | 28.9 | 34.38 | 98.9 | Marlin | 36.75 | 1.07 |
| int4 | down_proj | 28.9 | 34.39 | 98.9 | tinygemm | 37.38 | 1.09 |
| int4 | gate_up_fused | 57.8 | 66.11 | 102.8 | Marlin | 70.56 | 1.07 |
| int4 | lm_head | 258.6 | 295.48 | 102.9 | Marlin | 314.34 | 1.06 |

Qwen per shape: see the `## qwen25_7b` block of `compare_quant_vt_20261031_with_vllm.txt` (Qwen k_proj is the largest win: FP8 1.75x, INT4 1.62x over the best library).

What the numbers say:

- BF16 is at parity with cuBLAS (+1% per token; 1.00x on the large shapes, up to 1.12x on Llama k_proj). On Ada cuBLAS already runs at 98% of B0 per token.
- FP8 and INT4 are 3 to 10% faster per token than every library tested and reach 98 to 99.7% of B0. The gain is largest on small ops (k_proj) and at parity on the largest shapes.
- Marlin beats tinygemm on gate_proj, gate_up and lm_head; tinygemm wins the other INT4 shapes.
- Some rows exceed 100% of B0 (INT4 gate_up 102.8%, lm_head 102.9%; FP8 lm_head 100.3%), so B0 is an empirical plateau, not a hard limit. A possible cause is higher
  bandwidth at 258 to 500 MiB footprints than on the >= 960 MiB plateau; not yet tested (E1 cells at those sizes would test it).
- Control results: the naive INT4 kernel reaches 74 to 77% of ideal and the unfused one runs at 0.5x of BF16, so the fusion and the in-flight loads are what make INT4 work.

### Measurement protocol and checks

- Same gated harness as GB10: resumable atomic cell JSONs, idle gate (GPU utilization < 5%, no foreign GPU process, foreign CPU cores under a limit), canary bandwidth check before
  and after every cell, L2 rotation, 5 fresh allocations per cell, correctness gate (relative error < 2e-2) before timing. Graph mode is the compared mode.
- Correctness: every implementation is below 0.0064 relative error (gate 0.02); ours at most 0.0037.
- The 160 cells that enter the per-token numbers (20 per implementation) are all non-noisy: spread across allocations at most 0.63%, CV at most 0.48%.
- Pass 1 against pass 2: per-token differences 0.00 to 0.14% on every row except Marlin on Llama (0.53%). Over all graph cells (n = 1058) the median difference is 0.11%,
  p95 1.4%, max 11% (small-shape cells have heavy tails; per-token totals do not).
- Non-clean cells: only 140 `torch_scaled_mm_fp8_pt_full` cells per pass in `e4_vt*`, which failed because the main venv has no vLLM; they were re-run clean in `e4v_vt*`.

### Caveats

- Ada only. The gated runs of our kernels on GB10 have not been done; GB10 has gated E1, E2 and E4 only.
- Library versions: torch 2.11 for `_scaled_mm` and tinygemm; vLLM 0.11.0 on torch 2.8.0 (a separate venv) for CUTLASS FP8 and Marlin. Newer vLLM releases exist and were not tried. Libraries are used at their defaults, not tuned.
- Host load was not constant. The idle gate's foreign-CPU limit was 2 cores for the first part of E1 and E2, then 6 (commit 5cf8c7f); the `e4v` sessions ran with the limit raised
  to 24 as an uncommitted local edit (the committed value is 6). Measured foreign CPU per cell: `e4v` pass 1 mean 14.2 cores (max 19.4), pass 2 mean 6.0 (max 12.2), every other session mean <= 3.5 (max 6.0).
  Pass 1 and pass 2 of `e4v` differ in load by more than 2x and their per-token results differ by at most 0.53%, so the effect on graph-mode per-token numbers is bounded near 0.5% between 6 and 14 cores; a quiet-node run was not made.
- The canary threshold was lowered from 0.95 to 0.93 of the reference (commit 5cf8c7f). 42 E1 cells and 4 E2 cells that had ended unclean were moved to `superseded_unclean/` and re-run.
- No clock locking on the shared cluster. Eager and isolated modes in `e4v` are noisier and are not quoted.
- Variant selection (the tune step) is an ungated sweep on the same card; the quoted times come from the gated sessions.

Reproduce: `PAIA_DATE=20261031 sbatch --nodelist=node01 paia-bench/scripts/slurm_vt_rtx6000ada.sh`, then
`PAIA_DATE=20261031 sbatch --nodelist=node01 paia-bench/scripts/slurm_vt_rtx6000ada_vllm.sh` (scripts under `paia-bench/scripts/`). Table:
`cd paia-bench && python3 ../src/tools/compare_quant.py --b0 891.6955539514083 --model llama31_8b --bf16 results/rtx6000ada/e2_vt{1,2}_20261031 --lib results/rtx6000ada/e4_vt{1,2}_20261031 results/rtx6000ada/e4v_vt{1,2}_20261031 --ours results/rtx6000ada/s{1,3,4}_vt{1,2}_20261031`.

Predictions for our kernels and how they fared: `src/README.md`, last section.

## RTX PRO 5000 Blackwell (P3, preliminary, not yet comparable)

R_inf_B0 1238.8 GB/s (92% of 1344 spec), probe tau about 1.4 us (poorly constrained), B_half about 1.61 MiB (about 4x
GB10's), fill 1.00x read, copy 0.89x read. Measured in a host venv (torch 2.14.1, cuBLAS 13.1.1, Triton 3.8.0, no vLLM),
SM clock unstable under load (180 to 2595 MHz). Row-wise FP8 `_scaled_mm` is correct on sm_120 (broken on GB10's sm_121).
Details: `paia-bench/findings.md`, section "Platform rtxpro5000bw".

## Hypothesis status

"GB10 is less tau-sensitive than a fast discrete GPU": **supported so far, not confirmed.** GB10 B_half 0.39 MiB vs RTX
about 1.6 MiB, with similar tau. Needs RTX on a matched stack, a stable SM clock, and a full E1 before it can be claimed.

## Predictions vs measured (GB10)

| Quantity | Predicted (`paia-bench/predictions.md`) | Measured |
|---|---|---|
| R_inf_B0 | 225 GB/s | 239 GB/s |
| probe tau (graph) | 3.5 us | 1.7 us |
| B_half | 0.75 MiB | 0.39 MiB |
| copy / write vs read | 0.85x / 0.90x | 1.00x / 0.81x |
| hot L2 peak | about 1 TB/s | 1.4 to 1.5 TB/s |
| cuBLAS GEMV R_inf vs B0 | 90% | 70% (v6) to 98% (v7), shape dependent |
| non-GEMV dispatch at M = 1 | none | none |
