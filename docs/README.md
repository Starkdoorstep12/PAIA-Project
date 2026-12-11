# Fused low-precision GEMV kernels for batch-1 LLM decode on Blackwell

**Vedant Tejas** and Manit Roy · IIIT Hyderabad · course project, Programming AI Accelerators

**Code:** [GitHub repository](https://github.com/Starkdoorstep12/paia-project) · **Slides:** [presentation](https://drive.google.com/file/d/1MEMIrJfRWzM2ZHich7xz_lreZtu3IhrV/view?usp=sharing) · **Video:** [10-minute talk](https://iiithydresearch-my.sharepoint.com/:v:/g/personal/saket_vempaty_research_iiit_ac_in/IQAMEQWEl5_NT69DOCkO_xn4AZouGrpkhYEyXNhMLvHWwGM?e=hXfuiC&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJTdHJlYW1XZWJBcHAiLCJyZWZlcnJhbFZpZXciOiJTaGFyZURpYWxvZy1MaW5rIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXcifX0%3D)

## In one paragraph

Generating text for one user at a time (batch 1) is limited by how many bytes of weights the GPU must read for every token. We wrote fused GPU kernels for 16-bit (BF16), 8-bit (FP8) and 4-bit (INT4) weights that read those bytes at close to the measured memory ceiling, so smaller weights turn into proportionally faster tokens. On two NVIDIA Blackwell GPUs, our INT4 decode is **3.0 to 3.6× faster (GB10) and 1.9 to 2.6× faster (RTX PRO 5000)** than the standard cuBLAS BF16 loop, 6 to 16% ahead of Marlin, and uses **3.3× less energy per token** on GB10.

![Speed-up over cuBLAS BF16](fig1_speedup.png)

*Figure 1. Whole-token decode speed of our kernels relative to the cuBLAS BF16 loop, four models, context 2048.*

## The problem

During decoding, each layer multiplies a weight matrix by one vector. This operation is a GEMV (general matrix-vector product). Each weight is used once and does about one multiply-add, so the GPU spends its time waiting for memory, not computing. Time per token is therefore roughly the bytes read divided by memory bandwidth. Halving the bytes (FP8) or quartering them (INT4) should speed decoding up by about the same factor. The ideal INT4 gain is 3.88× once the 16-bit scale stored for every 128 weights is counted (16 bits divided by 4.125 bits).

A kernel only delivers that gain if it keeps enough memory loads in flight to hide latency and decodes the weights without extra memory traffic. That is what we built and measured.

## Approach

**Kernel design.** One fused GEMV kernel per format; the same pattern serves all three.

1. A warp (32 threads) owns R rows of the weight matrix.
2. Each thread issues 16-byte loads, U of them in flight at once, so R × U loads are outstanding per thread.
3. FP8 (one scale per row, "row-wise") or INT4 (one 16-bit scale per group of 128 weights, "g128", symmetric around zero) is decoded to float in registers, with no repacking in memory.
4. Products are accumulated in fp32 and the warp reduces with shuffles: no shared memory and no atomics.
5. One BF16 value is stored per row.

R, U and the warps per block are tuned per matrix shape. Activations stay BF16 (this is "W8A16" and "W4A16": 8- or 4-bit weights, 16-bit activations), so there is no activation-quantisation step in the loop.

**Whole-token measurement.** Kernel speed is not token speed, so we time a full decode step as one CUDA graph: every layer, KV-cache attention, norms and the output layer (lm_head). We run 64 steps × 5 repeats at contexts 128, 512, 2048 and 4096 on four models (Llama 3B and 8B, Qwen 7B and 14B).

**Baselines.** cuBLAS (plain and padded), `_scaled_mm` and CUTLASS for FP8, Marlin and tinygemm for INT4, and vLLM 0.11 as an outside reference.

**Clean measurements.** The memory ceiling B0 is measured, not taken from the data sheet: 255.9 GB/s on GB10 (spec 273) and 1,240 GB/s on the RTX PRO 5000. Each step has an idle-GPU gate and a bandwidth probe before and after, with up to three attempts.

## Results

### Speed

| Comparison | GB10 | RTX PRO 5000 |
|---|---|---|
| INT4 vs cuBLAS BF16 loop | 3.00 to 3.61× | 1.93 to 2.60× |
| FP8 vs cuBLAS BF16 loop | 1.87 to 2.22× | 1.52 to 1.77× |
| INT4 vs Marlin | 1.09 to 1.16× | 1.06 to 1.11× |
| INT4 vs tinygemm | 1.11 to 1.16× | 1.02 to 1.07× |
| FP8 vs `_scaled_mm` | 1.24 to 1.31× | 1.19 to 1.26× |
| FP8 vs CUTLASS | n/a (does not run on sm_121) | 1.43 to 1.44× (7B, 8B) |
| BF16 vs padded cuBLAS | 1.05 to 1.07× | 1.08 to 1.10× |

INT4 reaches 79.0 tokens/s (Llama 3B) down to 23.9 tokens/s (Qwen 14B) on GB10, and 249.4 down to 93.9 tokens/s on the RTX PRO 5000. The margin over Marlin holds from context 128 to 4096 (1.11 to 1.13× on GB10, 1.07 to 1.08× on RTX). Our BF16 loop is within 0.4 to 1.6% of vLLM on GB10, so the cuBLAS comparison is a fair outside reference.

### How close to the hardware limit

Per kernel, ours runs at 94 to 103% of B0 on GB10 and 83 to 99% on the RTX PRO 5000. Nsight Compute shows DRAM reads equal to the weight bytes for every kernel on the RTX. For a whole Llama-3.1-8B token (context 128), ours reaches 90% (BF16), 88% (FP8) and 84% (INT4) of B0 on GB10. On the RTX PRO 5000 the GEMV time alone is at 92.5% (INT4), 96.5% (FP8) and 98.4% (BF16) of B0; the other 1.7 ms per token is fixed work (attention, norms, launches) that does not shrink with the weights.

### Energy

![Energy per token](fig2_energy.png)

*Figure 2. Energy per token, Llama-3.1-8B, context 512. NVML GPU board power only.*

INT4 uses 3.3× less energy than the cuBLAS loop on GB10 (2.4× on RTX) and is level with Marlin. FP8 is 14% (GB10) and 7% (RTX) below `_scaled_mm`.

### Output layer precision

With an INT4 body on GB10, keeping lm_head in BF16 gives 46.0 tokens/s (3.32× over cuBLAS). Quantising it to FP8 gives 50.8 tokens/s (3.62×) with nearly no accuracy cost, and INT4 gives 53.5 tokens/s (3.78×). Headline numbers use the BF16 head; FP8 is the sensible middle.

### Batch size

Library kernels (Marlin) cost the same for batch 1 to 8; ours runs the batch-1 kernel M times. Our edge over Marlin therefore covers batch 1 (layer time 0.454 ms vs 0.495 ms on GB10), and we still beat the cuBLAS BF16 loop up to batch 4. A multi-batch kernel is the natural next step.

## Accuracy

![Perplexity by format](fig3_perplexity.png)

*Figure 3. WikiText-2 perplexity change relative to BF16 (2048-token windows; BF16 perplexity: Qwen 6.85, Llama 6.24). Perplexity measures how well a model predicts real text; lower is better.*

- FP8 W8A16 (ours) changes perplexity by +0.3 to +0.5% with the head in BF16, and +0.5 to +1.4% with every layer quantised. A cross-check with lm-eval agrees (word perplexity +0.4% and +0.5%; Winogrande within noise).
- INT4 g128 symmetric (ours) is plain round-to-nearest, which gives +8% (Qwen) and +12.5% (Llama) with the head in BF16. This table measures the number format; calibrated INT4 (GPTQ, AWQ) is the standard way to tighten it.
- Kernel correctness: per-operation error is 0.1 to 0.4% against a 2% gate, and Llama end-to-end decoding matches its reference (FP8 top-1 agreement 1.000).

## Take-aways

1. **At batch 1, decode speed is the bytes read per token.** The gain comes from the smaller weights; the kernel's job is to stay at the memory ceiling.
2. **Measure the ceiling.** GB10 reads at 255.9 GB/s, not the 273 GB/s on the data sheet; percentages against the spec would understate every kernel.
3. **Kernel speed is not token speed.** About 1.7 ms of fixed per-token work caps the RTX INT4 token, so the next gains are in attention, norms and launch overhead.
4. **Shared GPUs contaminate benchmarks.** Idle gates, bandwidth probes and repeats keep the numbers clean.

## Scope and next steps

Measured: Llama and Qwen models from 3B to 14B, batch 1 (plus batch 1 to 8 layer timings), two Blackwell GPUs. Next: a multi-batch kernel, calibrated INT4 with perplexity through our own kernels, models beyond 14B, a W8A8 kernel, and a llama.cpp batch-1 comparison.

## Reproduce

Build and run instructions are in the repository README: https://github.com/Starkdoorstep12/paia-project
