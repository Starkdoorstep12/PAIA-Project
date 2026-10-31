"""Per-token and per-shape comparison of our kernels against the baselines, from harness cell JSONs (clean, graph, M=1).
Baseline BF16 = cuBLAS F.linear (E2, impl cublas_f_linear). Baseline FP8/INT4 = the best library of that format (E4).
Ideal = bytes / B0 (B0 from E1). Medians across the sessions given for each group.
    python src/tools/compare_quant.py --b0 239.5 --model llama31_8b \
        --bf16 paia-bench/results/dgxspark_gb10/e2_vt1 --lib paia-bench/results/dgxspark_gb10/e4_vt1 \
        --ours paia-bench/results/dgxspark_gb10/s1_vt1 paia-bench/results/dgxspark_gb10/s3_vt1 paia-bench/results/dgxspark_gb10/s4_vt1
"""
import argparse, glob, json, statistics
from pathlib import Path

LAYERS = [("qkv_fused", 1), ("o_proj", 1), ("gate_up_fused", 1), ("down_proj", 1)]   # x n_layers; lm_head x 1
FMT = {"fp8": ["torch_scaled_mm_fp8_pt", "vllm_cutlass_fp8_rw"], "int4": ["tinygemm_int4_g128", "marlin_int4_g128"]}
OURS = {"bf16": "ours_bf16_gemv", "fp8": "ours_fp8_w8a16", "int4": "ours_int4_fused"}
N_LAYERS = {"llama31_8b": 32, "qwen25_7b": 28}


def load(dirs):
    """{(impl, model, layer): (median us over sessions, bytes_total, n_sessions)}"""
    acc = {}
    for d in dirs:
        for f in glob.glob(str(Path(d) / "cells" / "*.json")):
            c = json.load(open(f))
            if c.get("status") != "clean" or c.get("timing_mode") != "graph" or not c.get("median_us"):
                continue
            if c["shape"]["M"] != 1 or c["model"] not in N_LAYERS:
                continue
            acc.setdefault((c["impl"], c["model"], c["layer_name"]), []).append((c["median_us"], c["bytes"]["total"]))
    return {k: (statistics.median(x[0] for x in v), v[0][1], len(v)) for k, v in acc.items()}


def token_ms(cells, impl, model):
    L, t, b = N_LAYERS[model], 0.0, 0
    for layer, mult in LAYERS + [("lm_head", None)]:
        e = cells.get((impl, model, layer))
        if e is None:
            return None
        m = L * mult if mult else 1
        t += m * e[0]; b += m * e[1]
    return t / 1e3, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b0", type=float, required=True, help="GB/s, from E1 of the same platform")
    ap.add_argument("--model", default="llama31_8b", choices=sorted(N_LAYERS))
    ap.add_argument("--bf16", nargs="+", required=True)
    ap.add_argument("--lib", nargs="+", required=True)
    ap.add_argument("--ours", nargs="+", required=True)
    a = ap.parse_args()
    cells = {}
    for grp in (a.bf16, a.lib, a.ours):
        cells.update(load(grp))
    base = token_ms(cells, "cublas_f_linear", a.model)
    if base is None:
        raise SystemExit("no complete cuBLAS BF16 per-token set (need qkv_fused, o_proj, gate_up_fused, down_proj, lm_head)")
    print(f"## {a.model}: per-token GEMV time (graph, M=1, fused QKV and gate/up, all layers + lm_head), B0 = {a.b0} GB/s")
    print(f"{'impl':<30}{'ms/token':>9}{'% of ideal':>11}{'vs cuBLAS BF16':>16}{'bytes MiB':>10}")
    names = ["cublas_f_linear", OURS["bf16"]] + FMT["fp8"] + [OURS["fp8"]] + FMT["int4"] + [OURS["int4"], "ours_int4_naive", "ours_int4_unfused"]
    for n in names:
        r = token_ms(cells, n, a.model)
        if r is None:
            print(f"{n:<30}{'(no complete set)':>9}")
            continue
        ms, by = r
        print(f"{n:<30}{ms:>9.2f}{100*(by/(a.b0*1e9))*1e3/ms:>11.1f}{base[0]/ms:>15.2f}x{by/2**20:>10.0f}")
    print(f"\n## per shape: ours vs best library of the same weight width (us; ratio > 1 means ours is faster)")
    print(f"{'kind':<5}{'layer':<15}{'MiB':>8}{'ours us':>9}{'ours %B0':>9}{'best lib':>26}{'lib us':>9}{'ratio':>7}{'cuBLAS BF16 us':>16}")
    for kind in ("bf16", "fp8", "int4"):
        ours_impl = OURS[kind]
        for layer in ["k_proj", "q_proj", "qkv_fused", "gate_proj", "down_proj", "gate_up_fused", "lm_head"]:
            o = cells.get((ours_impl, a.model, layer))
            if o is None:
                continue
            libs = [(cells[(n, a.model, layer)][0], n) for n in (FMT.get(kind) or ["cublas_f_linear"]) if (n, a.model, layer) in cells]
            if not libs:
                continue
            lu, ln = min(libs)
            cb = cells.get(("cublas_f_linear", a.model, layer))
            print(f"{kind:<5}{layer:<15}{o[1]/2**20:>8.1f}{o[0]:>9.2f}{100*(o[1]/(o[0]*1e-6))/1e9/a.b0:>9.1f}{ln:>26}{lu:>9.2f}{lu/o[0]:>7.2f}{(cb[0] if cb else float('nan')):>16.2f}")


if __name__ == "__main__":
    main()
