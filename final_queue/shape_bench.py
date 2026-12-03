#!/usr/bin/env python3
"""shape_bench.py : per-shape M=1 GEMV time, ours vs the libraries, timed the way batch_cross.py times (one CUDA graph over
several rotated weight copies, so every call reads cold weights), at the four Llama-3.1-8B decode shapes.
Usage: python shape_bench.py --tag dgxspark_gb10 --out shape.json [--b0 255.9] [--rot-mb 512]     (GPU; run in .venv-vllm for Marlin)
       python shape_bench.py --mock --tag dgxspark_gb10 --out /tmp/x.json                         (CPU, mock kernels, tiny shapes)"""
import argparse, gc, json, sys
import torch
import e5_decode as E
import batch_cross as B

SHAPES = {"qkv": (6144, 4096), "o": (4096, 4096), "gu": (28672, 4096), "d": (4096, 14336)}
KINDS = ["torch", "bf16", "scaledmm_fp8", "fp8", "marlin_int4", "tinygemm_int4", "int4"]
PAIRS = [("bf16", "torch"), ("fp8", "scaledmm_fp8"), ("int4", "marlin_int4"), ("int4", "tinygemm_int4")]
MOCK_SHAPES = {"qkv": (384, 256), "o": (256, 256), "gu": (1792, 256), "d": (256, 896)}
MOCK_KINDS = ["torch", "bf16", "fp8", "int4"]
MOCK_PAIRS = [("bf16", "torch"), ("fp8", "torch"), ("int4", "torch")]


def run(a):
    dev = torch.device("cpu" if a.mock else "cuda")
    if a.mock:
        lib, shapes, kinds, pairs = E.MockLib(), MOCK_SHAPES, MOCK_KINDS, MOCK_PAIRS
    else:
        from paia_gemv.loader import GemvLib
        lib, shapes, kinds, pairs = GemvLib(), SHAPES, KINDS, PAIRS
    res = {}
    for sname, (N, K) in shapes.items():
        torch.manual_seed(0)
        W = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
        x = B.make_x(1, K, dev)
        res[sname] = {"N": N, "K": K}
        for kind in kinds:
            lins = f = None
            try:
                n = B.n_copies(kind, N, K, a.rot_mb, a.max_copies)
                lins = B.build(kind, W, n, lib, a.tag)
                f = B.group_fn(lins, x, False, 1)
                ms, graphed = B.time_fn(f, dev, a.iters, a.reps, True)
                us = ms * 1e3 / n
                nb = lins[0].nbytes
                res[sname][kind] = {"us": us, "gbps": nb / us / 1e3, "nbytes": nb, "copies": n, "graphed": graphed}
            except Exception as e:
                res[sname][kind] = {"error": f"{type(e).__name__}: {e}"[:200]}
            lins = f = None
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        W = None
    return res, pairs, kinds


def report(res, pairs, kinds, b0, P=print):
    P(f"--- per-shape M=1 GEMV, cold weights, CUDA graph over rotated copies (B0 {b0} GB/s)")
    P(f"  {'shape':6s} {'N x K':>12s} " + "".join(f"{k:>16s}" for k in kinds))
    for s, d in res.items():
        cells = []
        for k in kinds:
            r = d.get(k, {})
            cells.append(f"{r['us']:7.1f}us {r['gbps'] / b0 * 100:4.0f}%" if "us" in r else f"{'ERR':>13s}")
        P(f"  {s:6s} {d['N']:>5d}x{d['K']:<6d} " + "".join(f"{c:>16s}" for c in cells))
    P("  speed-up of ours over the library (library us / our us), per shape and summed over the four shapes (= one layer):")
    for o, l in pairs:
        row, so, sl, ok = [], 0.0, 0.0, True
        for s, d in res.items():
            a, b = d.get(o, {}), d.get(l, {})
            if "us" in a and "us" in b:
                row.append(f"{s} {b['us'] / a['us']:.2f}x")
                so, sl = so + a["us"], sl + b["us"]
            else:
                row.append(f"{s} -")
                ok = False
        P(f"  {o:5s} vs {l:14s} " + "  ".join(row) + (f"   layer {sl / so:.2f}x" if ok and so else "   layer -"))
    P("  layer sum (us): " + "  ".join(f"{k} {sum(d[k]['us'] for d in res.values() if 'us' in d.get(k, {})):.0f}" for k in kinds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--b0", type=float, default=255.9)
    ap.add_argument("--rot-mb", dest="rot_mb", type=float, default=512.0)
    ap.add_argument("--max-copies", dest="max_copies", type=int, default=64)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    res, pairs, kinds = run(a)
    json.dump(res, open(a.out, "w"), indent=1)
    report(res, pairs, kinds, a.b0)
    print(f"DONE {a.out}")


if __name__ == "__main__":
    main()
