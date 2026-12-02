#!/usr/bin/env python3
"""Batch-size crossover at the shape level (imports the E5 harness: same kernels, same baselines, same correctness gate).

For each model's four decode GEMMs (qkv, o, gate+up, down) and each batch size M it times, per call:
  torch          cuBLAS BF16, one [M,K] x [K,N] GEMM
  scaledmm_fp8   torch._scaled_mm W8A8 with dynamic activation quantization, one GEMM
  marlin_int4    vLLM Marlin, one GEMM
  tinygemm_int4  torch _weight_int4pack_mm, one GEMM
  bf16 / fp8 / int4 (ours)  M launches of our M=1 kernel, one per row (the only way our kernel serves a batch)
Everything runs inside one CUDA graph over several weight copies (L2 rotation), so the numbers are per call.
Crossover = smallest tested M at which the library beats M x our kernel. 'layer' = qkv+o+gu+d summed (one decoder layer).
Usage: python batch_cross.py --out bc_gb10.json --tag gb10 --tune      (GPU; run in .venv-vllm for Marlin)
       python batch_cross.py --selftest                                  (CPU, mock kernels)"""
import argparse, gc, json, math, os, statistics, sys, time
import torch
import e5_decode as E

MODELS = {
    "llama31_8b": [("qkv", 6144, 4096), ("o", 4096, 4096), ("gu", 28672, 4096), ("d", 4096, 14336)],
    "qwen25_7b": [("qkv", 4608, 3584), ("o", 3584, 3584), ("gu", 37888, 3584), ("d", 3584, 18944)],
    "llama32_3b": [("qkv", 5120, 3072), ("o", 3072, 3072), ("gu", 16384, 3072), ("d", 3072, 8192)],
    "qwen25_14b": [("qkv", 7168, 5120), ("o", 5120, 5120), ("gu", 27648, 5120), ("d", 5120, 13824)],
    "llama31_70b": [("qkv", 10240, 8192), ("o", 8192, 8192), ("gu", 57344, 8192), ("d", 8192, 28672)],
}
ALL_KINDS = ["torch", "bf16", "fp8", "int4", "scaledmm_fp8", "marlin_int4", "tinygemm_int4"]
OURS = ("bf16", "fp8", "int4")
FAMS = {"bf16": ("bf16", ["torch"]), "fp8": ("fp8", ["scaledmm_fp8"]), "int4": ("int4", ["marlin_int4", "tinygemm_int4"])}
BYTES_PER_W = {"torch": 2.0, "bf16": 2.0, "fp8": 1.0, "scaledmm_fp8": 1.0, "int4": 0.5, "marlin_int4": 0.5, "tinygemm_int4": 0.5}


def make_x(M, K, dev):
    return (torch.rand(M, K, device=dev) - 0.5).to(torch.bfloat16).contiguous()


def n_copies(kind, N, K, rot_mb, max_copies):
    b = BYTES_PER_W[kind] * N * K
    return int(max(1, min(max_copies, math.ceil(rot_mb * 1e6 / b))))


def build(kind, W, n, lib, tag):
    lins = []
    for i in range(n):
        Wc = W.clone() if (kind in ("torch", "bf16") and i > 0) else W    # bf16 kinds keep W itself: copies must not alias
        lins.append(E.make_lin(kind, Wc, lib, tag))
    return lins


def group_fn(lins, x, ours, M):
    if ours:
        rows = [x[i:i + 1] for i in range(M)]

        def f():
            for ln in lins:
                for r in rows:
                    ln(r)
    else:
        def f():
            for ln in lins:
                ln(x)
    return f


@torch.no_grad()
def check(ln, x, ours, M):
    if ours:
        y = torch.cat([ln(x[i:i + 1]).float().clone() for i in range(M)], 0)
    else:
        y = ln(x).float().clone()
    ref = ln.ref(x) if hasattr(ln, "ref") else x.float() @ ln.deq().t()
    return ((y - ref).abs().max() / ref.abs().max()).item()


@torch.no_grad()
def time_fn(f, dev, iters, reps, use_graph):
    f()
    E.sync(dev)
    fn, graphed = f, False
    if use_graph and dev.type == "cuda":
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                f()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                f()
            fn, graphed = g.replay, True
        except Exception:
            fn, graphed = f, False
    fn()
    E.sync(dev)
    return statistics.median([E.timed(fn, dev, iters) for _ in range(reps)]), graphed


def series(d, kind, Ms):
    out = {}
    for M in Ms:
        r = d.get(kind, {}).get(M)
        if r and r.get("ok") and r.get("ms") is not None:
            out[M] = r["ms"]
    return out


def crossover(ours, other, Ms):
    """Smallest M where the library (other) is faster than M x our kernel; None if it never is within the tested range."""
    for M in Ms:
        a, b = ours.get(M), other.get(M)
        if a is not None and b is not None and b < a:
            return M
    return None


def best_of(series_list, Ms):
    out = {}
    for M in Ms:
        v = [s[M] for s in series_list if M in s]
        if v:
            out[M] = min(v)
    return out


def summarize(name, d, Ms, kinds, P):
    P(f"== {name}   ms per call (ours = M launches of the M=1 kernel)")
    P("    M  " + "".join(f"{k:>15s}" for k in kinds))
    S = {k: series(d, k, Ms) for k in kinds}
    for M in Ms:
        P(f"{M:5d}  " + "".join(f"{S[k][M]:15.4f}" if M in S[k] else f"{'-':>15s}" for k in kinds))
    res = {}
    for fam, (ok_, libs) in FAMS.items():
        if ok_ not in kinds:
            continue
        same = best_of([S[l] for l in libs if l in S], Ms)
        vs_same = crossover(S[ok_], same, Ms) if same else "n/a"
        vs_cub = crossover(S[ok_], S["torch"], Ms) if "torch" in S else "n/a"
        res[fam] = {"vs_same_precision_library": vs_same, "vs_cublas_bf16": vs_cub}
        P(f"   {fam}: crossover M (library beats M x ours) vs same-precision library: {vs_same} | vs cuBLAS BF16: {vs_cub}   (None = never within M <= {max(Ms)})")
    return res


def layer_total(per_op, Ms, kinds):
    """Sum the four ops of a layer for each kind and M where all four are ok."""
    out = {}
    for k in kinds:
        out[k] = {}
        for M in Ms:
            vals = []
            for op in per_op.values():
                r = op.get(k, {}).get(M)
                vals.append(r["ms"] if r and r.get("ok") and r.get("ms") is not None else None)
            ok = all(v is not None for v in vals)
            out[k][M] = {"ok": ok, "ms": sum(vals) if ok else None}
    return out


def run(args, lib, dev, P, models, kinds, Ms):
    out = {"device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "torch": torch.__version__,
           "date": time.strftime("%Y-%m-%d %H:%M:%S"), "args": {k: v for k, v in vars(args).items()}, "Ms": Ms, "results": {}, "crossover": {}}
    for mname in models:
        per_op = {}
        for opname, N, K in MODELS[mname]:
            W = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
            d = {}
            for kind in kinds:
                d[kind] = {}
                n = n_copies(kind, N, K, args.rot_mb, args.max_copies)
                lins = None
                try:
                    lins = build(kind, W, n, lib, args.tag)
                    if kind in OURS and args.tune and dev.type == "cuda":
                        E.tune_group(lins, make_x(1, K, dev), dev)
                    line = []
                    for M in Ms:
                        try:                                           # one unsupported batch size must not lose the others
                            x = make_x(M, K, dev)
                            err = check(lins[0], x, kind in OURS, M)
                            ok = bool(err < args.gate)
                            rec = {"rel_err": err, "ok": ok, "copies": n}
                            if ok or args.time_anyway:
                                tot, graphed = time_fn(group_fn(lins, x, kind in OURS, M), dev, args.iters, args.reps, not args.no_graph)
                                rec.update({"ms": tot / n, "graph": graphed})
                                line.append(f"{M}:{tot / n:.4f}" + ("" if ok else "(CHECK FAIL)"))
                            else:
                                rec["ms"] = None
                                line.append(f"{M}:CHECK FAIL err {err:.3g}")
                        except Exception as e:
                            rec = {"ok": False, "ms": None, "error": f"{type(e).__name__}: {str(e)[:160]}"}
                            line.append(f"{M}:ERROR {rec['error'][:60]}")
                        d[kind][M] = rec
                    P(f"[{mname} {opname} {N}x{K} {kind} copies={n}] " + " ".join(line))
                except Exception as e:
                    d[kind]["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                    P(f"[{mname} {opname} {N}x{K} {kind}] ERROR {d[kind]['error']}")
                del lins
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            per_op[opname] = d
            del W
        lay = layer_total(per_op, Ms, kinds)
        out["results"][mname] = {"ops": {o: {k: {str(M): r for M, r in v.items() if M != "error"} | ({"error": v["error"]} if "error" in v else {})
                                             for k, v in d.items()} for o, d in per_op.items()},
                                 "layer": {k: {str(M): r for M, r in v.items()} for k, v in lay.items()}}
        out["crossover"][mname] = {"layer": summarize(f"{mname} layer (qkv+o+gu+d)", lay, Ms, kinds, P)}
        for o, d in per_op.items():
            out["crossover"][mname][o] = summarize(f"{mname} {o}", d, Ms, kinds, P)
        json.dump(out, open(args.out, "w"), indent=1, default=float)
    return out


def selftest():
    # 1. crossover logic on synthetic series
    assert crossover({1: 1.0, 2: 2.0, 4: 4.0, 8: 8.0}, {1: 3.0, 2: 3.0, 4: 3.0, 8: 3.0}, [1, 2, 4, 8]) == 4
    assert crossover({1: 1.0, 2: 2.0}, {1: 3.0, 2: 3.0}, [1, 2]) is None
    assert crossover({1: 1.0, 2: 2.0}, {1: 3.0}, [1, 2]) is None            # a missing point is not a win
    assert best_of([{1: 2.0, 2: 5.0}, {1: 3.0, 2: 1.0}], [1, 2]) == {1: 2.0, 2: 1.0}
    # 2. the correctness gate must flag a wrong kernel
    class Bad:
        K, N = 256, 256
        def __call__(self, x):
            return torch.zeros(x.shape[0], 256, dtype=torch.bfloat16)
        def deq(self):
            return torch.randn(256, 256)
    x = make_x(2, 256, torch.device("cpu"))
    assert check(Bad(), x, False, 2) > 0.5
    # 3. whole pipeline on CPU with mock kernels and stand-in baselines
    dev = torch.device("cpu")
    saved = dict(E.BASELINE_CLS)
    for k in E.BASELINES:
        E.BASELINE_CLS[k] = (lambda W, k=k: E._FakeBase(W, k))
    MODELS["toy"] = [("qkv", 256, 256), ("o", 256, 256), ("gu", 512, 256), ("d", 256, 512)]
    args = argparse.Namespace(out="/tmp/bc_selftest.json", tag="", tune=False, no_graph=True, time_anyway=False, gate=2e-2,
                              iters=1, reps=1, rot_mb=0.5, max_copies=3, device="cpu")
    Ms = [1, 2, 4]
    out = run(args, E.MockLib(), dev, lambda s: print(s[:230]), ["toy"], ALL_KINDS, Ms)
    E.BASELINE_CLS.update(saved)
    lay = out["results"]["toy"]["layer"]
    for k in ALL_KINDS:
        for M in Ms:
            r = lay[k][str(M)] if str(M) in lay[k] else lay[k][M]
            assert r["ok"] and r["ms"] > 0, (k, M, r)
    # our kernel is M launches of the same call, so its time must grow with M while a single GEMM need not
    o1, o4 = lay["int4"]["1"]["ms"], lay["int4"]["4"]["ms"]
    assert o4 > 1.5 * o1, (o1, o4)
    assert set(out["crossover"]["toy"]["layer"]) == {"bf16", "fp8", "int4"}
    json.load(open(args.out))
    assert n_copies("int4", 4096, 4096, 256, 16) == 16 and n_copies("torch", 57344, 8192, 256, 16) == 1
    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--kinds", default=",".join(ALL_KINDS))
    ap.add_argument("--ms", default="1,2,4,8,16,32,64,128", help="batch sizes")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--rot-mb", dest="rot_mb", type=float, default=256.0, help="rotate over enough weight copies to cover this many MB")
    ap.add_argument("--max-copies", dest="max_copies", type=int, default=16)
    ap.add_argument("--gate", type=float, default=2e-2)
    ap.add_argument("--tune", action="store_true", help="pick the fastest variant of our kernels per shape")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--time-anyway", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    assert args.out
    from paia_gemv.loader import GemvLib
    dev = torch.device(args.device)
    lib = GemvLib()
    Ms = [int(m) for m in args.ms.split(",")]
    run(args, lib, dev, lambda s: print(s, flush=True), args.models.split(","), args.kinds.split(","), Ms)
    print("DONE " + args.out, flush=True)


if __name__ == "__main__":
    main()
