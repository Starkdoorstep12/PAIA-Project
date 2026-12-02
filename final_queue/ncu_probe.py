#!/usr/bin/env python3
"""ncu_probe.py --kind K --N N --K K [--calls 3] : run one linear op (our kernels or a library baseline) a few times between
cudaProfilerStart/Stop so that `ncu --profile-from-start off` profiles only those calls.
ncu flushes the caches between kernels, so each call is a cold read of the weights (the same thing the benchmarks rotate for)."""
import argparse
import torch
import e5_decode as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mock", action="store_true", help="CPU, mock kernels (self-test)")
    a = ap.parse_args()
    dev = torch.device("cpu" if a.mock else "cuda")
    if a.mock:
        lib = E.MockLib()
    else:
        from paia_gemv.loader import GemvLib
        lib = GemvLib()
    torch.manual_seed(0)
    W = (torch.randn(a.N, a.K, device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
    ln = E.make_lin(a.kind, W, lib, a.tag)
    x = ((torch.rand(1, a.K, device=dev) - 0.5).to(torch.bfloat16)).contiguous()
    for _ in range(3):                       # warm-up outside the profiled window (library init, lazy loading)
        ln(x)
    E.sync(dev)
    if not a.mock:
        torch.cuda.cudart().cudaProfilerStart()
    for _ in range(a.calls):
        ln(x)
    E.sync(dev)
    if not a.mock:
        torch.cuda.cudart().cudaProfilerStop()
    print(f"probe {a.kind} {a.N}x{a.K} done, weight bytes {ln.nbytes}")


if __name__ == "__main__":
    main()
