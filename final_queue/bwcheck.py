#!/usr/bin/env python3
"""Peak plain read bandwidth of the GPU right now, GB/s: sum() over a 1 GiB tensor, best of several trials.
Used only as a relative contention probe (compare with the value measured when the GPU was known to be idle)."""
import json, sys
import torch


def peak_read_gbps(gib=1.0, trials=7, iters=10):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n = int(gib * (1 << 30) // 2)
    x = torch.ones(n, device=dev, dtype=torch.bfloat16)
    x.sum()
    if dev == "cuda":
        torch.cuda.synchronize()
    best = 0.0
    for _ in range(trials):
        if dev == "cuda":
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                x.sum()
            e1.record()
            torch.cuda.synchronize()
            ms = e0.elapsed_time(e1) / iters
        else:
            import time
            t = time.perf_counter()
            for _ in range(iters):
                x.sum()
            ms = (time.perf_counter() - t) * 1e3 / iters
        best = max(best, x.numel() * 2 / ms / 1e6)
    return best


if __name__ == "__main__":
    gib = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    print(json.dumps({"read_gbps": round(peak_read_gbps(gib), 1)}))
