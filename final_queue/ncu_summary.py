#!/usr/bin/env python3
"""ncu_summary.py OUT_DIR [B0_GBPS] : Nsight table for GB10 from L2 sector counters (all GB10 memory is system memory)."""
import csv, glob, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_report import WBYTES, to_num

N, K, SEC = 28672, 4096, 32
TIME_US = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3, "s": 1e6, "second": 1e6}
RD, WR, MISS, TM = ("lts__t_sectors_aperture_sysmem_op_read.sum", "lts__t_sectors_aperture_sysmem_op_write.sum",
                    "lts__t_sectors_op_read_lookup_miss.sum", "gpu__time_duration.sum")


def f(v, spec):
    return "-" if v is None else format(v, spec)


def main():
    out = Path(sys.argv[1]).expanduser()
    b0 = float(sys.argv[2]) if len(sys.argv) > 2 else 255.9
    print(f"--- Nsight Compute, GB10, cold weights, Llama-3.1-8B gate+up {N}x{K}, per call (sector counters x {SEC} B; B0 {b0} GB/s)")
    print(f"  {'kind':14s} {'kernel':34s} {'read MB':>8s} {'miss MB':>8s} {'write MB':>8s} {'weights MB':>10s} {'read/wt':>7s} {'us':>8s} {'GB/s':>7s} {'%B0':>6s}")
    for csvf in sorted(glob.glob(str(out / "ncu.try1.json.*.csv"))):
        kind = Path(csvf).name[len("ncu.try1.json."):-len(".csv")]
        lines = open(csvf, errors="replace").read().splitlines()
        hdr = next((i for i, l in enumerate(lines) if l.startswith('"ID"')), None)
        if hdr is None:
            print(f"  {kind:14s} no data ({lines[0][:90] if lines else 'empty file'})")
            continue
        agg = {}
        for r in csv.DictReader(lines[hdr:]):
            v = to_num(r.get("Metric Value"))
            name = r.get("Metric Name", "")
            if v is None:
                continue
            if name == TM:
                v *= TIME_US.get(r.get("Metric Unit", ""), 1.0)
            elif "sectors" in name:
                v = v * SEC / 1e6
            agg.setdefault(r.get("Kernel Name", "?"), {}).setdefault(name, []).append(v)
        w = WBYTES.get(kind, lambda n, k: 0)(N, K) / 1e6
        for kn, mm in sorted(agg.items(), key=lambda kv: -sum(kv[1].get(TM, [0])))[:2]:
            avg = lambda n: (sum(mm[n]) / len(mm[n])) if n in mm else None
            rd, ms, wr, us = avg(RD), avg(MISS), avg(WR), avg(TM)
            gbs = rd / us * 1e3 if rd and us else None
            print(f"  {kind:14s} {kn[:34]:34s} {f(rd, '8.1f')} {f(ms, '8.1f')} {f(wr, '8.2f')} {w:10.1f} {f(rd / w if rd and w else None, '7.2f')} {f(us, '8.1f')} {f(gbs, '7.1f')} {f(gbs / b0 * 100 if gbs else None, '6.1f')}")


if __name__ == "__main__":
    main()
