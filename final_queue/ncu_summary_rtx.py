#!/usr/bin/env python3
"""ncu_summary_rtx.py OUT_DIR [B0_GBPS] : Nsight table for the RTX PRO 5000 from DRAM byte counters (cold weights)."""
import csv, glob, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_report import WBYTES

SEC = 32
BYTES = {"byte": 1.0, "kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9}
TIME_US = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3, "s": 1e6, "second": 1e6}
DR, DW, LR, MISS, TM = ("dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sectors_op_read.sum",
                        "lts__t_sectors_op_read_lookup_miss.sum", "gpu__time_duration.sum")

def num(x):
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return None

def f(v, spec):
    return "-" if v is None else format(v, spec)

def main():
    out = Path(sys.argv[1]).expanduser()
    b0 = float(sys.argv[2]) if len(sys.argv) > 2 else 1240.3
    files = []
    for p in glob.glob(str(out / "ncu.N*K*.csv")):
        m = re.match(r"ncu\.N(\d+)K(\d+)\.(.+)\.csv$", Path(p).name)
        if m:
            files.append((int(m.group(1)), int(m.group(2)), m.group(3), p))
    last = None
    for N, K, kind, csvf in sorted(files, key=lambda t: (-t[0] * t[1], t[2])):
        if (N, K) != last:
            last = (N, K)
            print(f"\n--- Nsight Compute, RTX PRO 5000, cold weights, GEMV {N}x{K}, per call (DRAM bytes; L2 sectors x {SEC} B; B0 {b0} GB/s; ncu time is informational)")
            print(f"  {'kind':14s} {'kernel':34s} {'dram rd MB':>10s} {'dram wr MB':>10s} {'L2 rd MB':>9s} {'weights MB':>10s} {'rd/wt':>6s} {'us':>8s} {'GB/s':>7s} {'%B0':>6s}")
        lines = open(csvf, errors="replace").read().splitlines()
        hdr = next((i for i, l in enumerate(lines) if l.startswith('"ID"')), None)
        if hdr is None:
            print(f"  {kind:14s} no data ({lines[0][:90] if lines else 'empty file'})")
            continue
        agg = {}
        for r in csv.DictReader(lines[hdr:]):
            v = num(r.get("Metric Value"))
            name = r.get("Metric Name", "")
            unit = r.get("Metric Unit", "").strip().lower()
            if v is None:
                continue
            if name == TM:
                v *= TIME_US.get(unit, 1.0)
            elif name in (DR, DW):
                v = v * BYTES.get(unit, 1.0) / 1e6
            elif "sectors" in name:
                v = v * SEC / 1e6
            agg.setdefault(r.get("Kernel Name", "?"), {}).setdefault(name, []).append(v)
        w = WBYTES.get(kind, lambda n, k: 0)(N, K) / 1e6
        for kn, mm in sorted(agg.items(), key=lambda kv: -sum(kv[1].get(TM, [0])))[:2]:
            avg = lambda n: (sum(mm[n]) / len(mm[n])) if n in mm else None
            dr, dw, lr, us = avg(DR), avg(DW), avg(LR), avg(TM)
            gbs = dr / us * 1e3 if dr and us else None
            print(f"  {kind:14s} {kn[:34]:34s} {f(dr, '10.1f')} {f(dw, '10.2f')} {f(lr, '9.1f')} {w:10.1f} {f(dr / w if dr and w else None, '6.2f')} {f(us, '8.1f')} {f(gbs, '7.1f')} {f(gbs / b0 * 100 if gbs else None, '6.1f')}")

if __name__ == "__main__":
    main()
