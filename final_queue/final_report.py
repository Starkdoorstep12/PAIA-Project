#!/usr/bin/env python3
"""final_report.py OUT_DIR : prints every number of a final_queue run in compact tables (paste the output)."""
import csv, glob, json, os, sys
from pathlib import Path

FAMS = {"bf16": ["torch", "torch_pad2"], "fp8": ["scaledmm_fp8", "cutlass_fp8"], "int4": ["marlin_int4", "tinygemm_int4"]}
WBYTES = {"bf16": lambda N, K: 2 * N * K, "torch": lambda N, K: 2 * N * K, "fp8": lambda N, K: N * K + 4 * N, "int4": lambda N, K: N * K // 2 + 2 * N * (K // 128),
          "scaledmm_fp8": lambda N, K: N * K, "marlin_int4": lambda N, K: N * K // 2 + 2 * N * (K // 128), "tinygemm_int4": lambda N, K: N * K // 2 + 4 * N * (K // 128),
          "cutlass_fp8": lambda N, K: N * K + 4 * N}


def fx(v, spec):
    return "-" if v is None else format(v, spec)


def final_path(out, name):
    for suf in ("final", "last"):
        p = out / "state" / f"{name}.{suf}"
        if p.exists():
            return Path(p.read_text().strip()), suf
    return None, None


def e5_table(d, title):
    R = d["results"]
    print(f"--- {title}: {d.get('model')} on {d.get('device')}  ({d.get('date')}, head={next(iter(R.values())).get('head_kind', '?')})")
    ctxs = sorted({int(c) for r in R.values() for c in r.get("by_ctx", {})})
    for c in ctxs:
        t = R.get("torch", {}).get("by_ctx", {}).get(str(c), {}).get("ms_per_token")
        p = R.get("torch_pad2", {}).get("by_ctx", {}).get(str(c), {}).get("ms_per_token")
        print(f"  ctx {c}")
        for k, r in R.items():
            if k.startswith("fq_"):
                continue
            if "error" in r and not r.get("by_ctx"):
                print(f"    {k:14s} ERROR {r['error'][:110]}")
                continue
            rc = r.get("by_ctx", {}).get(str(c))
            if not rc:
                print(f"    {k:14s} not timed (checks_ok={r.get('checks_ok')})")
                continue
            m = rc["ms_per_token"]
            print(f"    {k:14s} {m:8.3f} ms {rc['tokens_per_s']:7.1f} tok/s {fx(rc.get('pct_of_B0'), '5.1f')} %B0 {fx(rc.get('mean_power_w'), '5.1f')} W "
                  f"{fx(rc.get('joules_per_token'), '6.3f')} J/tok  xTorch {fx(t / m if t else None, '.2f')}  xPad2 {fx(p / m if p else None, '.2f')}  "
                  f"{'ok' if r.get('checks_ok') else 'CHECK-FAIL'}")
    for k, r in R.items():
        e = r.get("e2e_check")
        if e and not k.startswith("fq_"):
            print(f"    e2e {k:14s} vs {e.get('vs')}: top1 {e['top1_agree']:.3f} rel {e['max_rel_logit_err']:.3f}" + ("  (informational)" if e.get("informational") else ""))


def batch_table(d):
    print(f"--- batch crossover on {d.get('device')} ({d.get('date')}); Ms {d.get('Ms')}")
    for m, res in d["results"].items():
        L = res["layer"]

        def ms(k, M):
            r = L.get(k, {}).get(str(M))
            return r["ms"] if r and r.get("ok") and r.get("ms") is not None else None
        print(f"  {m}: layer ms/call (qkv+o+gu+d)")
        for M in d["Ms"]:
            if M in (1, 2, 4, 8, 32, 128):
                print("     M=%-3d " % M + " ".join(f"{k}={fx(ms(k, M), '.3f')}" for k in L))
        for fam, libs in FAMS.items():
            parts = []
            for M in (1, 2, 4, 8):
                o = ms(fam, M)
                best = min([x for x in (ms(l, M) for l in libs) if x is not None], default=None)
                parts.append(f"M={M}: {fx(best / o if o and best else None, '.2f')}x")
            print(f"     ours {fam} vs best of {'/'.join(libs)} (>1 = ours faster): " + "  ".join(parts))
        print(f"     crossover M: {json.dumps(d['crossover'][m]['layer'])}")
        errs = {o: {k: v['error'] for k, v in kk.items() if isinstance(v, dict) and 'error' in v} for o, kk in res['ops'].items()}
        errs = {o: e for o, e in errs.items() if e}
        if errs:
            print(f"     ERRORS: {json.dumps(errs)[:300]}")


def to_num(s):
    try:
        return float(str(s).replace(",", ""))
    except Exception:
        return None


def ncu_table(path):
    print("--- Nsight Compute (cold weights, Llama-3.1-8B gate+up 28672x4096, per call)")
    N, K = 28672, 4096
    for csvf in sorted(glob.glob(str(path) + ".*.csv")):
        kind = csvf.rsplit(".", 2)[-2]
        lines = open(csvf, errors="replace").read().splitlines()
        hdr = next((i for i, l in enumerate(lines) if l.startswith('"ID"')), None)
        if hdr is None:
            print(f"  {kind:14s} no data ({(lines[0][:100] if lines else 'empty file')})")
            continue
        rows = list(csv.DictReader(lines[hdr:]))
        agg = {}
        for r in rows:
            v = to_num(r.get("Metric Value"))
            if v is None:
                continue
            u = r.get("Metric Unit", "")
            v *= {"byte": 1e-6, "Kbyte": 1e-3, "Mbyte": 1.0, "Gbyte": 1e3, "nsecond": 1e-3, "usecond": 1.0, "msecond": 1e3, "second": 1e6}.get(u, 1.0)
            a = agg.setdefault(r["Kernel Name"], {}).setdefault(r["Metric Name"], [])
            a.append(v)
        w = WBYTES.get(kind, lambda n, k: 0)(N, K) / 1e6
        for kn, mm in sorted(agg.items(), key=lambda kv: -sum(kv[1].get("gpu__time_duration.sum", [0])))[:2]:
            avg = lambda name: (sum(mm[name]) / len(mm[name])) if name in mm else None
            rd, wr, us, pct = avg("dram__bytes_read.sum"), avg("dram__bytes_write.sum"), avg("gpu__time_duration.sum"), avg("dram__throughput.avg.pct_of_peak_sustained_elapsed")
            print(f"  {kind:14s} {kn[:46]:46s} read {fx(rd, '8.1f')} MB (weights {w:.1f} MB, ratio {fx(rd / w if rd and w else None, '.2f')}) write {fx(wr, '.2f')} MB  {fx(us, '.1f')} us  dram {fx(pct, '.1f')} % of peak")


def main():
    out = Path(sys.argv[1]).expanduser()
    print(f"===== final report for {out}")
    snap = out / "env_snapshot.txt"
    if snap.exists():
        print("\n".join(snap.read_text().splitlines()[:12]))
    print("--- status (step try status reason)")
    st = out / "status.tsv"
    print(st.read_text().rstrip() if st.exists() else "(none)")
    print(f"--- reference read bandwidth when idle: {(out / 'state' / 'bw0').read_text().strip() if (out / 'state' / 'bw0').exists() else '?'} GB/s")
    steps = ["e5_llama", "e5_qwen", "cutlass_llama", "cutlass_qwen", "headsame_llama", "headsame_qwen", "headhyb_llama", "headhyb_qwen",
             "vllm_bf16_llama", "vllm_fp8_llama", "vllm_bf16_qwen", "vllm_fp8_qwen", "batch", "ncu"]
    for name in steps:
        p, suf = final_path(out, name)
        if p is None or not p.exists():
            print(f"--- {name}: NO DATA")
            continue
        tag = "" if suf == "final" else "  [NOT CLEAN: contended run kept for reference]"
        try:
            if name.startswith("vllm_"):
                v = json.load(open(p))
                print(f"--- {name}: {v['engine']} {v['quant']} {v['model']} ctx {v['ctx']} gen {v['gen']} util {v['util']}: {v['ms_per_token']:.3f} ms/token = {v['tokens_per_s']:.1f} tok/s  {tag.strip()}")
            elif name == "batch":
                print(tag.strip()); batch_table(json.load(open(p)))
            elif name == "ncu":
                ncu_table(p)
            else:
                print(tag.strip()); e5_table(json.load(open(p)), name)
        except Exception as e:
            print(f"--- {name}: could not read {p.name}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
