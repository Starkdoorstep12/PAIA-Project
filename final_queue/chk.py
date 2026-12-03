import re, sys
pat = re.compile(r"\[(\w+)\] ctx (\d+): ([\d.]+) ms/token")
d = {}
for line in open(sys.argv[1], errors="replace"):
    m = pat.search(line)
    if m: d.setdefault(m.group(1), {})[int(m.group(2))] = float(m.group(3))
bad = 0
for be, cells in d.items():
    cs = sorted(cells)
    flags = []
    for i in range(len(cs) - 1):
        a, b = cells[cs[i]], cells[cs[i + 1]]
        if b < a * 0.95: flags.append(f"ctx {cs[i]}->{cs[i+1]}: {a:.2f} -> {b:.2f} ms (falls {100*(1-b/a):.0f}%; ctx {cs[i]} suspect)")
        elif b > a * 1.15: flags.append(f"ctx {cs[i]}->{cs[i+1]}: {a:.2f} -> {b:.2f} ms (jumps {100*(b/a-1):.0f}%; ctx {cs[i+1]} suspect)")
    print(f"{be:14s} " + ("OK  " + " ".join(f"{cells[c]:.1f}" for c in cs) if not flags else "FLAGGED"))
    for f in flags: print("      " + f); bad += 1
print(f"{bad} suspect transition(s) in {len(d)} backends")
