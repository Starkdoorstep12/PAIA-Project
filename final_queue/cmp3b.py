import re, sys
pat = re.compile(r"\[(\w+)\] ctx (\d+): ([\d.]+) ms/token")
def load(p):
    d = {}
    for line in open(p, errors="replace"):
        m = pat.search(line)
        if m: d[(m.group(1), int(m.group(2)))] = float(m.group(3))
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(a) & set(b), key=lambda k: (k[0], k[1]))
print(f"{'backend':14s} {'ctx':>5s} {'run1 ms':>9s} {'rerun ms':>9s} {'diff %':>7s}")
worst = 0
for k in keys:
    d = (b[k] - a[k]) / a[k] * 100; worst = max(worst, abs(d))
    print(f"{k[0]:14s} {k[1]:5d} {a[k]:9.3f} {b[k]:9.3f} {d:+7.2f}")
print(f"compared {len(keys)} cells (run1 has {len(a)}, rerun has {len(b)}); largest |diff| = {worst:.2f}%")
