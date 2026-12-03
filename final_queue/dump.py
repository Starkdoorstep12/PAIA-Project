import re, sys
pat = re.compile(r"^\s*(\w+)\s+ctx\s+(\d+)\s+([\d.]+) ms\s+([\d.]+) tok/s\s+x([\d.]+)(?:\s+([\d.]+) J/token)?")
for path in sys.argv[1:]:
    rows, chk = {}, []
    for line in open(path, errors="replace"):
        m = pat.match(line)
        if m and m.group(2) in ("128", "2048"):
            rows.setdefault(m.group(1), {})[m.group(2)] = m.groups()[2:]
        c = re.match(r"^\[(\w+)\] checks (OK|FAIL)", line)
        if c:
            chk.append(c.group(1) + ":" + c.group(2))
    print("##", path.split("/")[-1])
    for b, d in rows.items():
        print("  %-14s" % b + "  ".join("ctx%s %sms x%s" % (k, v[0], v[2]) for k, v in sorted(d.items(), key=lambda t: int(t[0]))))
    print("  checks:", " ".join(chk) or "-")
