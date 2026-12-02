#!/usr/bin/env python3
"""gpu_monitor.py ROOT_PID LOGFILE [interval_s]
Watches the GPU while a benchmark step runs and appends a line to LOGFILE whenever somebody else is using it:
  - a compute process that was not on the GPU when the monitor started and is not a descendant of ROOT_PID (a new job), or
  - a process that is not a descendant of ROOT_PID and shows SM utilisation >= 10 % in `nvidia-smi pmon` (an idle server that woke up).
Processes that were already on the GPU at start and stay idle (for example a model server that only holds memory) are ignored.
Only pids visible in this pid namespace are judged, so our own process can never be mistaken for a foreign one."""
import os, subprocess, sys, time


def children_map():
    m = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat") as f:
                    st = f.read()
                m.setdefault(int(st.rsplit(")", 1)[1].split()[1]), []).append(int(d))
            except Exception:
                pass
    return m


def descendants(root):
    m = children_map()
    out, stack = {root}, [root]
    while stack:
        p = stack.pop()
        for c in m.get(p, []):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def smi(args):
    try:
        return subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=8).stdout
    except Exception:
        return ""


def apps():
    rows = []
    for line in smi(["--query-compute-apps=pid,used_memory,name", "--format=csv,noheader,nounits"]).strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3 and p[0].isdigit():
            rows.append((int(p[0]), p[1], ",".join(p[2:])))
    return rows


def busy_pids():
    """pids with SM utilisation >= 10 % according to nvidia-smi pmon (empty if pmon is unsupported)."""
    out = {}
    for line in smi(["pmon", "-c", "1", "-s", "u"]).splitlines():
        f = line.split()
        if not f or f[0].startswith("#") or len(f) < 4 or not f[1].isdigit():
            continue
        try:
            sm = int(f[3])
        except ValueError:
            continue
        if sm >= 10:
            out[int(f[1])] = sm
    return out


def visible(pid):
    return os.path.exists(f"/proc/{pid}")


def main():
    root, log = int(sys.argv[1]), sys.argv[2]
    gap = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    start = {p for p, _, _ in apps()}
    while True:
        mine = descendants(root)
        msgs = []
        for pid, mem, name in apps():
            if pid not in mine and pid not in start and visible(pid):
                msgs.append(f"new GPU process {pid} ({name}, {mem} MiB)")
        for pid, sm in busy_pids().items():
            if pid not in mine and visible(pid):
                msgs.append(f"process {pid} busy, SM {sm}%")
        if msgs:
            with open(log, "a") as fh:
                fh.write(f"{time.strftime('%H:%M:%S')} " + "; ".join(msgs) + "\n")
        time.sleep(gap)


if __name__ == "__main__":
    main()
