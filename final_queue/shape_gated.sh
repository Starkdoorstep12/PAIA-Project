#!/usr/bin/env bash
# Waits for an idle GPU, then times every Llama-3.1-8B decode shape (ours vs libraries) twice, in CUDA graphs over rotated cold weights.
cd ~/final && source ./env.sh
set -u
export PAIA_REPO=$REPO
OUT=~/final_dgxspark_gb10/shape
mkdir -p "$OUT"
LOG=$OUT/shape_gated.log
SLP=${SLP:-5}; POLLS=${POLLS:-12}; EXTRA=${SB_EXTRA:-}
util() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' '; }
idle_wait() {   # returns once util <= 5% for POLLS consecutive polls
  local ok=0 u
  while (( ok < POLLS )); do
    u=$(util)
    if [[ $u =~ ^[0-9]+$ ]] && (( u <= 5 )); then ok=$((ok+1)); else ok=0; fi
    sleep "$SLP"
  done
}
echo "[$(date +%T)] start, waiting for an idle GPU" >> "$LOG"
for p in 1 2; do
  idle_wait
  echo "[$(date +%T)] pass $p: GPU idle, running" >> "$LOG"
  "$PY" shape_bench.py --tag dgxspark_gb10 --out "$OUT/shape.p$p.json" $EXTRA > "$OUT/shape.p$p.txt" 2>&1
  rc=$?
  echo "[$(date +%T)] pass $p: finished rc=$rc util_after=$(util)%" >> "$LOG"
done
echo "[$(date +%T)] ALL DONE, tables in $OUT/shape.p1.txt and shape.p2.txt" >> "$LOG"
