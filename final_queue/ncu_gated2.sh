#!/usr/bin/env bash
# Waits for an idle GPU, then profiles the gate+up GEMV of each backend with L2 sector counters (GB10 has no dram__ metrics).
cd ~/final && source ./env.sh
set -u
export PATH=/usr/local/cuda/bin:$PATH
export PAIA_REPO=$REPO
OUT=~/final_dgxspark_gb10/ncu_clknone; mkdir -p "$OUT"
LOG=$OUT/ncu_gated.log
SLP=${SLP:-5}; POLLS=${POLLS:-12}
RD=lts__t_sectors_aperture_sysmem_op_read.sum
WR=lts__t_sectors_aperture_sysmem_op_write.sum
MISS=lts__t_sectors_op_read_lookup_miss.sum
TM=gpu__time_duration.sum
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
idle_wait
# the write-counter name is untested on this chip: fall back to read-only counters if ncu rejects it
if ncu --metrics "$RD,$WR,$MISS,$TM" -k regex:vectorized_elementwise -c 1 "$PY" -c "import torch; x=torch.randn(1<<22,device='cuda'); y=x+1; torch.cuda.synchronize()" 2>&1 | grep -q "ERROR"; then
  M="$RD,$MISS,$TM"
else
  M="$RD,$WR,$MISS,$TM"
fi
echo "[$(date +%T)] metrics: $M" >> "$LOG"
for k in int4 marlin_int4 tinygemm_int4 fp8 scaledmm_fp8 bf16 torch cutlass_fp8; do
  idle_wait
  echo "[$(date +%T)] $k: GPU idle, profiling" >> "$LOG"
  ncu --clock-control none --csv --profile-from-start off --target-processes all --metrics "$M" \
      --log-file "$OUT/ncu.try1.json.$k.csv" \
      "$PY" ncu_probe.py --kind "$k" --N 28672 --K 4096 --tag dgxspark_gb10 > "$OUT/ncu_gated.$k.out" 2>&1
  rc=$?
  echo "[$(date +%T)] $k: finished rc=$rc util_after=$(util)%" >> "$LOG"
done
"$PY" ncu_summary.py "$OUT" > "$OUT/ncu_summary.txt" 2>&1
echo "[$(date +%T)] ALL DONE, table in $OUT/ncu_summary.txt" >> "$LOG"
