#!/usr/bin/env bash
# RTX PRO 5000: Nsight Compute DRAM byte counts for the gate+up and down GEMVs of each backend (cold weights).
cd ~/final || exit 1
source ./env.sh
set -u
export PATH=/usr/local/cuda/bin:$PATH
REPO=${REPO:-$HOME/paia-vt}
export PAIA_REPO=$REPO
OUT=${OUT:-$HOME/rtx_last/ncu}; mkdir -p "$OUT"
LOG=$OUT/ncu_rtx.log
SLP=${SLP:-5}; POLLS=${POLLS:-12}; MAXWAIT=${MAXWAIT:-600}
log() { echo "[$(date +%T)] $*" | tee -a "$LOG"; }
# tuned-config tag: taken from rtx_last.sh unless TAG is already set
if [[ -z "${TAG:-}" ]]; then
  line=$(grep -m1 -E '^(export )?TAG=' rtx_last.sh)
  val=${line#*=}; val=${val#\$\{TAG:-}; val=${val%\}}; val=${val//\"/}; val=${val//\'/}
  TAG=$val
fi
if [[ -z "$TAG" || ! -f "$REPO/src/tuned/$TAG.json" ]]; then
  log "ABORT: no tuned config for tag '$TAG' in $REPO/src/tuned (found: $(ls "$REPO/src/tuned" 2>&1 | tr '\n' ' '))"; exit 2
fi
log "start tag=$TAG repo=$REPO"
DR=dram__bytes_read.sum; DW=dram__bytes_write.sum
LR=lts__t_sectors_op_read.sum; MISS=lts__t_sectors_op_read_lookup_miss.sum; TM=gpu__time_duration.sum
util() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' '; }
idle_wait() {   # 0 once util <= 5% for POLLS polls in a row, 1 after MAXWAIT seconds
  local ok=0 u t0=$SECONDS
  while (( ok < POLLS )); do
    (( SECONDS - t0 > MAXWAIT )) && return 1
    u=$(util)
    if [[ $u =~ ^[0-9]+$ ]] && (( u <= 5 )); then ok=$((ok+1)); else ok=0; fi
    sleep "$SLP"
  done
  return 0
}
idle_wait || { log "ABORT: GPU never idle"; exit 3; }
# pick the richest option set this ncu accepts, using a trivial kernel
UN="--print-units base"; M="$DR,$DW,$LR,$MISS,$TM"
smoke() { ncu $UN --metrics "$M" -k regex:vectorized_elementwise -c 1 "$PY" -c "import torch; x=torch.randn(1<<22,device='cuda'); y=x+1; torch.cuda.synchronize()" 2>&1 | grep -q "ERROR"; }
if smoke; then UN=""; fi
if smoke; then M="$LR,$MISS,$TM"; fi
if smoke; then log "ABORT: ncu rejects even the L2 counters"; exit 4; fi
log "ncu options: [$UN] metrics: $M"
for shape in 28672x4096 4096x14336; do
  N=${shape%x*}; K=${shape#*x}
  for k in int4 marlin_int4 tinygemm_int4 fp8 scaledmm_fp8 bf16 torch cutlass_fp8; do
    if ! idle_wait; then log "N=$N K=$K $k: GPU busy for ${MAXWAIT}s, skipped"; continue; fi
    log "N=$N K=$K $k: profiling"
    ncu --clock-control none $UN --csv --profile-from-start off --target-processes all --metrics "$M" \
        --log-file "$OUT/ncu.N${N}K${K}.$k.csv" \
        "$PY" ncu_probe.py --kind "$k" --N "$N" --K "$K" --tag "$TAG" > "$OUT/ncu.N${N}K${K}.$k.out" 2>&1
    log "N=$N K=$K $k: rc=$? util_after=$(util)%"
  done
done
"$PY" ncu_summary_rtx.py "$OUT" 1240.3 > "$OUT/ncu_summary_rtx.txt" 2>&1
log "ALL DONE, table in $OUT/ncu_summary_rtx.txt"
