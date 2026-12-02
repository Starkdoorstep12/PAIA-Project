#!/usr/bin/env bash
# final_queue.sh TAG B0_GBPS DEADLINE_HHMM [--no-ncu]
# Runs every remaining measurement for one platform, in priority order, each step gated on an idle GPU and checked for
# contamination (foreign GPU processes during the step, or a drop of the plain read bandwidth), with automatic re-runs.
# PY and REPO come from env.sh next to this script (written by final_preflight.sh).
set -uo pipefail
TAG=${1:?tag}; B0=${2:?b0}; DL=${3:?deadline HH:MM}; NCU=1; [[ ${4:-} == --no-ncu ]] && NCU=0
HERE=$(cd "$(dirname "$0")" && pwd)
SMOKE=${SMOKE:-0}
OUT=${OUT:-$HOME/final_$([[ $SMOKE == 1 ]] && echo smoke_)$TAG}
POLL=${POLL:-5}; NEED=${NEED:-12}; WAIT1=${WAIT1:-1800}; BWTOL=${BWTOL:-0.93}; STEP_TIMEOUT=${STEP_TIMEOUT:-3600}
mkdir -p "$OUT/state"
[[ -f $HERE/env.sh ]] && source "$HERE/env.sh"
: "${PY:?PY not set: run final_preflight.sh first}"; : "${REPO:?REPO not set}"
export PAIA_REPO=$REPO
cd "$HERE"
DEADLINE=$(date -d "$DL" +%s); (( DEADLINE <= $(date +%s) )) && DEADLINE=$(date -d "tomorrow $DL" +%s)
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
util() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' '; }
wait_idle() {  # wait_idle SECONDS_MAX : NEED consecutive idle polls
  local ok=0 t0=$(date +%s) u
  while (( ok < NEED )); do
    u=$(util)
    if [[ "$u" =~ ^[0-9]+$ ]] && (( u <= 5 )); then ok=$((ok+1)); else ok=0; fi
    if (( $(date +%s) - t0 > $1 )); then return 1; fi
    sleep "$POLL"
  done
  return 0
}
bw() { "$PY" "$HERE/bwcheck.py" 2>/dev/null | tail -n 1 | "$PY" -c "import json,sys; print(json.loads(sys.stdin.read())['read_gbps'])" 2>/dev/null || echo 0; }
lt() { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a<b)}'; }      # a < b (floats)

NAMES=(); CMDS=()
add() { if [[ $SMOKE == 1 && $1 == *qwen* ]]; then return; fi; NAMES+=("$1"); CMDS+=("$2"); }   # SMOKE=1: Llama steps only, tiny settings
if [[ $SMOKE == 1 ]]; then E5="$PY e5_decode.py --tag $TAG --b0-gbps $B0 --reps 1 --steps 8"; else E5="$PY e5_decode.py --tag $TAG --b0-gbps $B0 --reps 5"; fi
LL="--model meta-llama/Llama-3.1-8B"; QW="--model Qwen/Qwen2.5-7B --agree-min 0.75 --rel-max 0.25"
CTX4="--ctx-list 128,512,2048,4096"; CTX2="--ctx-list 128,512"
BCX=""; VLX=""; NCK="bf16 fp8 int4 torch scaledmm_fp8 marlin_int4 tinygemm_int4 cutlass_fp8"
if [[ $SMOKE == 1 ]]; then CTX4="--ctx-list 128,2048"; CTX2="--ctx-list 128"; BCX="--models llama32_3b --ms 1,2,4,8 --iters 2 --reps 2 --max-copies 4"; VLX="--gen 16 --reps 1"; NCK="int4 torch marlin_int4"; fi
add e5_llama  "$E5 $LL --out @OUT@ --tune --power $CTX4 --backends torch,torch_pad2,bf16,fp8,int4,scaledmm_fp8,marlin_int4,tinygemm_int4"
add e5_qwen   "$E5 $QW --out @OUT@ --tune --power $CTX4 --backends torch,torch_pad2,bf16,fp8,int4,scaledmm_fp8,marlin_int4,tinygemm_int4"
add batch     "$PY batch_cross.py --out @OUT@ --tag $TAG --tune $BCX"
add headsame_llama "$E5 $LL --out @OUT@ --tune --power $CTX2 --backends torch,fp8,int4 --quant-lm-head"
add headsame_qwen  "$E5 $QW --out @OUT@ --tune --power $CTX2 --backends torch,fp8,int4 --quant-lm-head"
add headhyb_llama  "$E5 $LL --out @OUT@ --tune --power $CTX2 --backends torch,int4 --head-kind fp8"
add headhyb_qwen   "$E5 $QW --out @OUT@ --tune --power $CTX2 --backends torch,int4 --head-kind fp8"
add cutlass_llama  "$E5 $LL --out @OUT@ --power $CTX4 --backends torch,cutlass_fp8"
add cutlass_qwen   "$E5 $QW --out @OUT@ --power $CTX4 --backends torch,cutlass_fp8"
TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
if [[ $TOTAL_MIB =~ ^[0-9]+$ ]]; then UTIL=$(awk -v t="$TOTAL_MIB" 'BEGIN{u=24576/t; if(u<0.15)u=0.15; if(u>0.9)u=0.9; printf "%.3f",u}'); else UTIL=0.2; fi
VL="$PY vllm_decode.py --util $UTIL --out @OUT@ $VLX"
add vllm_bf16_llama "$VL --model meta-llama/Llama-3.1-8B --quant none"
add vllm_fp8_llama  "$VL --model meta-llama/Llama-3.1-8B --quant fp8"
add vllm_bf16_qwen  "$VL --model Qwen/Qwen2.5-7B --quant none"
add vllm_fp8_qwen   "$VL --model Qwen/Qwen2.5-7B --quant fp8"
if (( NCU )); then
  NC="ncu --csv --profile-from-start off --target-processes all --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed"
  loop=""
  for k in $NCK; do
    loop+="$NC --log-file @OUT@.$k.csv $PY ncu_probe.py --kind $k --N 28672 --K 4096 --tag $TAG || true; "
  done
  add ncu "$loop echo '{\"ncu\": true}' > @OUT@"
fi

{ echo "== $(date -Is) host $(hostname) user $(whoami) tag $TAG b0 $B0 deadline $(date -d @$DEADLINE -Is)"
  nvidia-smi --query-gpu=name,driver_version,compute_cap,power.limit,clocks.max.sm,clocks.max.mem --format=csv 2>&1
  "$PY" -c "import torch;print('torch',torch.__version__, torch.version.cuda)" 2>&1
  "$PY" -c "import vllm;print('vllm',vllm.__version__)" 2>&1 | tail -n 1
  (cd "$REPO" && git rev-parse HEAD 2>/dev/null)
  sha256sum "$HERE"/*.py "$HERE"/*.sh | cut -c1-12,65-; } > "$OUT/env_snapshot.txt" 2>&1

log "queue start: ${#NAMES[@]} steps, tag $TAG, B0 $B0, deadline $(date -d @$DEADLINE +%H:%M)"
log "waiting for an idle GPU to measure the reference read bandwidth"
until wait_idle 600; do log "still not idle (util $(util)%)"; (( $(date +%s) > DEADLINE - 600 )) && { log "ABORT: deadline reached before the GPU was ever idle"; exit 4; }; done
BW0=$(bw); log "reference read bandwidth (idle) $BW0 GB/s"
echo "$BW0" > "$OUT/state/bw0"

run_attempt() {  # name cmd n -> 0 clean, 1 busy, 2 contended, 3 failed
  local name=$1 cmd=$2 n=$3
  local res="$OUT/$name.try$n.json" logf="$OUT/$name.try$n.log" mon="$OUT/$name.try$n.mon"
  cmd=${cmd//@OUT@/$res}
  wait_idle "$WAIT1" || { log "$name try$n: GPU busy for ${WAIT1}s (util $(util)%), skipped for now"; printf '%s\t%s\tSKIPPED_BUSY\t\n' "$name" "$n" >> "$OUT/status.tsv"; return 1; }
  local b0=$(bw) tries=0
  while lt "$b0" "$(awk -v a="$BW0" -v t="$BWTOL" 'BEGIN{print a*t}')" && (( tries < 5 )); do
    log "$name try$n: read bandwidth $b0 GB/s is below $BWTOL x reference $BW0, waiting ${BWWAIT:-60} s"; sleep "${BWWAIT:-60}"; wait_idle "$WAIT1" || break; b0=$(bw); tries=$((tries+1))
  done
  log "$name try$n: START (util $(util)%, read $b0 GB/s)"
  : > "$mon"
  timeout "$STEP_TIMEOUT" bash -c "$cmd" > >(tail -n 4000 > "$logf") 2>&1 &
  local pid=$!
  "$PY" "$HERE/gpu_monitor.py" "$pid" "$mon" 2 &
  local mpid=$!
  wait "$pid"; local rc=$?
  kill "$mpid" 2>/dev/null; wait "$mpid" 2>/dev/null
  sleep 2
  local b1=$(bw) why=""
  if (( rc != 0 )); then why="rc=$rc"; fi
  [[ -s $res ]] || why="$why no-output-file"
  if [[ -n $why ]]; then
    log "$name try$n: FAILED ($why)  last log lines:"; tail -n 4 "$logf" | cut -c1-200 | tee -a "$OUT/queue.log"
    printf '%s\t%s\tFAILED\t%s\n' "$name" "$n" "$why" >> "$OUT/status.tsv"; return 3
  fi
  local nmon=$(wc -l < "$mon")
  if (( nmon > 0 )); then why="foreign GPU processes seen in $nmon samples"; fi
  if lt "$b1" "$(awk -v a="$BW0" -v t="$BWTOL" 'BEGIN{print a*t}')"; then why="$why read bandwidth after the step $b1 < $BWTOL x $BW0"; fi
  if [[ -n $why ]]; then
    log "$name try$n: CONTENDED ($why)"; printf '%s\t%s\tCONTENDED\t%s\n' "$name" "$n" "$why" >> "$OUT/status.tsv"
    echo "$res" > "$OUT/state/$name.last"; return 2
  fi
  log "$name try$n: CLEAN (read after $b1 GB/s)"
  printf '%s\t%s\tCLEAN\t\n' "$name" "$n" >> "$OUT/status.tsv"
  echo "$res" > "$OUT/state/$name.final"; return 0
}

declare -A TRIES CLEAN
for pass in 1 2 3; do
  for i in "${!NAMES[@]}"; do
    name=${NAMES[$i]}
    [[ -n ${CLEAN[$name]:-} ]] && continue
    (( ${TRIES[$name]:-0} >= 3 )) && continue
    if (( $(date +%s) > DEADLINE - 600 )); then log "$name: deadline within 10 minutes, not starting"; continue; fi
    n=$(( ${TRIES[$name]:-0} + 1 )); TRIES[$name]=$n
    run_attempt "$name" "${CMDS[$i]}" "$n"; rc=$?
    case $rc in
      0) CLEAN[$name]=1 ;;
      1) TRIES[$name]=$((n-1)) ;;                           # never ran: does not use an attempt
      3) (( n >= 2 )) && TRIES[$name]=3 ;;                  # a second failure is deterministic: stop retrying
    esac
  done
  left=0; for name in "${NAMES[@]}"; do [[ -z ${CLEAN[$name]:-} ]] && (( ${TRIES[$name]:-0} < 3 )) && left=1; done
  (( left )) || break
done

log "SUMMARY"
for name in "${NAMES[@]}"; do
  if [[ -n ${CLEAN[$name]:-} ]]; then log "  $name: CLEAN -> $(cat "$OUT/state/$name.final")"
  elif [[ -f $OUT/state/$name.last ]]; then log "  $name: NOT CLEAN (contended, kept for reference) -> $(cat "$OUT/state/$name.last")"
  else log "  $name: NO DATA (see status.tsv)"; fi
done
log "FINAL QUEUE DONE tag $TAG"
