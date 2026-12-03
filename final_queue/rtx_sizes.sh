#!/usr/bin/env bash
# rtx_sizes.sh: Llama-3.2-3B and Qwen2.5-14B whole-token decode on the RTX PRO 5000.
# Waits for rtx_last.sh to finish and for the downloads, gates on an idle GPU, 2 attempts per model.
cd ~/final && source ./env.sh
set -u
export PAIA_REPO=$REPO
export HF_HUB_OFFLINE=1
OUT=${OUT:-$HOME/rtx_last/sizes}; mkdir -p "$OUT"
DL=${DL:-$HOME/dl_models.log}
LOG=$OUT/rtx_sizes.log
DEADLINE=${DEADLINE:-1735}
BK=torch,torch_pad2,bf16,fp8,int4,scaledmm_fp8,marlin_int4,tinygemm_int4
say() { echo "[$(date +%T)] $*" | tee -a "$LOG"; }
util() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' '; }
idle_gate() {
  local ok=0 n=0 u
  while (( ok < ${POLLS:-12} )); do
    u=$(util)
    if [[ $u =~ ^[0-9]+$ ]] && (( u <= 5 )); then ok=$((ok+1)); else ok=0; fi
    n=$((n+1)); (( n > 1500 )) && return 1
    sleep "${SLP:-5}"
  done
}
late() { (( 10#$(date +%H%M) >= 10#$DEADLINE )); }
run_one() {
  local name=$1 model=$2 a rc
  while [[ ! -f $model.done ]]; do late && { say "$name: SKIPPED (model copy not finished by $DEADLINE)"; return 1; }; sleep 20; done
  for a in 1 2; do
    late && { say "$name: SKIPPED (past deadline $DEADLINE)"; return 1; }
    idle_gate || { say "$name attempt $a: gate timeout"; continue; }
    say "$name attempt $a: running; other GPU procs: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"
    "$PY" e5_decode.py --model "$model" --tag rtxpro5000 --b0-gbps 1240.3 --backends "$BK" \
      --ctx-list 128,512,2048,4096 --power --tune --time-anyway --reps 5 \
      --out "$OUT/e5_$name.try$a.json" > "$OUT/e5_$name.try$a.log" 2>&1
    rc=$?
    if [[ $rc -eq 0 && -s $OUT/e5_$name.try$a.json ]]; then say "$name OK on attempt $a"; return 0; fi
    say "$name attempt $a: rc=$rc"
  done
  return 1
}
say "waiting for rtx_last.sh"
while pgrep -f "final/rtx_last.sh" > /dev/null; do sleep 20; done
run_one llama32_3b $HOME/models/llama32_3b
run_one qwen14b $HOME/models/qwen14b
say "ALL DONE"
