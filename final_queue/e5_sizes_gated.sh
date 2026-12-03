#!/usr/bin/env bash
# e5_sizes_gated.sh: Llama-3.2-3B and Qwen2.5-14B whole-token decode on GB10.
# Idle gate before every attempt (util <= 5% for 12 polls x 5 s), up to 3 attempts per model.
set -u
source ~/final/env.sh
: "${REPO:=$HOME/paia-vt}"; export PAIA_REPO=$REPO
export HF_HUB_OFFLINE=1
OUT=${OUT:-$HOME/final_dgxspark_gb10}; mkdir -p "$OUT"
DL=${DL:-$HOME/dl_models.log}
cd ~/final
LOG=$OUT/e5_sizes_gated.log
BK=torch,torch_pad2,bf16,fp8,int4,scaledmm_fp8,marlin_int4,tinygemm_int4
say() { echo "$(date +%T) $*" | tee -a "$LOG"; }
idle_gate() {
  local ok=0 n=0 u
  while (( ok < 12 )); do
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')
    if [[ $u =~ ^[0-9]+$ ]] && (( u <= 5 )); then ok=$((ok+1)); else ok=0; fi
    n=$((n+1)); (( n > 720 )) && return 1
    sleep "${POLL:-5}"
  done
  return 0
}
run_one() {
  local name=$1 model=$2 a rc
  for a in 1 2 3; do
    say "$name attempt $a: waiting for idle GPU"
    idle_gate || { say "$name attempt $a: gate timeout"; continue; }
    say "$name attempt $a: running; other GPU processes:"
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> "$LOG" 2>&1
    $PY e5_decode.py --model "$model" --tag gb10 --b0-gbps 255.9 --backends "$BK" \
      --ctx-list 128,512,2048,4096 --power --tune --time-anyway --reps 5 \
      --out "$OUT/e5_$name.try$a.json" > "$OUT/e5_$name.try$a.log" 2>&1
    rc=$?
    if [[ $rc -eq 0 && -s $OUT/e5_$name.try$a.json ]]; then say "$name OK on attempt $a"; return 0; fi
    say "$name attempt $a: rc=$rc"
  done
  return 1
}
run_one llama32_3b meta-llama/Llama-3.2-3B
say "waiting for Qwen2.5-14B download"
while pgrep -f dl_models.py > /dev/null; do sleep 30; done
say "waiting for >= 80 GB available memory before the 14B"
while (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) < ${MINMEM:-80} )); do sleep 30; done
if grep -q "ALL DONE" "$DL"; then run_one qwen14b Qwen/Qwen2.5-14B; else say "download did not finish; 14B skipped"; fi
say "ALL DONE"
