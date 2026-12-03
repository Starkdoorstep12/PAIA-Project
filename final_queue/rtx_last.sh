#!/usr/bin/env bash
# rtx_last.sh: last RTX PRO 5000 slot. Priority order: per-shape timing, Qwen FP8 check, vLLM.
# Every step waits for an idle GPU first; no new step starts after DEADLINE (HHMM).
cd ~/final && source ./env.sh
set -u
export PAIA_REPO=$REPO
export HF_HUB_OFFLINE=1
OUT=${OUT:-$HOME/rtx_last}; mkdir -p "$OUT"
LOG=$OUT/rtx_last.log
DEADLINE=${DEADLINE:-1735}
B0=1240.3
TAG=rtxpro5000
SLP=${SLP:-5}; POLLS=${POLLS:-12}
say() { echo "[$(date +%T)] $*" | tee -a "$LOG"; }
util() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' '; }
idle_wait() {
  local ok=0 u n=0
  while (( ok < POLLS )); do
    u=$(util)
    if [[ $u =~ ^[0-9]+$ ]] && (( u <= 5 )); then ok=$((ok+1)); else ok=0; fi
    n=$((n+1)); (( n > 360 )) && return 1
    sleep "$SLP"
  done
}
late() { (( 10#$(date +%H%M) >= 10#$DEADLINE )); }
step() {   # step NAME OUTFILE CMD...   (stdout+stderr go to OUTFILE)
  local name=$1 of=$2; shift 2
  if late; then say "$name: SKIPPED (past deadline $DEADLINE)"; return 1; fi
  idle_wait || { say "$name: SKIPPED (GPU never idle)"; return 1; }
  say "$name: start; other GPU procs: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"
  "$@" > "$of" 2>&1; local rc=$?
  say "$name: rc=$rc util_after=$(util)%"
  return $rc
}
say "start; B0=$B0 tag=$TAG deadline=$DEADLINE"
# 1. per-shape timing, two passes
for p in 1 2; do
  step "shape pass $p" "$OUT/shape.p$p.txt" "$PY" shape_bench.py --tag $TAG --b0 $B0 --out "$OUT/shape.p$p.json"
done
# 2. Qwen FP8 deviation check with a larger sample
step "qwen fp8 check" "$OUT/qwen_fp8check.log" "$PY" e5_decode.py --model Qwen/Qwen2.5-7B --tag $TAG --b0-gbps $B0 \
  --backends torch,bf16,fp8 --ctx 512 --steps 16 --reps 1 --nchk 96 --time-anyway --out "$OUT/qwen_fp8check.json"
# 3. vLLM (needs Python.h for Triton)
INC=${PYINC:-$("$PY" -c "import sysconfig;print(sysconfig.get_paths()['include'])" 2>/dev/null)}
if [[ -f $INC/Python.h ]]; then
  export CPATH=$INC${CPATH:+:$CPATH}; say "vLLM: CPATH=$INC"
  for mq in "meta-llama/Llama-3.1-8B:none:llama_bf16" "meta-llama/Llama-3.1-8B:fp8:llama_fp8" "Qwen/Qwen2.5-7B:none:qwen_bf16" "Qwen/Qwen2.5-7B:fp8:qwen_fp8"; do
    IFS=: read -r m q n <<< "$mq"
    step "vllm $n" "$OUT/vllm_$n.log" timeout 1500 "$PY" vllm_decode.py --model "$m" --quant "$q" --ctx 128 --util 0.5 --no-inductor --max-batched 2048 --out "$OUT/vllm_$n.json"
  done
else
  say "vLLM: SKIPPED, no Python.h under $INC"
fi
say "ALL DONE, results in $OUT"
