#!/usr/bin/env bash
# rtx_vllm.sh: vLLM BF16/FP8 on Llama-3.1-8B and Qwen2.5-7B, loading from the local snapshot folders.
cd ~/final && source ./env.sh
set -u
export PAIA_REPO=$REPO
export HF_HUB_OFFLINE=1
export CPATH=$HOME/pyhdr/usr/include/python3.12:$HOME/pyhdr/usr/include/x86_64-linux-gnu/python3.12
OUT=${OUT:-$HOME/rtx_last/vllm2}; mkdir -p "$OUT"
LOG=$OUT/rtx_vllm.log
DEADLINE=${DEADLINE:-1735}
say() { echo "[$(date +%T)] $*" | tee -a "$LOG"; }
util() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' '; }
idle_wait() {
  local ok=0 n=0 u
  while (( ok < ${POLLS:-12} )); do
    u=$(util)
    if [[ $u =~ ^[0-9]+$ ]] && (( u <= 5 )); then ok=$((ok+1)); else ok=0; fi
    n=$((n+1)); (( n > 1500 )) && return 1
    sleep "${SLP:-5}"
  done
}
late() { (( 10#$(date +%H%M) >= 10#$DEADLINE )); }
CACHE=${HFC:-$("$PY" -c "from huggingface_hub.constants import HF_HUB_CACHE;print(HF_HUB_CACHE)" 2>/dev/null)}
snap() { ls -d "$CACHE"/models--"$1"/snapshots/*/ 2>/dev/null | head -1 | sed 's:/$::'; }
say "start; cache=$CACHE"
while pgrep -f "final/rtx_sizes.sh" > /dev/null; do sleep 20; done
for mq in "meta-llama--Llama-3.1-8B:none:llama_bf16" "meta-llama--Llama-3.1-8B:fp8:llama_fp8" "Qwen--Qwen2.5-7B:none:qwen_bf16" "Qwen--Qwen2.5-7B:fp8:qwen_fp8"; do
  IFS=: read -r d q n <<< "$mq"
  p=$(snap "$d")
  [[ -n $p && -f $p/config.json ]] || { say "vllm $n: SKIPPED, no local snapshot for $d under $CACHE"; continue; }
  late && { say "vllm $n: SKIPPED (past deadline)"; continue; }
  idle_wait || { say "vllm $n: SKIPPED (GPU never idle)"; continue; }
  say "vllm $n: start ($p); other GPU procs: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"
  timeout 1500 "$PY" vllm_decode.py --model "$p" --quant "$q" --ctx 128 --util 0.6 --no-inductor --max-batched 2048 --out "$OUT/vllm_$n.json" > "$OUT/vllm_$n.log" 2>&1
  say "vllm $n: rc=$? util_after=$(util)%"
done
say "ALL DONE"
