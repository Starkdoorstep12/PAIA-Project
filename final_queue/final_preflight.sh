#!/usr/bin/env bash
# final_preflight.sh TAG [--gpu]      (override discovery with REPO=... PY=... in the environment)
# Without --gpu it only reads (nvidia-smi queries, files, imports): safe to run while somebody else uses the GPU.
# With --gpu it also loads the kernel library, measures the plain read bandwidth and tests Nsight Compute.
# Writes env.sh next to this script (PY, REPO, HF offline flag) and ends with READY or a list of PROBLEMs.
TAG=${1:?tag}; GPU=0; [[ ${2:-} == --gpu ]] && GPU=1
HERE=$(cd "$(dirname "$0")" && pwd)
PROB=()
say() { echo; echo "=== $*"; }
say "host"; date; hostname; whoami; echo "HOME=$HOME"; df -h "$HOME" 2>/dev/null | tail -n 1
say "GPU"; nvidia-smi --query-gpu=index,name,driver_version,compute_cap,utilization.gpu,memory.used,memory.total,power.limit --format=csv 2>&1 | head -6
nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv,noheader 2>&1 | head -8
say "busiest python/vllm processes on this machine"; ps -eo user:14,pid,etime,pcpu,cmd --sort=-pcpu 2>/dev/null | grep -E "python|vllm" | grep -v grep | head -6 | cut -c1-170
say "home directory (booking / queue scripts)"; ls "$HOME" 2>/dev/null | head -40 | tr '\n' ' '; echo
[[ -f $HOME/queue_rtx.sh ]] && { echo "--- head of ~/queue_rtx.sh"; head -n 25 "$HOME/queue_rtx.sh" | cut -c1-160; }

say "repository (needs src/paia_gemv/loader.py)"
if [[ -z ${REPO:-} ]]; then
  mapfile -t CAND < <(find "$HOME" -maxdepth 4 -path '*src/paia_gemv/loader.py' 2>/dev/null | sed 's#/src/paia_gemv/loader.py##' | head -6)
  printf 'candidate: %s\n' "${CAND[@]:-none}"
  REPO=${CAND[0]:-}
fi
echo "REPO=$REPO"
[[ -n $REPO && -f $REPO/src/paia_gemv/loader.py ]] || PROB+=("no repository with src/paia_gemv/loader.py found: set REPO=")
[[ -f $REPO/src/tuned/$TAG.json ]] && echo "tuned file: $REPO/src/tuned/$TAG.json" || PROB+=("missing $REPO/src/tuned/$TAG.json (kernels would run with default variants)")
ls "$REPO/src/tuned" 2>/dev/null | tr '\n' ' '; echo
( cd "$REPO" 2>/dev/null && git log -1 --format='git %h %ci %s' 2>/dev/null | cut -c1-120 )

say "python environment (needs torch+cuda, vllm, pynvml, transformers)"
probe() { timeout 120 "$1" - <<'PYEOF' 2>/dev/null
import importlib, json
o = {}
for m in ("torch", "vllm", "pynvml", "transformers", "datasets"):
    try:
        o[m] = getattr(importlib.import_module(m), "__version__", "ok")
    except Exception:
        o[m] = "MISSING"
try:
    import torch
    o["cuda"] = bool(torch.cuda.is_available())
    o["cc"] = list(torch.cuda.get_device_capability(0)) if o["cuda"] else None
except Exception:
    pass
print(json.dumps(o))
PYEOF
}
if [[ -z ${PY:-} ]]; then
  mapfile -t PC < <(ls -d "$HOME"/.venv*/bin/python "$HOME"/*/.venv*/bin/python "$HOME"/*/venv*/bin/python "$HOME"/*/*/.venv*/bin/python 2>/dev/null | head -6; command -v python3)
else PC=("$PY"); fi
PY=""
for p in "${PC[@]}"; do
  j=$(probe "$p"); echo "$p -> $j"
  if [[ -z $PY ]] && echo "$j" | grep -q '"vllm": "[0-9]' && echo "$j" | grep -q '"pynvml": "[^M]' && echo "$j" | grep -q '"torch": "[0-9]' && echo "$j" | grep -q '"cuda": true'; then PY=$p; fi
done
echo "PY=$PY"
[[ -n $PY ]] || PROB+=("no python with torch(cuda)+vllm+pynvml: set PY=")
CC=$(echo "$j" | grep -o '"cc": \[[^]]*\]'); [[ -n $PY ]] && echo "compute capability of the chosen python: $("$PY" -c "import torch;print(torch.cuda.get_device_capability(0))" 2>/dev/null)"

say "models and network"
HF=${HF_HOME:-$HOME/.cache/huggingface}; echo "HF_HOME=${HF_HOME:-unset} (looking in $HF/hub)"
for m in models--meta-llama--Llama-3.1-8B models--Qwen--Qwen2.5-7B; do
  if ls -d "$HF/hub/$m"/snapshots/*/ >/dev/null 2>&1; then echo "cached: $m ($(du -sh "$HF/hub/$m" 2>/dev/null | cut -f1))"; else echo "NOT CACHED: $m"; MISSING=1; fi
done
if curl -sI --max-time 6 https://huggingface.co 2>/dev/null | head -n 1 | grep -q " 200\| 301\| 302"; then echo "huggingface.co reachable"; NET=1; else echo "huggingface.co NOT reachable"; NET=0; fi
OFF=""
if [[ ${MISSING:-0} == 1 && $NET == 0 ]]; then PROB+=("models not cached and no network: cannot load them"); fi
[[ ${MISSING:-0} == 0 && $NET == 0 ]] && OFF="export HF_HUB_OFFLINE=1" && echo "-> will run with HF_HUB_OFFLINE=1"

if (( GPU )); then
  say "--gpu checks"
  ( cd "$HERE" && PAIA_REPO=$REPO "$PY" -c "
import sys; sys.path.insert(0, '$REPO/src')
from paia_gemv.loader import GemvLib
l = GemvLib(); print('GemvLib ok', l.path, 'variants', len(l.variants), len(l.variants_fp8), len(l.variants_int4))" 2>&1 | tail -n 3 ) || PROB+=("GemvLib failed to load")
  echo "plain read bandwidth: $(cd "$HERE" && "$PY" bwcheck.py 2>&1 | tail -n 1)"
  if command -v ncu >/dev/null 2>&1; then
    echo "ncu: $(command -v ncu)"
    o=$(timeout 180 ncu --csv --metrics gpu__time_duration.sum "$PY" -c "import torch;x=torch.ones(1<<22,device='cuda');x.sum();torch.cuda.synchronize()" 2>&1 | tail -n 6)
    if echo "$o" | grep -q "ERR_NVGPUCTRPERM"; then echo "ncu: BLOCKED by GPU performance-counter permission (ERR_NVGPUCTRPERM): the Nsight step will produce no data; use --no-ncu"
    elif echo "$o" | grep -q "gpu__time_duration"; then echo "ncu: works"
    else echo "ncu: unclear:"; echo "$o" | cut -c1-160; fi
  else echo "ncu: not found (use --no-ncu)"; fi
fi

say "self-tests (CPU only, a minute)"
if [[ -n $PY && -n $REPO ]]; then
  for t in e5_decode batch_cross vllm_decode; do
    o=$(cd "$HERE" && CUDA_VISIBLE_DEVICES= PAIA_REPO=$REPO timeout 900 "$PY" $t.py --selftest 2>&1 | grep -E "SELFTEST|Traceback|Error" | tail -n 2)
    echo "$t: $o"; echo "$o" | grep -q "SELFTEST OK" || PROB+=("$t self-test failed")
  done
fi

{ echo "export PY=$PY"; echo "export REPO=$REPO"; [[ -n $OFF ]] && echo "$OFF"; } > "$HERE/env.sh"
say "env.sh"; cat "$HERE/env.sh"
say "verdict"
if (( ${#PROB[@]} == 0 )); then echo "READY (tag $TAG)"; else for p in "${PROB[@]}"; do echo "PROBLEM: $p"; done; fi
