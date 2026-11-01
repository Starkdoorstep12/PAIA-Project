#!/usr/bin/env bash
# PAIA on turing (RTX 6000 Ada), second venv with vLLM: the E4 library paths that need vLLM
#   vllm_cutlass_fp8_rw, vllm_cutlass_fp8_rw_full, marlin_int4_g128, torch_scaled_mm_fp8_pt_full
# run in new gated sessions e4v_vt{1,2}_<date> on the SAME physical card as the main sessions (card lock file).
# The main venv (torch 2.11) is untouched; the torch-native libraries (_scaled_mm FP8, tinygemm) stay in e4_vt*.
# Steps (PAIA_STEPS, default all): venv smoke pass1 pass2 analyze
#   venv    : node-local venv /scratch/$USER/paia/.venv-vllm, cluster python module, vllm==$VLLM_VER (pulls its own torch)
#   smoke   : build each vLLM op on 3 real shapes, check against the reference (2e-2), capture a CUDA graph; aborts on any failure
#   passN   : bench.run --phase e4 restricted to the vLLM-dependent impls, session e4v_vtN_<date>
#   analyze : bench.analyze on the e4v sessions, then compare_quant with main + e4v sessions -> compare_quant_vt_<date>_with_vllm.txt
# Submit:  PAIA_DATE=20261031 sbatch --nodelist=node01 paia-bench/scripts/slurm_vt_rtx6000ada_vllm.sh
# Same idle gate and ECC rule as slurm_vt_rtx6000ada.sh; exit 6 if this job is not on the card the main sessions used.
#SBATCH -J paia-vt-vllm
#SBATCH -p u22
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000
#SBATCH -c 10
#SBATCH --mem=24G
#SBATCH -t 08:00:00
#SBATCH -o /home/vedant.tejas/paia_work/slurm-%j.out
set -uo pipefail
REPO=${PAIA_REPO:-/home/vedant.tejas/paia_work/paia-full}
cd "$REPO/paia-bench" || { echo "ABORT: no repo at $REPO"; exit 1; }
export PATH=$HOME/cuda-12.9/bin:$PATH
export PAIA_VENV=${PAIA_VENV_VLLM:-/scratch/$USER/paia/.venv-vllm}
VLLM_VER=${PAIA_VLLM_VER:-0.11.0}
export PAIA_GPU="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)"
TAG=rtx6000ada
D=${PAIA_DATE:-$(date +%Y%m%d)}
CONTACT="Vedant Tejas <vedant.tejas25@gmail.com>"
R=scripts/hrun.sh
STEPS="${PAIA_STEPS:-venv smoke pass1 pass2 analyze}"
VLLM_ONLY='"impl": "(vllm_cutlass_fp8_rw|vllm_cutlass_fp8_rw_full|marlin_int4_g128|torch_scaled_mm_fp8_pt_full)"'

echo "job ${SLURM_JOB_ID:-none} on $(hostname) GPU $PAIA_GPU steps: $STEPS date-tag $D vllm $VLLM_VER venv $PAIA_VENV"
nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,ecc.mode.current,persistence_mode --format=csv
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" == "NVIDIA RTX 6000 Ada Generation" ]] || { echo "ABORT: not an RTX 6000 Ada"; exit 2; }
ECC="$(nvidia-smi --query-gpu=ecc.mode.current --format=csv,noheader | head -1)"
[[ "$ECC" == "Disabled" || "${PAIA_ALLOW_ECC:-0}" == "1" ]] || { echo "ABORT: ECC is $ECC on this card; sessions of record use ECC off"; exit 3; }
CARD=results/$TAG/card_vt_${D}.txt
CARD_ID="$PAIA_GPU ecc=$ECC"
[[ -f $CARD ]] || { echo "ABORT: $CARD missing: the main sessions of ${D} have not run on this checkout"; exit 6; }
[[ "$(cat $CARD)" == "$CARD_ID" ]] || { echo "ABORT: main sessions *_vt*_${D} used '$(cat $CARD)', this job got '$CARD_ID'"; exit 6; }

run() { echo; echo "##### $(date -Is) $*"; "$@"; local rc=$?; echo "##### rc=$rc $(date -Is)"; return $rc; }
sess() { run $R python -m bench.run --phase "$1" --session "$2" --platform-tag $TAG --contact "$CONTACT" --no-tmux-check "${@:3}"; }

init_modules() {
  type module >/dev/null 2>&1 && return 0
  local f
  for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/Modules/init/bash /usr/share/lmod/lmod/init/bash; do
    [[ -f $f ]] && { source "$f" >/dev/null 2>&1; break; }
  done
  type module >/dev/null 2>&1
}

PY=""; PYMOD=""
pick_python() {   # python >= 3.10: cluster module first, then system pythons
  local c p
  if init_modules; then
    module load u22/python/3.12.4 >/dev/null 2>&1
    p=$(command -v python3.12) && "$p" -c 'import sys;sys.exit(sys.version_info<(3,10))' && { PY=$p; PYMOD=u22/python/3.12.4; return 0; }
    module unload u22/python/3.12.4 >/dev/null 2>&1
  fi
  for c in python3.12 python3.11 python3.10; do
    p=$(command -v $c 2>/dev/null) && "$p" -c 'import sys;sys.exit(sys.version_info<(3,10))' && { PY=$p; PYMOD=""; return 0; }
  done
  return 1
}

# a venv built on a module python needs that module's environment in every later job too
if [[ -f ${PAIA_VENV}.module ]] && init_modules; then module load "$(cat ${PAIA_VENV}.module)" >/dev/null 2>&1; fi

do_pass() { sess e4 e4v_vt${1}_${D} --only "$VLLM_ONLY"; }

for step in $STEPS; do
  case $step in
    venv)
      if [[ ! -f $PAIA_VENV/.complete ]]; then   # anything half-built (no .complete marker) is rebuilt from scratch
        pick_python || { echo "ABORT: no Python >= 3.10 on $(hostname)"; exit 4; }
        echo "using python $PY ($($PY --version)) module='${PYMOD}'"
        mkdir -p /scratch/$USER/paia/tmp "$(dirname "$PAIA_VENV")"
        export PIP_CACHE_DIR=/scratch/$USER/paia/pipcache TMPDIR=/scratch/$USER/paia/tmp
        rm -rf "$PAIA_VENV"
        if ! run "$PY" -m venv "$PAIA_VENV"; then
          rm -rf "$PAIA_VENV"
          run "$PY" -m venv --without-pip "$PAIA_VENV" || exit 4
          [[ -s /scratch/$USER/paia/get-pip.py ]] || curl -sS -m 60 https://bootstrap.pypa.io/get-pip.py -o /scratch/$USER/paia/get-pip.py || exit 4
          run "$PAIA_VENV/bin/python" /scratch/$USER/paia/get-pip.py || exit 4
        fi
        [[ -n "$PYMOD" ]] && echo "$PYMOD" > "${PAIA_VENV}.module"
        run "$PAIA_VENV/bin/python" -m pip install --upgrade pip || exit 4
        run "$PAIA_VENV/bin/pip" install "vllm==${VLLM_VER}" || exit 4
        run "$PAIA_VENV/bin/pip" install pandas==2.3.3 matplotlib==3.10.9 psutil==7.2.2 PyYAML==6.0.3 scipy || exit 4
        run "$PAIA_VENV/bin/pip" install --upgrade nvidia-ml-py || exit 4
        "$PAIA_VENV/bin/pip" freeze > "$PAIA_VENV/requirements.lock.txt"
        "$PAIA_VENV/bin/pip" check || echo "NOTE: pip check reported conflicts (see above); the smoke step decides whether they matter"
        touch "$PAIA_VENV/.complete"
      fi
      echo "venv ready: $("$PAIA_VENV/bin/python" --version) $(grep -iE '^(torch|vllm)==' "$PAIA_VENV/requirements.lock.txt" | tr '\n' ' ')"
      ;;
    smoke)
      run $R python - <<'PY' || { echo "ABORT: vLLM smoke test failed; no measurements were taken"; exit 8; }
import sys
import torch
import vllm
print("torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability())
import pynvml
assert hasattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons"), "nvidia-ml-py too old for the harness monitor"
from vllm import _custom_ops as ops
assert ops.cutlass_scaled_mm_supports_fp8(89), "vLLM CUTLASS FP8 is not available for sm_89"
from bench.ops.lib_quant import E4_OPS
from bench.timing import Runner
bad = []
for impl in ("vllm_cutlass_fp8_rw", "vllm_cutlass_fp8_rw_full", "torch_scaled_mm_fp8_pt_full", "marlin_int4_g128"):
    for N, K in ((4096, 4096), (28672, 4096), (128256, 4096)):
        op = None
        try:
            op = E4_OPS[impl](M=1, N=N, K=K, model="smoke", layer_name="smoke")
            op.build(2)
            ok, detail = op.check()
            r = Runner(op, 2, "graph", 4)
            r.unit()
            torch.cuda.synchronize()
            us = r.timed(3)[0]
            r.release()
            print(f"{impl:30s} N={N:6d} K={K}: check={ok} {detail} graph {us:.1f} us/op", flush=True)
            if not ok:
                bad.append((impl, N, K))
        except Exception as e:
            print(f"{impl:30s} N={N:6d} K={K}: EXCEPTION {type(e).__name__}: {e}", flush=True)
            bad.append((impl, N, K))
        finally:
            if op is not None:
                op.free()
print("SMOKE", "FAILED" if bad else "OK", bad)
sys.exit(1 if bad else 0)
PY
      ;;
    pass1) do_pass 1 ;;
    pass2) do_pass 2 ;;
    analyze)
      for n in 1 2; do
        run $R python -m bench.analyze --session e4v_vt${n}_${D} --platform-tag $TAG --e1-session e1_vt${n}_${D} --bf16-sessions e2_vt${n}_${D}
      done
      B0=$(python3 -c "import json;print(json.load(open('results/$TAG/e1_vt1_${D}/summary/b0.json'))['R_inf_B0_gbps'])")
      [[ -n "$B0" ]] || { echo "ABORT: no B0 from results/$TAG/e1_vt1_${D}/summary/b0.json"; exit 9; }
      echo "B0 = $B0 GB/s (E1 session 1)"
      { for m in llama31_8b qwen25_7b; do
          $R python ../src/tools/compare_quant.py --b0 "$B0" --model $m \
            --bf16 results/$TAG/e2_vt1_${D} results/$TAG/e2_vt2_${D} \
            --lib results/$TAG/e4_vt1_${D} results/$TAG/e4_vt2_${D} results/$TAG/e4v_vt1_${D} results/$TAG/e4v_vt2_${D} \
            --ours results/$TAG/s{1,3,4}_vt{1,2}_${D}
          echo
        done; } | tee results/$TAG/compare_quant_vt_${D}_with_vllm.txt ;;
    *) echo "unknown step $step" ;;
  esac
done
echo "ALL_DONE $(date -Is)"
