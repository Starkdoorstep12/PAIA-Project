#!/usr/bin/env bash
# PAIA on turing (RTX 6000 Ada): one Slurm job = one physical GPU for every session of the set (same card, same ECC state).
# Steps (PAIA_STEPS, default all): venv build test env tune pass1 pass2 analyze
#   venv    : node-local venv in /scratch (python >= 3.10, torch 2.11.0+cu128), rebuilt if missing on this node
#   build   : libpaia_gemv.so for sm_89 (nvcc 12.9 from ~/cuda-12.9)
#   tune    : DEV sweep of the kernel variants per real shape (writes src/tuned/rtx6000ada.json); not a result
#   passN   : gated sessions e1, e2, s1, s3, s4 and e4 (torch-native libraries only: _scaled_mm FP8, tinygemm INT4)
#   analyze : harness analysis plus src/tools/compare_quant.py (per token and per shape)
# Submit:  sbatch -w node01 --export=ALL,PAIA_DATE=YYYYMMDD paia-bench/scripts/slurm_vt_rtx6000ada.sh
# The harness idle gate is unchanged. Aborts if the card has ECC enabled (sessions of record use ECC off).
#SBATCH -J paia-vt-ada
#SBATCH -p u22
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000
#SBATCH -c 10
#SBATCH --mem=24G
#SBATCH -t 12:00:00
#SBATCH -o /home/vedant.tejas/paia_work/slurm-%j.out
set -uo pipefail
REPO=${PAIA_REPO:-/home/vedant.tejas/paia_work/paia-full}
cd "$REPO/paia-bench" || { echo "ABORT: no repo at $REPO"; exit 1; }
export PATH=$HOME/cuda-12.9/bin:$PATH
export PAIA_VENV=${PAIA_VENV:-/scratch/$USER/paia/.venv-host}
export PAIA_GPU="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)"
TAG=rtx6000ada
D=${PAIA_DATE:-$(date +%Y%m%d)}
CONTACT="Vedant Tejas <vedant.tejas25@gmail.com>"
R=scripts/hrun.sh
STEPS="${PAIA_STEPS:-venv build test env tune pass1 pass2 analyze}"
ENV_S=env_vt_${D}
E4ONLY='"impl": "(torch_scaled_mm_fp8_pt|torch_scaled_mm_fp8_pt_full|tinygemm_int4_g128)"'

echo "job ${SLURM_JOB_ID:-none} on $(hostname) GPU $PAIA_GPU steps: $STEPS date-tag $D"
nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,ecc.mode.current,persistence_mode --format=csv
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" == "NVIDIA RTX 6000 Ada Generation" ]] || { echo "ABORT: not an RTX 6000 Ada"; exit 2; }
ECC="$(nvidia-smi --query-gpu=ecc.mode.current --format=csv,noheader | head -1)"
[[ "$ECC" == "Disabled" || "${PAIA_ALLOW_ECC:-0}" == "1" ]] || { echo "ABORT: ECC is $ECC on this card; sessions of record use ECC off. Resubmit, or PAIA_ALLOW_ECC=1 for a clearly labelled ECC-on set"; exit 3; }
mkdir -p results/$TAG
CARD=results/$TAG/card_vt_${D}.txt
CARD_ID="$PAIA_GPU ecc=$ECC"
if [[ -f $CARD && "$(cat $CARD)" != "$CARD_ID" ]]; then
  echo "ABORT: sessions *_vt*_${D} were started on '$(cat $CARD)', this job got '$CARD_ID'"; exit 6
fi
[[ -f $CARD ]] || echo "$CARD_ID" > $CARD

run() { echo; echo "##### $(date -Is) $*"; "$@"; local rc=$?; echo "##### rc=$rc $(date -Is)"; return $rc; }
sess() { run $R python -m bench.run --phase "$1" --session "$2" --platform-tag $TAG --contact "$CONTACT" --no-tmux-check "${@:3}"; }

init_modules() {   # make the `module` command available in a batch shell
  type module >/dev/null 2>&1 && return 0
  local f
  for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/Modules/init/bash /usr/share/lmod/lmod/init/bash; do
    [[ -f $f ]] && { source "$f" >/dev/null 2>&1; break; }
  done
  type module >/dev/null 2>&1
}

PY=""; PYMOD=""
pick_python() {   # sets PY (python >= 3.10) and PYMOD (module to load, or empty): cluster module first, then system pythons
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

rm_own_stale_lock() {   # the dev sweep refuses on any lock; remove only our own lock whose process is gone
  local L=/tmp/paia_bench.lock pid
  [[ -f $L && "$(stat -c %U $L)" == "$(id -un)" ]] || return 0
  pid=$(python3 -c "import json;print(json.load(open('$L'))['pid'])" 2>/dev/null)
  kill -0 "${pid:-0}" 2>/dev/null || rm -f $L
}

do_pass() {   # one full set of gated sessions; n = 1 or 2
  local n=$1
  sess e1 e1_vt${n}_${D}
  sess e2 e2_vt${n}_${D}
  sess s1 s1_vt${n}_${D}
  sess s3 s3_vt${n}_${D}
  sess s4 s4_vt${n}_${D}
  sess e4 e4_vt${n}_${D} --only "$E4ONLY"
}

for step in $STEPS; do
  case $step in
    venv)
      if [[ ! -x $PAIA_VENV/bin/pip ]]; then   # a half-built venv (no pip) is rebuilt
        pick_python || { echo "ABORT: no Python >= 3.10 on $(hostname)"; exit 4; }
        echo "using python $PY ($($PY --version)) module='${PYMOD}'"
        rm -rf "$PAIA_VENV"; mkdir -p "$(dirname "$PAIA_VENV")"; export PIP_CACHE_DIR=/scratch/$USER/paia/pipcache
        if ! run "$PY" -m venv "$PAIA_VENV"; then   # e.g. no ensurepip: make the venv without pip and bootstrap pip
          rm -rf "$PAIA_VENV"
          run "$PY" -m venv --without-pip "$PAIA_VENV" || exit 4
          curl -sS -m 60 https://bootstrap.pypa.io/get-pip.py -o /scratch/$USER/paia/get-pip.py || exit 4
          run "$PAIA_VENV/bin/python" /scratch/$USER/paia/get-pip.py || exit 4
        fi
        [[ -n "$PYMOD" ]] && echo "$PYMOD" > "${PAIA_VENV}.module"
        run "$PAIA_VENV/bin/python" -m pip install --upgrade pip || exit 4
        run "$PAIA_VENV/bin/pip" install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 || exit 4
        run "$PAIA_VENV/bin/pip" install numpy==2.2.6 pandas==2.3.3 matplotlib==3.10.9 psutil==7.2.2 PyYAML==6.0.3 scipy nvidia-ml-py || exit 4
        "$PAIA_VENV/bin/pip" freeze > "$PAIA_VENV/requirements.lock.txt"
      fi
      "$PAIA_VENV/bin/python" - <<'PY' || { echo "ABORT: torch cannot use this GPU"; exit 5; }
import torch
assert torch.cuda.is_available(), "torch sees no GPU"
arch = torch.cuda.get_arch_list()
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0), "arch", arch)
cc = torch.cuda.get_device_capability()
assert any(a.startswith("sm_") and a[3:].isdigit() and divmod(int(a[3:]), 10)[0] == cc[0] and divmod(int(a[3:]), 10)[1] <= cc[1] for a in arch), f"no compatible SASS for sm_{cc[0]}{cc[1]} in {arch}"
x = torch.randn(1024, 1024, device="cuda"); print("matmul ok", bool(torch.isfinite(x @ x).all()))
PY
      ;;
    build) NVCC=$HOME/cuda-12.9/bin/nvcc GENCODE="-gencode arch=compute_89,code=sm_89" run bash ../src/paia_gemv/build.sh || exit 7 ;;
    test)  run $R python -m tests.test_resume
           run $R python ../src/tests/test_gemv_bf16.py ;;
    env)   run $R python -m bench.env --session $ENV_S --platform-tag $TAG --probe-ncu
           run $R python -m bench.selfcheck --session $ENV_S --platform-tag $TAG ;;
    tune)  rm_own_stale_lock
           for k in bf16 fp8 int4; do
             run $R python ../src/tools/dev_sweep_bf16.py --platform-tag $TAG --kind $k --all-real --write-tuned
           done ;;
    pass1) do_pass 1 ;;
    pass2) do_pass 2 ;;
    analyze)
      for n in 1 2; do
        E1=e1_vt${n}_${D}; E2=e2_vt${n}_${D}; E4=e4_vt${n}_${D}
        run $R python -m bench.analyze --session $E1 --platform-tag $TAG
        run $R python -m bench.analyze --session $E2 --platform-tag $TAG --e1-session $E1
        run $R python -m bench.analyze --session $E4 --platform-tag $TAG --e1-session $E1 --bf16-sessions $E2
      done
      B0=$(python3 -c "import json;print(json.load(open('results/$TAG/e1_vt1_${D}/summary/b0.json'))['R_inf_B0_gbps'])")
      echo "B0 = $B0 GB/s (E1 session 1)"
      { for m in llama31_8b qwen25_7b; do
          $R python ../src/tools/compare_quant.py --b0 "$B0" --model $m \
            --bf16 results/$TAG/e2_vt1_${D} results/$TAG/e2_vt2_${D} \
            --lib results/$TAG/e4_vt1_${D} results/$TAG/e4_vt2_${D} \
            --ours results/$TAG/s{1,3,4}_vt{1,2}_${D}
          echo
        done; } | tee results/$TAG/compare_quant_vt_${D}.txt ;;
    *) echo "unknown step $step" ;;
  esac
done
echo "ALL_DONE $(date -Is)"
