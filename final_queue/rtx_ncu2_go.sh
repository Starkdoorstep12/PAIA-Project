#!/usr/bin/env bash
# Rerun of the RTX Nsight profile with the DRAM counter names this chip actually has (dram__bytes_op_read/write).
cd ~/final || exit 1
source ./env.sh
export PATH=/usr/local/cuda/bin:$PATH
out=$(ncu --print-units base --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,gpu__time_duration.sum -k regex:vectorized_elementwise -c 1 "$PY" -c "import torch; x=torch.randn(1<<22,device='cuda'); y=x+1; torch.cuda.synchronize()" 2>&1)
echo "$out" | grep -E "dram__|ERROR"
if echo "$out" | grep -q "ERROR" || echo "$out" | grep "dram__bytes_op_read.sum" | grep -q "n/a" || ! echo "$out" | grep -q "dram__bytes_op_read.sum"; then
  echo "NOT_OK: DRAM counter not available, nothing launched"; exit 1
fi
sed -e 's/dram__bytes_read\.sum/dram__bytes_op_read.sum/g' -e 's/dram__bytes_write\.sum/dram__bytes_op_write.sum/g' \
    -e 's#rtx_last/ncu}#rtx_last/ncu2}#' -e 's/ncu_summary_rtx\.py/ncu_summary_rtx2.py/' -e 's/ncu_summary_rtx\.txt/ncu_summary_rtx2.txt/g' rtx_ncu.sh > rtx_ncu2.sh
sed -e 's/dram__bytes_read\.sum/dram__bytes_op_read.sum/g' -e 's/dram__bytes_write\.sum/dram__bytes_op_write.sum/g' ncu_summary_rtx.py > ncu_summary_rtx2.py
bash -n rtx_ncu2.sh && python3 -m py_compile ncu_summary_rtx2.py || { echo "SYNTAX_FAIL"; exit 1; }
mkdir -p ~/rtx_last/ncu2
(setsid nohup bash rtx_ncu2.sh > ~/rtx_last/ncu2_launch.log 2>&1 < /dev/null &)
echo LAUNCHED
