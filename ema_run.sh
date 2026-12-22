#!/bin/bash
# Not part of the upstream change. usage: bash ema_run.sh <samples> <seq_len> <eval_windows> [model]
set -eu
N=$1 L=$2 W=$3 M=${4:-Qwen/Qwen3-0.6B}
MAIN=817d9ad FIX=ebe3e8bb9e0d007b0545709a5e2b1226963ffb96
cd /tmp; nproc; nvidia-smi --query-gpu=name --format=csv,noheader || true
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 LOGURU_LEVEL=WARNING
[ -d lc ] || git clone -q https://github.com/SJ-Hariharan/llm-compressor.git lc
pip install -q "compressed-tensors @ git+https://github.com/vllm-project/compressed-tensors@c512886" 2>&1 | tail -2
for t in main:$MAIN fix:$FIX; do
  git -C lc checkout -q ${t#*:}; pip install -q ./lc 2>&1 | tail -2; rm -rf site_${t%%:*}
  pip install -q --no-deps --target site_${t%%:*} ./lc 2>&1 | tail -1
done
pip uninstall -q -y llmcompressor
python -c "import torch,transformers,compressed_tensors as c;print(torch.__version__,transformers.__version__,c.__version__)"
git -C lc show origin/exp/ema:ema_exp.py > ema_exp.py
run() { PYTHONPATH=/tmp/site_$1 python ema_exp.py "$1" "$M" "$2" "$3" "$4" > log_$1 2>&1 || true; grep -E "^\[$1\]" log_$1 || tail -25 log_$1; }
echo "== smoke"; run main 4 64 2
echo "== main vs fix"; run main $N $L $W; run fix $N $L $W
echo "== done in $SECONDS s"
