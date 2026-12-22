#!/bin/bash
# Not part of the upstream change. usage: bash ema_run.sh <samples> <seq_len> <eval_windows> [model]
set -eu
N=$1 L=$2 W=$3 M=${4:-Qwen/Qwen3-0.6B}
MAIN=817d9ad FIX=ebe3e8bb9e0d007b0545709a5e2b1226963ffb96
unset PYTHONPATH; for v in ${!UV_@}; do echo "unset $v=${!v}"; unset $v; done
cd /tmp; nproc; nvidia-smi --query-gpu=name --format=csv,noheader || true
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 LOGURU_LEVEL=WARNING
[ -d lc ] || git clone -q https://github.com/SJ-Hariharan/llm-compressor.git lc
pip install -q uv 2>&1 | tail -1
uv venv -q --clear /tmp/v; export VIRTUAL_ENV=/tmp/v PATH=/tmp/v/bin:$PATH
CT="compressed-tensors @ git+https://github.com/vllm-project/compressed-tensors@c512886"
git -C lc checkout -q $MAIN; echo "$CT" > ov.txt; uv pip install -q --python /tmp/v/bin/python --torch-backend=auto --overrides ov.txt "$CT" ./lc
for t in main:$MAIN fix:$FIX; do
  git -C lc checkout -q ${t#*:}; rm -rf site_${t%%:*} lc/build
  uv pip install -q --python /tmp/v/bin/python --no-deps --reinstall --no-cache --target site_${t%%:*} ./lc
done
uv pip uninstall -q --python /tmp/v/bin/python llmcompressor
diff -rq site_main/llmcompressor site_fix/llmcompressor | grep -v version || true
/tmp/v/bin/python -c "import torch,transformers,compressed_tensors as c;print(torch.__version__,transformers.__version__,c.__version__)"
git -C lc show origin/exp/ema:ema_exp.py > ema_exp.py
run() { PYTHONPATH=/tmp/site_$1 /tmp/v/bin/python ema_exp.py "$1" "$M" "$2" "$3" "$4" > log_$1 2>&1 || true; grep -E "^\[$1\]" log_$1 || tail -25 log_$1; }
echo "== smoke"; run main 4 64 2
echo "== main vs fix"; run main $N $L $W; run fix $N $L $W
echo "== done in $SECONDS s"
