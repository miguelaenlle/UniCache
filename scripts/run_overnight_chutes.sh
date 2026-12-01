#!/usr/bin/env bash
# Chutes online-adaptation experiment.
#
# Timing (post-RStudio, chutes-test w1, 688 sessions):
#   Single replay: ~2.9 min
#   Official submission (tune+eval): ~5.8 min
#   Free exploration (tune only): ~2.9 min
#
# --batch-workers 1  (default) Run submit_batch sequentially. Required on Mac
#                    (8 GB RAM causes memory pressure with 2 parallel vLLM instances).
# --batch-workers 2  Use on a multi-core server with >=32 GB RAM (e.g. GH200).
#                    Gives ~1.96x wall-time speedup for submit_batch calls.
#
# Runs are independent: B and C start even if A fails.
cd "$(dirname "$0")/.."
source .venv-sim312/bin/activate

# Change --batch-workers to 2 on a multi-core server (GH200, etc.)
BASE="--trace TaskData/OnlineServing/chutes-test
  --serving-model llama-3.2-1b-instruct
  --coding-model claude:opus
  --start-policy LRU
  --policy-interface v2
  --gpu-blocks 33177
  --block-size 16
  --normal-cli-auth
  --max-submissions 3
  --fast-budget 5
  --batch-workers 1
  --time-limit 3600"

echo "=== Run A: 1-hour window, 3 official + 5 free exploration attempts ==="
python scripts/online_runner.py $BASE \
  2>&1 | tee result/online-chutes-A.log || echo "Run A exited with error, continuing."

echo "=== Run B: second independent run ==="
python scripts/online_runner.py $BASE \
  2>&1 | tee result/online-chutes-B.log || echo "Run B exited with error, continuing."

echo "=== Run C: third run for variance ==="
python scripts/online_runner.py $BASE \
  2>&1 | tee result/online-chutes-C.log || echo "Run C exited with error, continuing."

echo "=== All runs complete. Check result/online-agent/ for CSVs. ==="
