#!/bin/bash
# One T#1 x2 agent run for docs/qttft-agent-feedback-experiment.md.
#   bash scripts/paper_repro/agent_feedback_run.sh <label> <aggregate|detailed>
# Log: result/paper-repro/agent-feedback/<label>.log. Needs `claude auth login` first.
set -euo pipefail
cd "$(dirname "$0")/../.."
label=$1 mode=$2
out=result/paper-repro/agent-feedback
mkdir -p "$out"
exec caffeinate -i ./policy-agent run --trace hybrid-t1 --load 2 \
  --serving_model llama-3.2-3b-instruct --coding_model claude:opus \
  --policy-interface v2 --start-policy LRU --objective ttft \
  --timing aic --aic-system a100_sxm --gpu-blocks 66355 --block-size 8 --max-num-seqs 32 \
  --compare UniCache,LRU,LFU,FIFO,LeCaR,ARC,WA --require-baselines LRU UniCache \
  --max-submissions 30 --debug --normal-cli-auth --feedback "$mode" > "$out/$label.log" 2>&1
