#!/bin/bash
# One independent agent run of the online-serving experiment (docs/online-serving.md).
#   bash scripts/online_serving/agent_run.sh <windows dir> <i> [lag=2]
#   TIME_LIMIT_MIN=45 LOAD=8 bash scripts/online_serving/agent_run.sh <windows dir> <i>
# TIME_LIMIT_MIN: hard wall-clock cap on the agent (TOLERANCE_MIN for a replay in flight, default
# 10 %). LOAD: one request-rate multiplier for both windows (use with windows that were not
# load-normalized). MAX_SUB: submission cap (default 20). EXPERIENCE: comma-separated earlier run
# folders, oldest first, for the experiential loop (label gets "-exp"). REPLAY_CACHE: folder for
# reusing baseline and starting-policy replays across runs on the same window. TUNE_ALL=1: tune on
# every window up to w<i> (w1..w<i>), not only w<i> (label gets "-all").
# The agent tunes on window w<i> and its selected policy is deployed (scored once) on w<i+lag>.
# Agent setup as in the QTTFT experiment (v2 interface, start from LRU, objective mean QTTFT,
# A100-3B config, aggregate feedback, eval replayed once at the end), with two changes that keep
# sandboxed replays affordable on long prompts: 16-token blocks (33,177 blocks, the same 0.53 M
# tokens of KV) and up to 20 submissions.
# Log: result/online-serving/agent-runs/<trace>-p<i>.log. Needs `claude auth login` first.
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=$1 i=$2 lag=${3:-2}
limit=${TIME_LIMIT_MIN:-} load=${LOAD:-1} tol=${TOLERANCE_MIN:-} maxsub=${MAX_SUB:-20}
exp=${EXPERIENCE:-} cache=${REPLAY_CACHE:-} all=${TUNE_ALL:-} also=""
if [ -n "$all" ]; then for k in $(seq 1 $((i - 1))); do also="${also:+$also,}$dir/w$k"; done; fi
label="$(basename "$dir")-x$load${limit:+-cap$limit}${all:+-all}${exp:+-exp}-p$i"
out=result/online-serving/agent-runs
mkdir -p "$out"
exec caffeinate -i .venv-sim312/bin/python scripts/online_serving/run_window_agent.py "$label" \
  "$dir/w$i" "$dir/w$((i + lag))" ${limit:+--time-limit-min "$limit"} ${tol:+--tolerance-min "$tol"} \
  ${exp:+--experience "$exp"} ${also:+--also-tune-on "$also"} ${cache:+--replay-cache "$cache"} --load "$load" \
  --serving_model llama-3.2-3b-instruct --coding_model claude:opus \
  --policy-interface v2 --start-policy LRU --objective ttft \
  --timing aic --aic-system a100_sxm --gpu-blocks 33177 --block-size 16 --max-num-seqs 32 \
  --compare LRU --require-baselines LRU \
  --max-submissions "$maxsub" --debug --normal-cli-auth --feedback aggregate --eval-timing end > "$out/$label.log" 2>&1
