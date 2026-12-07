#!/bin/bash
# Scheduling-only single-agent runs scored on mean latency with the p99 limit, for the lever comparison:
# three more on T#1, T#2, T#3 (r4 to r6) and three on each of the other six traces (r1 to r3). Same tune window,
# load and cache size as the joint runs of the same trace (runs/arms/<trace>-both-latency_guard-r1/run.json).
#   scripts/night/make_sched_runs.sh [arm]        arm: sched (default) or kv
cd "$(dirname "$0")/../.." || exit 1
P=aisim/python/aisim/.venv/bin/python
ARM=${1:-sched}
mk() {  # trace-key rep
  local fam=$1 run="runs/arms/$1-$ARM-latency_guard-r$2"
  [ -e "$run/submissions/000/report.json" ] && return
  rm -rf "$run"
  read -r tune held speed blocks <<< "$(python3 -c "
import json; c = json.load(open('runs/arms/$fam-both-latency_guard-r1/run.json'))
print(c['tune_source'], c['heldout_source'], c['speedup'], c['blocks'])")"
  $P agent/make_run.py --name "$fam" --tune "traces/$tune" --heldout "traces/$held" --speedup "$speed" --blocks "$blocks" --arm "$ARM" \
     --objective latency_guard --out "$run" > "runs/arms/make-$(basename "$run").log" 2>&1 || echo "FAILED $run"
}
for fam in t1 t2 t3 t7 fi ch bc bt mt; do
  have=$(ls -d runs/arms/$fam-$ARM-latency_guard-r? 2>/dev/null | wc -l)
  first=1; [ "$ARM" = sched ] && case $fam in t1|t2|t3) first=4;; esac
  for rep in $first $((first + 1)) $((first + 2)); do mk $fam $rep & done
  wait
done
ls -d runs/arms/*-$ARM-latency_guard-r? | wc -l
