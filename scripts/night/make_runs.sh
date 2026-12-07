#!/bin/bash
# Run folders for the night of 5 to 6 December.   scripts/night/make_runs.sh <reps>
#   1   the team (agent/run_glia.sh) on the five traces it has not run on, same tune window, load and cache size as the
#       single-agent runs of the same cell (read from runs/arms/<trace>-both-latency_guard-r1/run.json)
#   2A  the same team on T#3 with the raw goodput score              runs/glia/t3-both-goodput-glia-r<k>
#   2B  the same team on T#2 tuned in the untuned simulator          runs/glia/t2-both-latency_guard-glia-untuned-r<k>
cd "$(dirname "$0")/../.." || exit 1
P=aisim/python/aisim/.venv/bin/python
mk() {  # trace-key objective out-dir [extra make_run flags]
  local fam=$1 obj=$2 run=$3; shift 3
  [ -e "$run/run.json" ] && return
  read -r tune held speed blocks <<< "$(python3 -c "
import json; c = json.load(open('runs/arms/$fam-both-latency_guard-r1/run.json'))
print(c['tune_source'], c['heldout_source'], c['speedup'], c['blocks'])")"
  $P agent/make_run.py --name "$fam" --tune "traces/$tune" --heldout "traces/$held" --speedup "$speed" --blocks "$blocks" --arm both \
     --objective "$obj" "$@" --out "$run" > "runs/glia/make-$(basename "$run").log" 2>&1 || echo "FAILED $run"
}
for rep in $(seq 1 "$1"); do
  for fam in t1 t7 fi ch bt; do mk $fam latency_guard "runs/glia/$fam-both-latency_guard-glia-r$rep" & done
  mk t3 goodput "runs/glia/t3-both-goodput-glia-r$rep" &
  mk t2 latency_guard "runs/glia/t2-both-latency_guard-glia-untuned-r$rep" --untuned-timing &
  wait
done
ls -d runs/glia/*-r? | wc -l
