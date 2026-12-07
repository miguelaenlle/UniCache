#!/bin/bash
# Experiment 3: three whole-engine agent runs on T#3 (30 submissions, 60 minutes each), side by side, then the table.
# The run folders are made first (unedited engine checked against the policy runs' submission 0).
# Must be started from a shell where the Claude CLI is logged in.
cd "$(dirname "$0")/../.." || exit 1
P=aisim/python/aisim/.venv/bin/python
for k in 1 2 3; do
  [ -e runs/engine/t3-engine-r$k/submissions/000/report.json ] || \
    $P agent/engine/make_engine_run.py --like runs/arms/t3-both-latency_guard-r1 --out runs/engine/t3-engine-r$k 2>&1 | tail -1
done
printf '%s\n' runs/engine/t3-engine-r1 runs/engine/t3-engine-r2 runs/engine/t3-engine-r3 | xargs -P 3 -n 1 agent/engine/run_one_engine.sh
$P agent/engine/engine_table.py
echo "$(date +%T) whole-engine runs finished"
