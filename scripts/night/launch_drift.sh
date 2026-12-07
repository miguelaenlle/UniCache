#!/bin/bash
# Online drift loop on Chutes (scripts/online_drift.py): three repeats side by side, team tuner, 30 minutes per
# re-tune, 8.0x. Start from a shell where the Claude CLI is logged in. Logs: runs/online-drift/r<rep>.log
cd "$(dirname "$0")/../../scripts" || exit 1
mkdir -p ../runs/online-drift
for rep in 1 2 3; do
  ../aisim/python/aisim/.venv/bin/python online_drift.py --rep $rep --speedup 8.0 --minutes 30 > ../runs/online-drift/r$rep.log 2>&1 &
done
wait
echo "$(date +%T) all three repeats finished"
