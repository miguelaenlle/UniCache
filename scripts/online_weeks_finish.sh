#!/bin/bash
# Build results/online-chutes.md when the Chutes online runs end: once when the re-tune arm is done (its whole-week
# replays are then cached), again when the experiential chains are done.   scripts/online_weeks_finish.sh <speedup>
cd "$(dirname "$0")/.." || exit 1
X=$1
count() { ls runs/online-agents/chw-"$1"-r*.finished 2>/dev/null | wc -l; }
until [ "$(count retune)" -ge 3 ]; do sleep 60; done
echo "$(date +%T) re-tune arm finished; scoring whole weeks"
(cd scripts && ../aisim/python/aisim/.venv/bin/python online_weeks_table.py --speedup "$X" --jobs 6 > ../runs/status/online-chutes-table.log 2>&1)
echo "$(date +%T) first table written"
until [ "$(count experience)" -ge 3 ]; do sleep 60; done
echo "$(date +%T) experiential chains finished; scoring whole weeks"
(cd scripts && ../aisim/python/aisim/.venv/bin/python online_weeks_table.py --speedup "$X" --jobs 6 > ../runs/status/online-chutes-table.log 2>&1)
echo "$(date +%T) final table written: results/online-chutes.md"
