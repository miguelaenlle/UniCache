#!/bin/bash
# One closed-loop repeat with team re-tunes on period E (table C). Usage: c_lane.sh <rep>
# Settings chosen on period D: hourly check, 3 degraded checks, 1-hour window, lookback 6 h, experience on, at most 2 re-tunes.
cd "$(dirname "$0")" || exit 1
../../aisim/python/aisim/.venv/bin/python loop.py --period E --rep "$1" --start "w0-r$1" --mode full --interval 1 --persist 3 --window 1 \
  --lookback 6 --max-retunes 2 >> ../../runs/online2/loop/E-full.log 2>&1
