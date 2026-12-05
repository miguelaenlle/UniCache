#!/bin/bash
# Create agent runs for one trace pair.
#   scripts/make_runs.sh <name> <tune> <heldout> <speedup> <blocks> <reps> "<arm> <objective>" ...
# Runs go to runs/arms/<name>-<arm>-<objective>-r<k>; existing ones are left alone.
cd "$(dirname "$0")/.." || exit 1
P=aisim/python/aisim/.venv/bin/python
NAME=$1; TUNE=$2; HELD=$3; X=$4; BLOCKS=$5; REPS=$6; shift 6
for rep in $(seq 1 "$REPS"); do for cell in "$@"; do
  read -r arm obj <<< "$cell"
  run="runs/arms/$NAME-$arm-$obj-r$rep"
  [ -e "$run/run.json" ] && continue
  $P agent/make_run.py --name "$NAME" --tune "traces/$TUNE" --heldout "traces/$HELD" --speedup "$X" --blocks "$BLOCKS" \
     --arm "$arm" --objective "$obj" --out "$run" > "runs/arms/make-$(basename "$run").log" 2>&1 || echo "FAILED $run" &
done; wait; done
