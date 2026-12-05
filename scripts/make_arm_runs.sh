#!/bin/bash
# Create agent runs under runs/arms/.   scripts/make_arm_runs.sh <suffix> <reps> "<arm> <objective>" ["<arm> <objective>" ...]
# With suffix "data" each run gets the trace's sweep pack (runs/sweep-pack/<trace>). Use "-" for no suffix.
cd "$(dirname "$0")/.." || exit 1
P=aisim/python/aisim/.venv/bin/python
SUFFIX=$1; REPS=$2; shift 2
mk() {  # name tune heldout speedup blocks arm objective rep
  local tag=""; local pack=()
  if [ "$SUFFIX" != "-" ]; then tag="-$SUFFIX"; fi
  if [ "$SUFFIX" = "data" ]; then pack=(--sweep-pack "runs/sweep-pack/$1"); fi
  local run="runs/arms/$1-$6-$7$tag-r$8"
  [ -e "$run/run.json" ] && return
  $P agent/make_run.py --name "$1" --tune "traces/$2" --heldout "traces/$3" --speedup "$4" --blocks "$5" --arm "$6" --objective "$7" \
     "${pack[@]}" --out "$run" > "runs/arms/make-$(basename "$run").log" 2>&1 || echo "FAILED $run"
}
for rep in $(seq 1 "$REPS"); do for cell in "$@"; do
  read -r arm obj <<< "$cell"
  mk t1 unicache-t1.train.w240.jsonl unicache-t1.heldout.w240.jsonl 0.5 12999 "$arm" "$obj" "$rep" &
  mk t2 unicache-t2.train.w420.jsonl unicache-t2.heldout.w420.jsonl 1.0 7999 "$arm" "$obj" "$rep" &
  mk t3 unicache-t3.train.w420.jsonl unicache-t3.heldout.w420.jsonl 1.365 12999 "$arm" "$obj" "$rep" &
  wait
done; done
