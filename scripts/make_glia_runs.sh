#!/bin/bash
# Create the Glia-style multi-agent runs (agent/run_glia.sh): joint arm, mean latency with the p99 limit, on the
# four traces compared with the single agent.   scripts/make_glia_runs.sh <reps> [tag]
# tag (for the role ablations): the run folders get -glia-<tag>-r<k>; start them with the matching environment,
# GLIA_SUPERVISOR=0 for "nosup" and GLIA_ABLATE=0 for "noabl".
cd "$(dirname "$0")/.." || exit 1
P=aisim/python/aisim/.venv/bin/python
mkdir -p runs/glia
TAG=${2:-}
mk() {  # name tune heldout speedup blocks rep
  local run="runs/glia/$1-both-latency_guard-glia${TAG:+-$TAG}-r$6"
  [ -e "$run/run.json" ] && return
  $P agent/make_run.py --name "$1" --tune "traces/$2" --heldout "traces/$3" --speedup "$4" --blocks "$5" --arm both --objective latency_guard \
     --out "$run" > "runs/glia/make-$1${TAG:+-$TAG}-r$6.log" 2>&1 || echo "FAILED $run"
}
for rep in $(seq 1 "$1"); do
  mk t2 unicache-t2.train.w420.jsonl unicache-t2.heldout.w420.jsonl 1.0 7999 "$rep" &
  mk t3 unicache-t3.train.w420.jsonl unicache-t3.heldout.w420.jsonl 1.365 12999 "$rep" &
  mk bc bc.train.jsonl bc.heldout.jsonl 0.14 12999 "$rep" &
  mk mt mt.train.jsonl mt.heldout.jsonl 0.22 12999 "$rep" &
  wait
done
ls -d runs/glia/*-glia${TAG:+-$TAG}-r? | wc -l
