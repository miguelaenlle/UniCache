#!/bin/bash
# Run team re-tunes one after another (one lane of table B).   scripts/online2/lane.sh <run-dir>...
# A file runs/online2/STOP makes the lane skip the runs it has not started yet (usage budget).
# Must be started from a shell where the Claude CLI is logged in.
cd "$(dirname "$0")/../.." || exit 1
for run in "$@"; do
  if [ -e runs/online2/STOP ]; then echo "$(date +%T) skipped $run (STOP file)" >> runs/online2/b.log; continue; fi
  echo "$(date +%T) start $run" >> runs/online2/b.log
  scripts/online2/run_tune.sh "$run" >> runs/online2/b.log 2>&1
done
echo "$(date +%T) lane finished: $*" >> runs/online2/b.log
