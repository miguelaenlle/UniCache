#!/bin/bash
# Wait until the queue line containing <pattern> has finished on DeltaAI, fetch its replays into runs/gpu/ and print
# the job id.   scripts/delta/fetch_job.sh '<fixed string that identifies the queue line>'
cd "$(dirname "$0")/../.." || exit 1
PAT=$1
K=/work/hdd/bcjw/maenlle2/kvsim
SOCK="ssh -o ControlPath=$HOME/.ssh/cm/%r@%h:%p -o BatchMode=yes"
until scripts/delta/dssh "grep -F -- '$PAT' $K/done.txt" > /dev/null 2>&1; do sleep 60; done
JOB=$(scripts/delta/dssh "grep -F -- '$PAT' $K/driver.log | grep submitted | tail -1" | sed -E 's/.*submitted ([0-9]+):.*/\1/')
scripts/delta/dssh "grep 'finished $JOB' $K/driver.log | tail -1; grep -E '^\[run [0-9]+\] .* done:' $K/logs/kvsim-multi-$JOB.out | cut -c1-120" >&2
rsync -a --exclude vllm.log -e "$SOCK" --include "replay-$JOB-*/" --include "replay-$JOB-*/**" --exclude '*' "maenlle2@gh-login01.delta.ncsa.illinois.edu:$K/results/" runs/gpu/
echo "$JOB"
