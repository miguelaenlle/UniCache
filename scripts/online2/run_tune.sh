#!/bin/bash
# One team re-tune of the hourly drift study, then its held-out score.   scripts/online2/run_tune.sh <run-dir>
# Must be started from a shell where the Claude CLI is logged in.
cd "$(dirname "$0")/../.." || exit 1
RUN=$1
[ -e "$RUN/agent.done" ] || agent/run_glia.sh "$RUN" opus
aisim/python/aisim/.venv/bin/python scripts/online2/score_tune.py "$RUN" > "$RUN/score.log" 2>&1
echo "$(date +%T) done $(tail -1 "$RUN/score.log")"
