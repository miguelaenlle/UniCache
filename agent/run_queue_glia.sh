#!/bin/bash
# Run many prepared team runs (agent/run_glia.sh), N at a time, and score each on held-out when it ends.
#   agent/run_queue_glia.sh <N> <run-dir>...        (model: $AGENT_MODEL, default opus)
# Must be started from a shell where the Claude CLI is logged in.
cd "$(dirname "$0")/.." || exit 1
N=$1; shift
printf '%s\n' "$@" | xargs -P "$N" -n 1 agent/run_one_glia.sh
echo "$(date +%T) queue finished"
