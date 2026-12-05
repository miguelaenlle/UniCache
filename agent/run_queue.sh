#!/bin/bash
# Run many prepared agent runs, N at a time, and score each on held-out when it ends.
#   agent/run_queue.sh <N> <run-dir>...        (model: $AGENT_MODEL, default opus)
# Must be started from a shell where the Claude CLI is logged in.
cd "$(dirname "$0")/.." || exit 1
N=$1; shift
printf '%s\n' "$@" | xargs -P "$N" -n 1 agent/run_one.sh
echo "$(date +%T) queue finished"
