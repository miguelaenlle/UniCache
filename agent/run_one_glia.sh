#!/bin/bash
# One Glia-style multi-agent run, then its held-out score.   agent/run_one_glia.sh <run-dir>
cd "$(dirname "$0")/.." || exit 1
RUN=$1
[ -e "$RUN/agent.done" ] || agent/run_glia.sh "$RUN" "${AGENT_MODEL:-opus}"
aisim/python/aisim/.venv/bin/python agent/finalize.py "$RUN" > "$RUN/finalize.log" 2>&1
echo "$(date +%T) done $RUN: $(grep held-out "$RUN/finalize.log" | tail -1)"
