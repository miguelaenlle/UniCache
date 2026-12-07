#!/bin/bash
# One whole-engine agent run, then its held-out score.   agent/engine/run_one_engine.sh <run-dir>
cd "$(dirname "$0")/../.." || exit 1
RUN=$1
[ -e "$RUN/agent.done" ] || agent/engine/run_engine_agent.sh "$RUN" "${AGENT_MODEL:-opus}"
aisim/python/aisim/.venv/bin/python agent/engine/finalize_engine.py "$RUN" > "$RUN/finalize.log" 2>&1
echo "$(date +%T) done $RUN: $(grep held-out "$RUN/finalize.log" | tail -1)"
