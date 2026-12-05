#!/bin/bash
# Wait for an agent run to end, then finalize it in the simulator only (no GPU job is queued).
#   agent/after_sim.sh <run-dir>
cd "$(dirname "$0")/.." || exit 1
RUN=$1
until [ -e "$RUN/agent.done" ]; do sleep 30; done
aisim/python/aisim/.venv/bin/python agent/finalize.py "$RUN" 2>&1 | tee "$RUN/finalize.log"
