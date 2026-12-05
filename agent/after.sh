#!/bin/bash
# Wait for an agent run to end, then finalize it and queue its policy for the GPU.
#   agent/after.sh <run-dir> [gpu time limit, default 00:15:00]
cd "$(dirname "$0")/.." || exit 1
RUN=$1; GPU_TIME=${2:-00:15:00}
until [ -e "$RUN/agent.done" ]; do sleep 30; done
aisim/python/aisim/.venv/bin/python agent/finalize.py "$RUN" --queue-gpu --gpu-time "$GPU_TIME" 2>&1 | tee "$RUN/finalize.log"
