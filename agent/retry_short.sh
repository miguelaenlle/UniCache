#!/bin/bash
# Restart agent runs that ended after fewer than 5 submissions (the agent stopped without
# doing the work). The earlier transcript is kept as agent.attemptN.jsonl; at most 2 restarts.
#   agent/retry_short.sh <run-dir>...
# Must be started from a shell where the Claude CLI is logged in.
cd "$(dirname "$0")/.." || exit 1
for RUN in "$@"; do
  [ -e "$RUN/agent.done" ] || continue
  SUBS=$(( $(ls "$RUN/submissions" | wc -l) - 1 ))
  N=$(ls "$RUN"/agent.attempt*.jsonl 2>/dev/null | wc -l | tr -d ' ')
  if [ "$SUBS" -lt 5 ] && [ "$N" -lt 2 ]; then
    mv "$RUN/agent.jsonl" "$RUN/agent.attempt$((N + 1)).jsonl"
    mv "$RUN/agent.done" "$RUN/agent.attempt$((N + 1)).done"
    echo "$(date +%T) restarting $RUN (had $SUBS submissions)"
    agent/run_one.sh "$RUN"
  fi
done
