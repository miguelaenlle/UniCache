#!/bin/bash
# Start agent runs in a detached tmux session so they survive closing the app.
#   agent/launch.sh <session-name> <run-dir>...      (model: $AGENT_MODEL, default opus)
# Run this from a shell where the Claude CLI is logged in.
cd "$(dirname "$0")/.." || exit 1
NAME=$1; shift
MODEL=${AGENT_MODEL:-opus}
first=1
for run in "$@"; do
  if [ $first = 1 ]; then tmux new-session -d -s "$NAME" -n "$(basename "$run")" "agent/run_agent.sh $run $MODEL"; first=0
  else tmux new-window -t "$NAME" -n "$(basename "$run")" "agent/run_agent.sh $run $MODEL"; fi
done
sleep 2
tmux list-windows -t "$NAME" 2>/dev/null || echo "no tmux session: the agents exited at once, see <run>/agent.err"
claude auth status 2>&1 | head -3
