#!/bin/bash
# Start planner/coder/reviewer runs in a detached tmux session, with watchers
# that finalize each run and queue its policy for the GPU.
#   agent/launch_multi.sh <session-name> <run-dir>[:gpu-time]...
cd "$(dirname "$0")/.." || exit 1
NAME=$1; shift
MODEL=${AGENT_MODEL:-opus}
first=1
for spec in "$@"; do
  run=${spec%%:*}; gpu=00:15:00
  [[ $spec == *:* ]] && gpu=${spec#*:}
  if [ $first = 1 ]; then tmux new-session -d -s "$NAME" -n "$(basename "$run")" "agent/run_multi.sh $run $MODEL"; first=0
  else tmux new-window -d -t "$NAME" -n "$(basename "$run")" "agent/run_multi.sh $run $MODEL"; fi
  tmux new-window -d -t "$NAME" -n "after-$(basename "$run")" "agent/after.sh $run $gpu"
done
sleep 2; tmux list-windows -t "$NAME"
