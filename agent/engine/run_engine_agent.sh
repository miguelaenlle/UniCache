#!/bin/bash
# Run one whole-engine coding agent in a prepared run folder (agent/engine/make_engine_run.py).
#   agent/engine/run_engine_agent.sh <run-dir> [model]
# The CLI call, restrictions and tool list are those of agent/run_agent.sh; only the first instruction differs.
# Must be started from a shell where the Claude CLI is logged in.
set -u
RUN=$(cd "$1" && pwd)
MODEL=${2:-opus}
MINUTES=$(python3 -c "import json; print(json.load(open('$RUN/run.json'))['minutes'])")
python3 - "$RUN" "$MINUTES" <<'PY'
import json, sys, time
run, minutes = sys.argv[1], int(sys.argv[2])
cfg = json.load(open(f"{run}/run.json"))
cfg["started_at"] = time.time(); cfg["deadline"] = time.time() + minutes * 60
json.dump(cfg, open(f"{run}/run.json", "w"), indent=1)
PY
cd "$RUN/ws" || exit 1
export CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1 BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=600000
claude --print --output-format stream-json --verbose --model "$MODEL" \
  --restricted --safe-mode --no-session-persistence --permission-mode dontAsk --permission-prompts none \
  --setting-sources '' --strict-mcp-config --mcp-config '{"mcpServers":{}}' \
  --tools Read,Edit,Write,Bash --allowedTools 'Read,Edit,Write,Bash(./bin/submit)' \
  --disallowedTools 'Edit(./bin/**),Write(./bin/**),Edit(./bin),Write(./bin)' \
  --append-system-prompt "$(cat TASK.md)" \
  'Read TASK.md and OUTLINE.md, then improve the engine under src/engine as TASK.md describes.' \
  > "$RUN/agent.jsonl" 2> "$RUN/agent.err" &
PID=$!
( sleep $((MINUTES * 60 + 420)); kill $PID 2>/dev/null ) &
WATCH=$!
wait $PID
echo "exit=$? $(date '+%F %T')" > "$RUN/agent.done"
kill $WATCH 2>/dev/null
