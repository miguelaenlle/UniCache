#!/bin/bash
# Multi-agent variant: a planner, a coder and a reviewer take turns on one
# workspace, under the same budget as the single agent (submissions and minutes
# from run.json).
#   agent/run_multi.sh <run-dir> [model]
#
# One round:
#   planner   reads the reports so far, writes PLAN.md: one hypothesis, one change
#   coder     edits policy.py to carry out PLAN.md (cannot submit)
#   reviewer  reads the change, writes REVIEW.md: "VERDICT: approve" or "VERDICT: revise"
#   coder     (only on "revise") one more pass with REVIEW.md
#   submit    run by this script, so every round costs exactly one submission
# Must be started from a shell where the Claude CLI is logged in.
set -u
RUN=$(cd "$1" && pwd)
MODEL=${2:-opus}
python3 - "$RUN" <<'PY'
import json, sys, time
run = sys.argv[1]
cfg = json.load(open(f"{run}/run.json"))
cfg["started_at"] = time.time(); cfg["deadline"] = time.time() + cfg["minutes"] * 60; cfg["variant"] = "planner-coder-reviewer"
json.dump(cfg, open(f"{run}/run.json", "w"), indent=1)
PY
cd "$RUN/ws" || exit 1
export CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1 BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=600000
left() { python3 -c "
import json, time, glob
c = json.load(open('$RUN/run.json'))
print(int(c['deadline'] - time.time()), c['max_submissions'] - (len(glob.glob('$RUN/submissions/[0-9][0-9][0-9]')) - 1))"; }

role() {  # role <name> <tools> <allowed> <instructions>
  local name=$1 tools=$2 allowed=$3 text=$4
  claude --print --output-format stream-json --verbose --model "$MODEL" \
    --restricted --safe-mode --no-session-persistence --permission-mode dontAsk --permission-prompts none \
    --setting-sources '' --strict-mcp-config --mcp-config '{"mcpServers":{}}' \
    --tools "$tools" --allowedTools "$allowed" \
    --disallowedTools 'Edit(./bin/**),Write(./bin/**),Edit(./bin),Write(./bin),Bash' \
    --append-system-prompt "$(cat TASK.md)

You are one of three agents working on this task in turns: a planner, a coder and a reviewer. You are the $name. The harness, not you, runs ./bin/submit once per round, so ignore the instructions above about running it yourself. Shared files: PLAN.md (planner), policy.py (coder), REVIEW.md (reviewer), NOTES.md (planner keeps it current), reports/ and history.csv (written by the harness)." \
    "$text" >> "$RUN/agent.jsonl" 2>> "$RUN/agent.err"
}

round=0
while :; do
  read -r secs subs <<< "$(left)"
  if [ "$secs" -le 120 ] || [ "$subs" -le 0 ]; then break; fi
  round=$((round + 1))
  echo "{\"type\": \"harness\", \"round\": $round, \"seconds_left\": $secs, \"submissions_left\": $subs}" >> "$RUN/agent.jsonl"

  role planner "Read,Write,Edit" "Read,Write(./PLAN.md),Edit(./PLAN.md),Write(./NOTES.md),Edit(./NOTES.md)" \
"Round $round. $subs submissions and $((secs / 60)) minutes are left. Read interface.md, policy.py, history.csv, the newest files in reports/ and, if present, REVIEW.md and NOTES.md. Decide the single most promising change to try next and write PLAN.md: the hypothesis (what in the traffic or the reports suggests it), the exact change to policy.py in words, any measurement to add to stats(), and what result would confirm or refute it. If the last change made the score worse, say whether to revert it. Update NOTES.md with what has been learned so far (under 40 lines). Do not edit policy.py."

  role coder "Read,Edit,Write" "Read,Edit(./policy.py),Write(./policy.py)" \
"Round $round. Read PLAN.md, interface.md and policy.py, then edit policy.py to carry out the plan exactly, including any stats() measurement it asks for. Keep the policy within the rules in the task and cheap per call. Do not change anything else."

  role reviewer "Read,Write,Edit" "Read,Write(./REVIEW.md),Edit(./REVIEW.md)" \
"Round $round. Read PLAN.md, policy.py and interface.md. Review the policy as a careful code reviewer: does it implement the plan, is it correct against the interface (ids returned must be idle blocks, state kept consistent across on_idle/on_hit/on_evicted), does it obey the rules (allowed imports only, no files, no getattr/eval, no double-underscore attributes), and is the work per call small? Write REVIEW.md. Its first line must be exactly 'VERDICT: approve' or 'VERDICT: revise'. On revise, list the specific fixes needed."

  if head -1 REVIEW.md 2>/dev/null | grep -qi "revise"; then
    role coder "Read,Edit,Write" "Read,Edit(./policy.py),Write(./policy.py)" \
"Round $round, revision. Read REVIEW.md and fix policy.py as it asks. Change nothing else."
  fi
  ./bin/submit >> "$RUN/submit.log" 2>&1
done
echo "exit=0 rounds=$round $(date '+%F %T')" > "$RUN/agent.done"
