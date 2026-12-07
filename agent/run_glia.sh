#!/bin/bash
# Glia-style multi-agent run: a researcher, a supervisor and an ablator share one workspace and ONE budget
# (the submissions and minutes of run.json, the same as a single agent gets).
#   agent/run_glia.sh <run-dir> [model]          run folder from agent/make_run.py
#
#   researcher  the single agent's job and tools, in blocks of $BLOCK submissions. Before every submission it
#               must add an entry to LEDGER.md (hypothesis, change, prediction, who could lose); ./bin/submit
#               refuses without it. After the report it writes the outcome.
#   supervisor  after each block. Reads TASK.md, the ledger, the answers and the reports; never the code. Asks
#               questions and demands checks in SUPERVISOR.md; proposes no ideas (as in Glia, arXiv 2510.27176).
#   ablator     the last $ABLATE submissions. Starts from the best submission, removes one mechanism at a time,
#               keeps a removal when the score holds, and writes EXPLAIN.md: every mechanism with its measured
#               contribution, and the final policy in plain words.
# The run's policy is the ablator's last submission whose mean latency is within 1% of the best submission's and
# inside the p99 limit; otherwise the best submission (run.json: final_submission; agent/finalize.py uses it).
# Each role is a fresh Claude CLI call: the shared files carry the state, which is also what makes the run legible.
# Must be started from a shell where the Claude CLI is logged in.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/aisim/python/aisim/.venv/bin/python
RUN=$(cd "$1" && pwd)
MODEL=${2:-opus}
BLOCK=${GLIA_BLOCK:-6}
ABLATE=${GLIA_ABLATE:-6}        # 0: no ablator, the researcher gets every submission
SUPERVISE=${GLIA_SUPERVISOR:-1} # 0: no supervisor reviews (the researcher still works in blocks, with the ledger)
cfgset() { python3 - "$RUN" "$@" <<'PY'
import json, sys, time
run, pairs = sys.argv[1], sys.argv[2:]
cfg = json.load(open(f"{run}/run.json"))
for p in pairs:
    k, v = p.split("=", 1)
    cfg[k] = json.loads(v)
if "started_at" not in cfg:
    cfg["started_at"] = time.time(); cfg["deadline"] = time.time() + cfg["minutes"] * 60
json.dump(cfg, open(f"{run}/run.json", "w"), indent=1)
PY
}
state() { python3 -c "
import json, time, glob
c = json.load(open('$RUN/run.json'))
print(int(c['deadline'] - time.time()), len(glob.glob('$RUN/submissions/[0-9][0-9][0-9]')) - 1, c['max_submissions'])"; }

cfgset 'variant="glia"' 'ledger=true' "glia_ablate=$ABLATE" "glia_supervisor=$SUPERVISE"
cd "$RUN/ws" || exit 1
export CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1 BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=600000
[ -e LEDGER.md ] || printf '# Ledger\n\nOne entry per submission, written BEFORE it is submitted:\n\n## Submission N\n- Hypothesis: what in the reports or the traffic suggests this\n- Change: what was changed, in words\n- Prediction: expected effect on the score, and which requests could lose\n- Outcome: (after the report) the numbers; confirmed, refuted or unclear; kept or reverted\n' > LEDGER.md

role() {  # role <name> <tools> <allowed> <disallowed> <role text> <instruction>
  local secs; read -r secs _ _ <<< "$(state)"
  [ "$secs" -le 60 ] && return
  echo "{\"type\": \"harness\", \"role\": \"$1\", \"seconds_left\": $secs}" >> "$RUN/agent.jsonl"
  claude --print --output-format stream-json --verbose --model "$MODEL" \
    --restricted --safe-mode --no-session-persistence --permission-mode dontAsk --permission-prompts none \
    --setting-sources '' --strict-mcp-config --mcp-config '{"mcpServers":{}}' \
    --tools "$2" --allowedTools "$3" --disallowedTools "$4" \
    --append-system-prompt "$(cat TASK.md)

$5" "$6" >> "$RUN/agent.jsonl" 2>> "$RUN/agent.err" &
  local pid=$!
  ( sleep $((secs + 300)); kill $pid 2>/dev/null ) &
  local watch=$!
  wait $pid
  kill $watch 2>/dev/null
}

TEAM="You are one of three agents sharing this workspace and one budget of submissions and minutes: a researcher, a supervisor and, at the end, an ablator. Shared files: LEDGER.md (one entry per submission), SUPERVISOR.md (the supervisor's questions), ANSWERS.md (the researcher's answers), NOTES.md, reports/ and history.csv."
R_ROLE="$TEAM
You are the RESEARCHER. You do what TASK.md describes, with these additions:
- Before each submission add an entry '## Submission N' to LEDGER.md (N is the number ./bin/submit will give it; see history.csv) with Hypothesis, Change, Prediction. The prediction must name the expected effect on the score AND which requests could lose. ./bin/submit refuses a submission that has no entry.
- After each report, add 'Outcome:' to that entry: the numbers, whether the prediction was confirmed, refuted or unclear, and whether the change is kept or reverted. A refuted prediction is useful; write it down plainly.
- If SUPERVISOR.md exists, answer every point in ANSWERS.md (append, with the block number) before your next submission. You may disagree, with evidence from the reports.
- You work in blocks of $BLOCK submissions. When ./bin/submit says the block is used up, finish the Outcome lines, update NOTES.md, and stop. You will be called again after the supervisor's review; the files are your memory.
- $([ "$ABLATE" -gt 0 ] && echo "The last $ABLATE submissions of the budget belong to the ablator, who simplifies the best policy." || echo "There is no ablator in this run: every submission of the budget is yours.") Prefer mechanisms you can explain and measure."
S_ROLE="$TEAM
You are the SUPERVISOR. You guide the researcher by asking questions; you do not write or read code and you do not propose policy ideas of your own. Ignore the instructions above about editing policy.py and running ./bin/submit."
A_ROLE="$TEAM
You are the ABLATOR. The search is over. Ignore the instruction above to improve the score: your job is to make the best policy as simple as possible without losing score, and to explain it."

# ---- research blocks, each followed by a supervisor review ---------------------------------------------------
block=0
while :; do
  read -r secs used max <<< "$(state)"
  research_left=$((max - ABLATE - used))
  if [ "$secs" -le 600 ] || [ "$research_left" -le 0 ]; then break; fi
  block=$((block + 1))
  upto=$((used + BLOCK)); [ "$upto" -gt $((max - ABLATE)) ] && upto=$((max - ABLATE))
  cfgset "pause_at=$upto"
  role researcher "Read,Edit,Write,Bash" 'Read,Edit,Write,Bash(./bin/submit)' 'Edit(./bin/**),Write(./bin/**),Edit(./bin),Write(./bin),Write(./SUPERVISOR.md),Edit(./SUPERVISOR.md)' "$R_ROLE" \
"Block $block. Submissions $((used + 1)) to $upto are yours in this block; about $((secs / 60)) minutes remain for the whole team. Read TASK.md, interface.md, policy.py, LEDGER.md, NOTES.md, history.csv, the newest reports and, if present, SUPERVISOR.md and ANSWERS.md. Then continue improving policy.py as TASK.md describes, following the ledger rules."
  read -r secs used2 max <<< "$(state)"
  [ "$used2" -eq "$used" ] && break   # the researcher submitted nothing: do not loop
  if [ "$SUPERVISE" = 1 ] && [ "$secs" -gt 600 ] && [ $((max - ABLATE - used2)) -gt 0 ]; then
    role supervisor "Read,Write,Edit" 'Read,Write(./SUPERVISOR.md),Edit(./SUPERVISOR.md)' 'Read(./policy.py),Read(./interface.md),Read(./bin/**),Bash' "$S_ROLE" \
"Review of block $block (submissions $((used + 1)) to $used2). Read TASK.md, LEDGER.md, ANSWERS.md if present, history.csv and the reports of this block in reports/ (each report has the score, time to first token percentiles, a breakdown by prompt length and by turn, and the policy's own stats). Replace SUPERVISOR.md with at most five numbered points, each tied to a ledger entry or a report number: (1) who pays: any prompt-length or turn class, or the tail (p99, worst time to first token), that got worse than under submission 0 while the score improved; (2) evidence: where the ledger's explanation is not supported by the numbers, ask for a measurement through stats() or for a run with one mechanism removed; (3) predictions that were refuted and what the researcher concluded from them; (4) complexity: mechanisms kept without a measured benefit, which should be removed; (5) constants that look fitted to this one window. Ask questions and demand checks. Do not suggest a new policy idea. End with one line starting 'Most important:' that names the single point to settle first."
  fi
done

# ---- ablation ----------------------------------------------------------------------------------------------
read -r secs used max <<< "$(state)"
BEST=$("$PY" "$ROOT/agent/glia_pick.py" best "$RUN")
read -r best best_lat best_good <<< "$BEST"
cfgset "pause_at=$max" "research_submissions=$used" "best_before_ablation=$best"
OBJ=$(python3 -c "import json; print(json.load(open('$RUN/run.json')).get('objective', 'goodput'))")
if [ "$OBJ" = goodput ]; then
  KEEP="Keep the removal if goodput stays within 0.5 percentage points of $best_good%"; MEASURE="goodput"
elif [ "$OBJ" = latency ]; then
  KEEP="Keep the removal if mean latency stays within 1% of $best_lat ms"; MEASURE="mean latency"
else
  KEEP="Keep the removal if mean latency stays within 1% of $best_lat ms and the submission is within the p99 limit"; MEASURE="mean latency"
fi
if [ "$ABLATE" -gt 0 ] && [ "$best" -gt 0 ] && [ "$secs" -gt 240 ] && [ $((max - used)) -gt 0 ]; then
  cp "$RUN/submissions/$(printf '%03d' "$best")/policy.py" policy.py
  role ablator "Read,Edit,Write,Bash" 'Read,Edit,Write,Bash(./bin/submit)' 'Edit(./bin/**),Write(./bin/**),Edit(./bin),Write(./bin)' "$A_ROLE" \
"policy.py is now submission $best, the best so far: mean latency $best_lat ms, goodput $best_good%. You have $((max - used)) submissions and about $((secs / 60)) minutes. Steps: (1) Read policy.py, LEDGER.md and NOTES.md, and start EXPLAIN.md with a table of the policy's mechanisms: name, what it does, which lines. (2) Remove ONE mechanism at a time, the most doubtful first, add the ledger entry (Hypothesis: 'mechanism X is not needed'), and submit. $KEEP; otherwise put the mechanism back. Replace fitted constants by round ones in the same way if submissions remain. (3) Make sure the last thing you submit is the final simplified policy.py, with every kept removal applied. (4) Finish EXPLAIN.md: for each mechanism 'kept' or 'removed' and the measured $MEASURE with and without it; then the final policy in at most eight plain sentences that someone who has not seen the code could act on."
fi

# ---- which submission is the run's policy -------------------------------------------------------------------
"$PY" "$ROOT/agent/glia_pick.py" final "$RUN" "$used"
echo "exit=0 blocks=$block $(date '+%F %T')" > "$RUN/agent.done"
