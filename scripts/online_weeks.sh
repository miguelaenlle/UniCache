#!/bin/bash
# Online serving on the whole Chutes trace (131 days, traces/online/ch-all.jsonl), in 19 weekly windows.
# One arrival-rate multiplier throughout ($ONLINE_X), for tuning and for serving.
# The policy for week k+1 is tuned on the busiest 3,000 requests of week k before its day 6
# (traces/online/chw-t<k>.jsonl, see scripts/make_online_windows.py). The run's own held-out check is the next
# week's tuning slice (cheap); whole weeks are scored by scripts/online_weeks_table.py. The agent edits eviction
# and scheduling, is scored on mean latency with the p99 limit, and has $ONLINE_MIN minutes (default 20).
#   scripts/online_weeks.sh retune <rep> [jobs]    runs w0..w17, independent, each from the default policy
#   scripts/online_weeks.sh experience <rep>       runs w1..w17 in sequence, each from the previous run's policy and
#                                                  notes; w1 starts from this repeat's retune w0 run (waits for it)
# Must be started from a shell where the Claude CLI is logged in.
cd "$(dirname "$0")/.." || exit 1
P=aisim/python/aisim/.venv/bin/python
MODE=$1; REP=$2; JOBS=${3:-4}; X=${ONLINE_X:?set ONLINE_X}; MIN=${ONLINE_MIN:-20}; LAST=${ONLINE_LAST:-17}
mk() {  # i extra-args...
  local i=$1; shift
  local run="runs/online-agents/chw-$MODE-w$i-r$REP"
  [ -e "$run/run.json" ] || $P agent/make_run.py --name ch --tune "traces/online/chw-t$i.jsonl" --heldout "traces/chw-t$((i + 1)).jsonl" \
      --speedup "$X" --blocks 12999 --arm both --objective latency_guard --minutes "$MIN" "$@" --out "$run" > "runs/online-agents/make-chw-$MODE-w$i-r$REP.log" 2>&1
  echo "$run"
}
mkdir -p runs/online-agents
if [ "$MODE" = retune ]; then
  for i in $(seq 0 "$LAST"); do mk "$i"; done | xargs -P "$JOBS" -n 1 agent/run_one.sh
else
  prev="runs/online-agents/chw-retune-w0-r$REP"
  until [ -e "$prev/result.json" ]; do sleep 30; done
  for i in $(seq 1 "$LAST"); do
    sel=$(python3 -c "import json;print('%03d' % json.load(open('$prev/result.json'))['selected_submission'])")
    run=$(mk "$i" --start-policy "$prev/submissions/$sel/policy.py" --notes "$prev/ws/NOTES.md")
    agent/run_one.sh "$run"
    [ -e "$run/result.json" ] && prev=$run   # a run that failed to finish is skipped: the chain continues from the last good one
  done
fi
touch "runs/online-agents/chw-$MODE-r$REP.finished"
echo "$(date +%T) online weeks $MODE r$REP finished"
