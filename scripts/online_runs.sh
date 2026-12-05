#!/bin/bash
# Online serving on FreeInference hours 48-55 (traces/online/fi-w0..w7), one arrival-rate multiplier throughout.
# A policy tuned on hour w_i is deployed during hour w_(i+2); the agent's time limit is one hour of server time.
#   scripts/online_runs.sh retune <rep>        six independent runs (w0..w5), each starting from the default policy
#   scripts/online_runs.sh experience <rep>    six runs in sequence, each starting from the previous one's policy and notes
# Must be started from a shell where the Claude CLI is logged in.
cd "$(dirname "$0")/.." || exit 1
P=aisim/python/aisim/.venv/bin/python
MODE=$1; REP=$2; X=${ONLINE_X:-2.9}; MIN=${ONLINE_MIN:-21}
mk() {  # i extra-args...
  local i=$1; shift
  local run="runs/online-agents/fi-$MODE-w$i-r$REP"
  [ -e "$run/run.json" ] || $P agent/make_run.py --name fi --tune "traces/online/fi-w$i.jsonl" --heldout "traces/online/fi-w$((i + 2)).jsonl" \
      --speedup "$X" --blocks 12999 --arm both --objective latency --minutes "$MIN" "$@" --out "$run" > "runs/online-agents/make-fi-$MODE-w$i-r$REP.log" 2>&1
  echo "$run"
}
mkdir -p runs/online-agents
if [ "$MODE" = retune ]; then
  for i in 0 1 2 3 4 5; do mk $i; done | xargs -P 6 -n 1 agent/run_one.sh
else
  prev=""
  for i in 0 1 2 3 4 5; do
    if [ -n "$prev" ]; then
      sel=$(python3 -c "import json;print('%03d' % json.load(open('$prev/result.json'))['selected_submission'])")
      run=$(mk $i --start-policy "$prev/submissions/$sel/policy.py" --notes "$prev/ws/NOTES.md")
    else
      run=$(mk $i)
    fi
    agent/run_one.sh "$run"
    prev=$run
  done
fi
echo "$(date +%T) online $MODE r$REP finished"
