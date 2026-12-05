#!/bin/bash
# Wait for a queued GPU job to finish, pull its runs, print a short report.
#   scripts/delta/wait_job.sh <jobid>
cd "$(dirname "$0")/../.." || exit 1
JOB=$1
K=/work/hdd/bcjw/maenlle2/kvsim
SOCK="ssh -o ControlPath=$HOME/.ssh/cm/%r@%h:%p -o BatchMode=yes"
R=maenlle2@gh-login01.delta.ncsa.illinois.edu:$K
until scripts/delta/dssh "grep -q 'finished $JOB' $K/driver.log" 2>/dev/null; do sleep 30; done
rsync -a --exclude vllm.log -e "$SOCK" "$R/results/replay-$JOB-*" runs/gpu/ 2>&1 | tail -2
scripts/delta/dssh "cd $K; grep '^\[run\|^\[job' logs/kvsim-multi-$JOB.out; grep '$JOB' driver.log; tail -1 driver.log" | cut -c1-200
PY=aisim/python/aisim/.venv/bin/python
for d in runs/gpu/replay-$JOB-*; do
  [ -e "$d/run.json" ] || continue
  $PY - "$d" <<'PYEOF'
import json, sys
d = sys.argv[1]
meta = json.load(open(d + "/run.json"))
try:
    h = json.load(open(d + "/steplog.jsonl.kvhook.json"))
    hook = {k: h.get(k) for k in ("evictions", "invalid_victims", "policy_seconds", "requests_with_session")}
except FileNotFoundError:
    hook = None
pre = sum(json.loads(l).get("preempted", 0) for l in open(d + "/steplog.jsonl") if '"seq"' in l)
print(d.split("/")[-1], meta["policy"], meta.get("node"), hook, "preempted", pre)
PYEOF
  $PY scripts/pass_bias.py --steplog "$d/steplog.jsonl" | tail -1
done
date '+done %T'
