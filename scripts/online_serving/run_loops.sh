#!/bin/bash
# Driver for the four-loop comparison in docs/online-serving.md (six windows, x8).
#   bash scripts/online_serving/run_loops.sh [windows dir]
# Loops: naive (the w1 policy on every served window), basic (fresh agent on the latest window),
# basic-all (fresh agent on all windows so far), and an experiential chain for each of the two.
# A phase starts when the agents it depends on have stopped; their deploy scoring runs alongside.
# Before each phase it waits until at least 25 % of memory is free. Log: result/online-serving/loops/driver.log
set -uo pipefail
cd "$(dirname "$0")/../.."
W=${1:-TaskData/OnlineServing/chutes-test}
T=$(basename "$W"); OUT=result/online-serving/loops; mkdir -p "$OUT"
export TIME_LIMIT_MIN=45 TOLERANCE_MIN=4.5 LOAD=8 MAX_SUB=8 REPLAY_CACHE=result/online-serving/replay-cache
BASE="$T-x$LOAD-cap$TIME_LIMIT_MIN"
log() { echo "$(date '+%H:%M:%S') $*" | tee -a "$OUT/driver.log"; }
dir_of() { ls -dt result/policy-agent/*/*-"$1" 2>/dev/null | head -1; }          # newest run folder for a label
mem_ok() { [ "$(memory_pressure | awk '/free percentage/ {gsub("%","",$NF); print $NF}')" -ge 25 ]; }
guard() { until mem_ok; do log "memory below 25 % free; holding"; sleep 60; done
          log "memory $(memory_pressure | awk '/free percentage/ {print $NF}') free, disk $(df -h . | awk 'NR==2 {print $4}') free"; }
start() {   # start <label suffix> <i> [VAR=value ...]; records the pid
  local suffix=$1 i=$2; shift 2
  env "$@" bash scripts/online_serving/agent_run.sh "$W" "$i" &
  echo $! > "$OUT/$BASE$suffix-p$i.pid"; log "started $BASE$suffix-p$i"
}
stopped() {  # wait until the agent of this label has stopped (stop.json), or its process died
  local label=$1 pid; pid=$(cat "$OUT/$label.pid")
  sleep 30
  while :; do
    d=$(dir_of "$label")
    [ -n "$d" ] && [ -f "$d/stop.json" ] && { log "$label: agent stopped"; return 0; }
    kill -0 "$pid" 2>/dev/null || { log "$label: process ended without stop.json"; return 1; }
    sleep 15
  done
}
exp_of() { local out=""; for l in "$@"; do out="${out:+$out,}$(dir_of "$l")"; done; echo "$out"; }

guard; log "phase 1: latest-window runs on w1-w4, all-previous run on w2"
for i in 1 2 3 4; do start "" $i; sleep 5; done
start "-all" 2 TUNE_ALL=1
stopped "$BASE-p1" || { log "the w1 run failed; stopping"; exit 1; }

guard; log "phase 2: experiential runs on w2 (latest, all), all-previous run on w3"
start "-exp" 2 EXPERIENCE="$(exp_of $BASE-p1)"
start "-all-exp" 2 TUNE_ALL=1 EXPERIENCE="$(exp_of $BASE-p1)"
start "-all" 3 TUNE_ALL=1
stopped "$BASE-exp-p2"; e2=$?; stopped "$BASE-all-exp-p2"; x2=$?

guard; log "phase 3: experiential runs on w3 (latest, all), all-previous run on w4"
[ $e2 -eq 0 ] && start "-exp" 3 EXPERIENCE="$(exp_of $BASE-p1 $BASE-exp-p2)"
[ $x2 -eq 0 ] && start "-all-exp" 3 TUNE_ALL=1 EXPERIENCE="$(exp_of $BASE-p1 $BASE-all-exp-p2)"
start "-all" 4 TUNE_ALL=1
e3=1; x3=1
[ $e2 -eq 0 ] && { stopped "$BASE-exp-p3"; e3=$?; }
[ $x2 -eq 0 ] && { stopped "$BASE-all-exp-p3"; x3=$?; }

guard; log "phase 4: experiential runs on w4 (latest, all)"
[ $e3 -eq 0 ] && start "-exp" 4 EXPERIENCE="$(exp_of $BASE-p1 $BASE-exp-p2 $BASE-exp-p3)"
[ $x3 -eq 0 ] && start "-all-exp" 4 TUNE_ALL=1 EXPERIENCE="$(exp_of $BASE-p1 $BASE-all-exp-p2 $BASE-all-exp-p3)"
wait
guard; log "agent runs finished; naive-loop replays and LRU reference"
p1=$(dir_of "$BASE-p1")
for k in 4 5 6; do
  .venv-sim312/bin/python scripts/online_serving/replay_policy.py "$p1" "$W/w$k" "$OUT/naive-p1-on-w$k" > "$OUT/naive-p1-on-w$k.log" 2>&1 &
done
for k in 3 4 5 6; do   # built-in LRU on the served windows, for the reference row's per-request logs
  .venv-sim312/bin/python scripts/online_serving/sweep_window.py "$W/w$k" "$OUT/lru-w$k" --loads $LOAD --policies LRU --jobs 1 --block-size 16 --blocks 33177 > "$OUT/lru-w$k.log" 2>&1 &
done
wait
log "all runs finished"
.venv-sim312/bin/python scripts/online_serving/summarize_loops.py "$BASE" "$OUT" 2>&1 | tee -a "$OUT/driver.log"
