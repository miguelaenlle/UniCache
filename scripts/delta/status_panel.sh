#!/usr/bin/env bash
# Live view for the Terminal panel: what is being worked on, our DeltaAI jobs,
# and the tail of the newest job log. Refreshes every 20 s. Read-only.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NOTE="$ROOT/runs/status/now.md"
K=/work/hdd/bcjw/maenlle2/kvsim
while true; do
  clear
  echo "kv-sim2real status   $(date '+%a %H:%M:%S')   (refreshes every 20 s; Ctrl-C to stop)"
  echo "=============================================================================="
  cat "$NOTE" 2>/dev/null || echo "(no status note yet)"
  echo
  echo "== Our DeltaAI jobs =="
  "$ROOT/scripts/delta/dssh" 'squeue -u $USER -o "%.9i %.17P %.24j %.2t %.9M %.9l %R" 2>&1' 2>&1 | head -12
  echo
  echo "== Overnight driver (last 6 events; queue: $("$ROOT/scripts/delta/dssh" "cd $K && grep -c . queue.txt 2>/dev/null; grep -c . done.txt 2>/dev/null" 2>/dev/null | tr "\n" " " | awk '{print $2 " done of " $1}')) =="
  "$ROOT/scripts/delta/dssh" "tail -n 6 $K/driver.log 2>/dev/null" 2>&1
  echo
  echo "== Newest job log =="
  "$ROOT/scripts/delta/dssh" "f=\$(ls -t $K/logs/*.out 2>/dev/null | head -1); if [ -n \"\$f\" ]; then echo \$f; tail -n 14 \$f; else echo '(no job logs yet)'; fi" 2>&1
  sleep 20
done
