#!/bin/bash
# Overnight driver, run on the DeltaAI login node:  nohup bash gpu/driver.sh &
# The interactive partition takes one job per user at a time, so this submits
# the lines of queue.txt one by one, waits for each to finish, and keeps
# watching the file so lines can be appended while it runs.
#   queue.txt line:  [time=HH:MM:SS] <script> <args...>      e.g.  gpu/replay.sbatch unicache-t3.train.w420.jsonl 1.25 0 native 13000
#   touch STOP to end after the current job.
K=${K:-/work/hdd/bcjw/maenlle2/kvsim}
cd "$K" || exit 1
touch queue.txt done.txt
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> driver.log; }
log "driver started (pid $$)"
while [ ! -e STOP ]; do
  line=$(grep -v '^\s*$' queue.txt | grep -v '^#' | grep -vxF -f done.txt | head -1)
  if [ -z "$line" ]; then sleep 30; continue; fi
  limit=00:15:00; secs=900; rest=$line
  if [[ $line == time=* ]]; then
    limit=${line%% *}; limit=${limit#time=}; rest=${line#* }
    secs=$(echo "$limit" | awk -F: '{print $1*3600 + $2*60 + $3}')
  fi
  job=$(LIMIT_S=$secs sbatch --parsable --time="$limit" --export=ALL,LIMIT_S=$secs $rest 2>> driver.log)
  if [ -z "$job" ]; then log "SUBMIT FAILED: $line"; sleep 120; continue; fi
  log "submitted $job: $line"
  started=""
  while squeue -h -j "$job" 2>/dev/null | grep -q .; do
    if [ -z "$started" ] && [ "$(squeue -h -j "$job" -o %t 2>/dev/null)" = R ]; then started=1; log "started $job"; fi
    sleep 20
  done
  state=$(sacct -j "$job" -X -n -o state,elapsed 2>/dev/null | head -1 | xargs)
  log "finished $job: $state"
  echo "$line" >> done.txt
done
log "driver stopped"
