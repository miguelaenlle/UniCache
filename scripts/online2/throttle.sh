#!/bin/bash
# Run the period replays listed in a file (lines: <period> <name> <policy>), at most $2 (default 3) at a time,
# counting every scripts/online2/hourly.py process on the machine.   scripts/online2/throttle.sh <jobs.txt> [max]
cd "$(dirname "$0")/../.." || exit 1
MAX=${2:-3}
while read -r period name policy; do
  while [ "$(pgrep -f 'online2/hourly.py' | wc -l)" -ge "$MAX" ]; do sleep 10; done
  aisim/python/aisim/.venv/bin/python scripts/online2/hourly.py "$period" "$name" "$policy" &
  sleep 2
done < "$1"
wait
