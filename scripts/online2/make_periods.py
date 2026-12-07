#!/usr/bin/env python3
"""Cut the whole Chutes trace into the two periods of the hourly drift study.

  make_periods.py            (run from anywhere)

traces/online2/ch-D.jsonl   weeks 1 to 4 of traces/online/ch-all.jsonl (settings are chosen here)
traces/online2/ch-E.jsonl   weeks 5 to 8 (the closed loop is reported here)
Timestamps (ms) restart at 0 at the start of each period. At 8.0x one server-hour is eight trace-hours, so each
period is 84 server-hours.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEEK = 7 * 86400000.0
PERIODS = {"D": (1, 5), "E": (5, 9)}
out = {k: open(ROOT / f"traces/online2/ch-{k}.jsonl", "w") for k in PERIODS}
n = dict.fromkeys(PERIODS, 0)
for line in open(ROOT / "traces/online/ch-all.jsonl"):
    r = json.loads(line)
    for k, (a, b) in PERIODS.items():
        if a * WEEK <= r["timestamp"] < b * WEEK:
            r["timestamp"] = round(r["timestamp"] - a * WEEK, 1)
            out[k].write(json.dumps(r, separators=(",", ":")) + "\n")
            n[k] += 1
print(n)
