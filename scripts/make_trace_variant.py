#!/usr/bin/env python3
"""Cut a new trace from an existing one: sessions that start in [start, end) seconds, optionally only some tasks.

  make_trace_variant.py --src traces/unicache-t1.train.jsonl --start 240 --end 480 --out traces/unicache-t4.train.jsonl
  make_trace_variant.py --src traces/unicache-t1.train.jsonl --end 240 --tasks AgentBank_alfred ShareGPT --out traces/unicache-t7.train.jsonl

Timestamps are shifted so the window starts at 0. A session's task is the part of its id before "/".
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--start", type=float, default=0.0)
ap.add_argument("--end", type=float, default=1e12)
ap.add_argument("--tasks", nargs="*")
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
keep, rows, tasks = set(), [], {}
for line in open(args.src):
    row = json.loads(line)
    sid = row["session_id"]
    task = sid.split("/", 1)[0]
    if "timestamp" in row and args.start <= row["timestamp"] / 1000.0 < args.end and (not args.tasks or task in args.tasks):
        keep.add(sid)
        row["timestamp"] = row["timestamp"] - args.start * 1000.0
    if sid in keep:
        rows.append(json.dumps(row, separators=(",", ":")))
        tasks[task] = tasks.get(task, 0) + 1
args.out.write_text("\n".join(rows) + "\n")
print(f"{args.out.name}: {len(keep)} sessions, {len(rows)} requests, by task {tasks}")
