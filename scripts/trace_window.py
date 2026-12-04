#!/usr/bin/env python3
"""Cut a trace to the sessions that start in its first N seconds.

  trace_window.py traces/unicache-t3.train.jsonl 480  ->  traces/unicache-t3.train.w480.jsonl
"""
import json
import sys
from pathlib import Path

src, seconds = Path(sys.argv[1]), float(sys.argv[2])
keep, rows = set(), []
for line in open(src):
    row = json.loads(line)
    sid = row["session_id"]
    if "timestamp" in row and row["timestamp"] / 1000.0 <= seconds:
        keep.add(sid)
    if sid in keep:
        rows.append(line)
dst = src.with_name(src.name.replace(".jsonl", f".w{int(seconds)}.jsonl"))
dst.write_text("".join(rows))
print(f"{dst.name}: {len(keep)} sessions, {len(rows)} requests")
