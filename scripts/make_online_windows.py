#!/usr/bin/env python3
"""Cut a long trace into consecutive windows for the online-serving runs.

  make_online_windows.py --src traces/online/ch-all.jsonl --tag chw --window-days 7 --tune-end-day 6 --tune-requests 3000

Writes traces/online/<tag>-w<k>.jsonl (window k, whole) and traces/online/<tag>-t<k>.jsonl (what an agent
tunes on before window k+1 begins: the busiest stretch of window k so far, that is the --tune-requests
consecutive servable requests with the most prompt tokens per second, among those that arrived before
--tune-end-day counted from the window's start; all of them if the window has fewer). Timestamps are counted
from the start of each slice. Both are linked into traces/. A fixed request count keeps one tuning replay about
equally long in busy and quiet weeks; taking the busiest stretch tunes the policy where it matters (on
FreeInference, policies tuned on calm traffic at the serving rate were the default policy).
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTEXT = 32768
ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--window-days", type=float, default=7)
ap.add_argument("--tune-end-day", type=float, default=6)
ap.add_argument("--tune-requests", type=int, default=3000)
args = ap.parse_args()
DAY = 86400000.0
W = args.window_days * DAY
end = args.tune_end_day * DAY
whole, early = {}, {}
with open(args.src) as f:
    for line in f:
        r = json.loads(line)
        k, off = int(r["timestamp"] // W), r["timestamp"] % W
        r["timestamp"] = round(off, 1)
        whole.setdefault(k, []).append(json.dumps(r, separators=(",", ":")))
        if off < end and r["input_length"] + r["output_length"] <= CONTEXT:
            early.setdefault(k, []).append(r)
out = ROOT / "traces/online"
for k in sorted(whole):
    rows = early.get(k, [])
    n = args.tune_requests
    if len(rows) > n:
        acc = [0]
        for r in rows:
            acc.append(acc[-1] + r["input_length"])
        i = max(range(len(rows) - n + 1),
                key=lambda i: (acc[i + n] - acc[i]) / max(1.0, rows[i + n - 1]["timestamp"] - rows[i]["timestamp"]))
        rows = rows[i:i + n]
    t0 = rows[0]["timestamp"] if rows else 0.0
    span = (rows[-1]["timestamp"] - t0) / DAY if rows else 0.0
    for r in rows:
        r["timestamp"] = round(r["timestamp"] - t0, 1)
    for kind, lines in (("w", whole[k]), ("t", [json.dumps(r, separators=(",", ":")) for r in rows])):
        name = f"{args.tag}-{kind}{k}.jsonl"
        (out / name).write_text("\n".join(lines) + "\n")
        link = ROOT / "traces" / name
        if not link.is_symlink() and not link.exists():
            os.symlink(f"online/{name}", link)
    print(f"window {k:2d}: {len(whole[k]):6d} requests; tuning slice {len(rows):5d} requests from day {t0 / DAY:.2f}, over {span:.2f} days, "
          f"{sum(r['input_length'] for r in rows) / 1e6:.1f} M prompt tokens")
