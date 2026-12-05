#!/usr/bin/env python3
"""Cut a window out of a PrefixCache2026 trace (FreeInference, Chutes) in the format the simulator replays.

  convert_prefixcache.py --src <freeinference-512.jsonl> --name fi --start-s 342000 --seconds 900 --out traces/fi-a.train.jsonl

Source rows: timestamp (ms), input_length, output_length, hash_ids (one id per 512 tokens of prompt, chained
on the prefix), session_id, turn. Kept as they are, with timestamps shifted to start at 0 and the session id
prefixed by the trace name. Rows with an unknown output length are dropped. Every row keeps its own timestamp.
How the simulator reads that (checked 2026-12-04): a session's first request arrives at its timestamp; each later
request is sent (its timestamp minus the previous row's timestamp) after the previous answer ENDS. So sessions
are replayed closed loop, with the recorded arrival gap as think time (an upper bound: the gap includes the
original server's service time). Only session starts are fixed in time.
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--start-s", type=float, required=True)
ap.add_argument("--seconds", type=float, required=True)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
lo, hi = args.start_s * 1000.0, (args.start_s + args.seconds) * 1000.0
rows, dropped, sessions, multi = [], 0, {}, 0
with open(args.src) as f:
    for line in f:
        r = json.loads(line)
        t = r["timestamp"]
        if t < lo:
            continue
        if t >= hi:
            break
        if r["output_length"] <= 0 or r["input_length"] <= 0:
            dropped += 1
            continue
        sid = f"{args.name}/{r['session_id']}"
        sessions[sid] = sessions.get(sid, 0) + 1
        ids = list(r["hash_ids"])
        if len(ids) * 512 < r["input_length"]:  # the source lists full 512-token blocks only; the loader wants the
            ids.append((1 << 40) + len(rows))   # partial last block too. Give it an id nothing else shares.
        rows.append(json.dumps({"session_id": sid, "timestamp": round(t - lo, 1), "input_length": r["input_length"],
                                "output_length": r["output_length"], "hash_ids": ids}, separators=(",", ":")))
args.out.write_text("\n".join(rows) + "\n")
print(f"{args.out.name}: {len(rows)} requests, {len(sessions)} sessions ({sum(v > 1 for v in sessions.values())} with more than one request), "
      f"{dropped} dropped for unknown output length, {len(rows) / args.seconds:.2f} requests/s")
