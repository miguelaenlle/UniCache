#!/usr/bin/env python3
"""Cut a window out of a public hash-id trace in the format the simulator replays.

  convert_public_trace.py bailian  --src traces/raw/bailian/qwen_thinking_blksz_16.jsonl --name bt --start-s 0 --seconds 3600 --out traces/bt.train.jsonl
  convert_public_trace.py mooncake --src traces/raw/mooncake/toolagent_trace.jsonl --name mt --start-s 0 --seconds 1200 --out traces/mt.train.jsonl

bailian   Qwen-Bailian anonymous traces (github.com/alibaba-edu/qwen-bailian-usagetraces-anon, Apache 2.0):
          timestamp in seconds, 16-token hash ids, chat_id / parent_chat_id. A session is a chain of chats:
          each request gets the session of its parent when the parent is in the file, else starts one.
mooncake  Mooncake FAST'25 traces (github.com/kvcache-ai/Mooncake, FAST25-release/traces): timestamp in ms,
          512-token hash ids, no conversation ids. Sessions are inferred: a request joins the session of the
          latest earlier request whose last full 512-token block appears in its own ids; otherwise it starts
          a session. A block that at most MAX_BRANCH different blocks follow anywhere in the file can be such a
          link (a conversation continues one way; a shared system prompt is followed by thousands of
          different blocks and links nothing). The file's timestamps are bucketed (about 20 requests share
          each 3 s tick); --spread-ms 3000 spreads each tick's requests uniformly over the 3 s that follow it
          (fixed seed, file order kept), so the replay does not see a 20-request burst every 3 s.

Rows keep their own timestamps, counted from the window start. The simulator sends a session's first request at
its timestamp and each later one (its timestamp minus the previous row's) after the previous answer ends.
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["bailian", "mooncake"])
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--start-s", type=float, required=True)
ap.add_argument("--seconds", type=float, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--spread-ms", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
lo, hi = args.start_s * 1000.0, (args.start_s + args.seconds) * 1000.0
MAX_BRANCH = 2
follow = {}
if args.kind == "mooncake":
    with open(args.src) as f:
        for line in f:
            ids = json.loads(line)["hash_ids"]
            for a, b in zip(ids, ids[1:]):
                s = follow.setdefault(a, set())
                if len(s) <= MAX_BRANCH:
                    s.add(b)
spread = {}
if args.spread_ms > 0:
    import random
    rng = random.Random(args.seed)
    ticks = {}
    with open(args.src) as f:
        for n, line in enumerate(f):
            ticks.setdefault(json.loads(line)["timestamp"], []).append(n)
    for members in ticks.values():
        for n, off in zip(members, sorted(rng.uniform(0.0, args.spread_ms) for _ in members)):
            spread[n] = off
session_of, terminal, rows, sessions, dropped = {}, {}, [], {}, 0
with open(args.src) as f:
    for n, line in enumerate(f):
        r = json.loads(line)
        ids = list(r["hash_ids"])
        if args.kind == "bailian":
            t = r["timestamp"] * 1000.0
            sid = session_of.get(r.get("parent_chat_id", -1))
            if sid is None:
                sid = f"{args.name}/{r['chat_id']}"
            session_of[r["chat_id"]] = sid
            block = 16
        else:
            t = float(r["timestamp"]) + spread.get(n, 0.0)
            block = 512
            full = r["input_length"] // block
            sid = None
            for h in reversed(ids):
                sid = terminal.get(h)
                if sid is not None:
                    break
            if sid is None:
                sid = f"{args.name}/{n}"
            if full >= 1 and len(follow.get(ids[full - 1], ())) <= MAX_BRANCH:
                terminal[ids[full - 1]] = sid
        if t < lo or t >= hi:
            continue
        if r["output_length"] <= 0 or r["input_length"] <= 0:
            dropped += 1
            continue
        if len(ids) * block < r["input_length"]:
            ids.append((1 << 40) + n)
        sessions[sid] = sessions.get(sid, 0) + 1
        rows.append((t, json.dumps({"session_id": sid, "timestamp": round(t - lo, 1), "input_length": r["input_length"],
                                    "output_length": r["output_length"], "hash_ids": ids}, separators=(",", ":"))))
rows.sort(key=lambda x: x[0])
args.out.write_text("\n".join(line for _, line in rows) + "\n")
print(f"{args.out.name}: {len(rows)} requests ({len(rows) / args.seconds:.2f}/s), {len(sessions)} sessions "
      f"({sum(v > 1 for v in sessions.values())} with more than one request, longest {max(sessions.values())}), {dropped} dropped")
