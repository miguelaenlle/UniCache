#!/usr/bin/env python3
"""Turn one UniCache online-serving window (sessions.jsonl + tasks_config.yaml, as written by the UniCache
fork's scripts/online_serving/convert_window.py) into the trace format the simulator replays.

  convert_text_window.py --src ../UniCache/TaskData/OnlineServing/bailian-coder-v2/w3 --name bc --out traces/bc.train.jsonl

Each request there is a one-turn session holding token ids. Here:
  hash_ids    one id per 16 prompt tokens, chained on the prefix (two requests share an id only if that block
              and everything before it are identical); the partial last block gets an id of its own;
  timestamp   the recorded arrival time (ms from the start of the window). The simulator sends a session's
              first request at its timestamp and each later one (timestamp difference to the previous row)
              after the previous answer ends, so sessions are replayed closed loop;
  session_id  inferred. A request joins the session of the latest earlier request whose whole prompt (all its
              full blocks, at least MIN_BLOCKS) is a prefix of its own; otherwise it starts a session. The source
              windows carry no conversation ids.
Generated tokens are not written: as in the other traces here, a follow-up turn recomputes the previous answer.
"""
import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

BLOCK = 16
MIN_BLOCKS = 4

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()

arrival = {}
for line in open(args.src / "tasks_config.yaml"):
    m = re.fullmatch(r"\s+(\S+): ([0-9.eE+-]+)\s*", line)
    if m and "-" in m.group(1):
        arrival[m.group(1)] = float(m.group(2))

reqs = []
with open(args.src / "sessions.jsonl") as f:
    for line in f:
        (sid, v), = json.loads(line).items()
        if sid in arrival:
            turn = v["turn_1"]
            reqs.append((arrival[sid], sid, turn["input_ids"], len(turn["response_ids"])))
reqs.sort(key=lambda r: r[0])


def chain(tokens):
    ids, prev = [], b""
    full = len(tokens) // BLOCK
    for k in range(full):
        prev = hashlib.blake2b(prev + struct.pack(f"<{BLOCK}I", *tokens[k * BLOCK:(k + 1) * BLOCK]), digest_size=6).digest()
        ids.append(int.from_bytes(prev, "little"))
    return ids, full


terminal, rows, sessions, n_sessions = {}, [], {}, 0
for i, (t, sid, tokens, out_len) in enumerate(reqs):
    if not tokens or out_len <= 0:
        continue
    ids, full = chain(tokens)
    session = None
    for j in range(full - 1, MIN_BLOCKS - 2, -1):
        session = terminal.get(ids[j])
        if session is not None:
            break
    if session is None:
        session = f"{args.name}/{n_sessions}"
        n_sessions += 1
    if full >= MIN_BLOCKS:
        terminal[ids[full - 1]] = session
    sessions[session] = sessions.get(session, 0) + 1
    if len(tokens) % BLOCK:
        ids.append((1 << 50) + i)
    rows.append(json.dumps({"session_id": session, "timestamp": round(t * 1000.0, 1), "input_length": len(tokens),
                            "output_length": out_len, "hash_ids": ids}, separators=(",", ":")))
args.out.write_text("\n".join(rows) + "\n")
span = reqs[-1][0] - reqs[0][0]
print(f"{args.out.name}: {len(rows)} requests over {span:.0f} s ({len(rows) / span:.2f}/s), {len(sessions)} sessions "
      f"({sum(v > 1 for v in sessions.values())} with more than one request, longest {max(sessions.values())})")
