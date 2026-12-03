#!/usr/bin/env python3
"""Convert UniCache agent-split traces to AISim's Mooncake JSONL format.

Each UniCache split is a `<split>.jsonl` of sessions (token ids per turn) plus a
`<split>.yaml` with frozen first-turn arrival times and think-time parameters.
Several task splits are merged into one trace, one row per turn:

  session_id   "<task>/<session id>"   (rows of a session are turns, in order)
  timestamp    first turn only, ms
  delay        later turns, ms: think time after the previous turn completes
  input_length, output_length          token counts
  hash_ids     one id per 16-token block of the full prompt, chained on the
               prefix, so two prompts share id k only if they share blocks 0..k

Think times are drawn here from lognormal(mu, sigma) with a seed per session
and turn. They follow UniCache's distribution but are not its exact draws.
"""
import argparse
import hashlib
import json
import random
import struct
from pathlib import Path

import yaml

BLOCK = 16


class PrefixIds:
    """Map each distinct chained prefix (by content) to a small integer."""

    def __init__(self):
        self.ids = {}

    def blocks(self, tokens):
        out = []
        digest = b""
        for start in range(0, len(tokens), BLOCK):
            block = tokens[start : start + BLOCK]
            digest = hashlib.blake2b(
                digest + struct.pack(f"<{len(block)}I", *block), digest_size=12
            ).digest()
            out.append(self.ids.setdefault(digest, len(self.ids)))
        return out


def load_split(split_dir: Path, split: str):
    cfg = yaml.safe_load((split_dir / f"{split}.yaml").read_text())["tasks"][0]
    sessions = {}
    with open(split_dir / f"{split}.jsonl") as f:
        for line in f:
            (sid, body), = json.loads(line).items()
            sessions[sid] = body
    return cfg, sessions


def convert(split_dirs, split, out_path, ids):
    rows = []  # (first-turn arrival s, task, session id, [turn rows])
    stats = {}
    for split_dir in split_dirs:
        cfg, sessions = load_split(split_dir, split)
        task = cfg["name"]
        mu, sigma, seed = float(cfg["mu"]), float(cfg["sigma"]), int(cfg["seed"])
        for sid, arrival in cfg["frozen_arrivals"].items():
            body = sessions[sid]
            turns = []
            for k in range(1, int(body["num_turns"]) + 1):
                turn = body[f"turn_{k}"]
                prompt, output = turn["input_ids"], turn["response_ids"]
                row = {
                    "session_id": f"{task}/{sid}",
                    "input_length": len(prompt),
                    "output_length": max(1, len(output)),
                    "hash_ids": ids.blocks(prompt),
                }
                if k == 1:
                    row["timestamp"] = round(arrival * 1000.0, 3)
                else:
                    rng = random.Random(f"{seed}/{task}/{sid}/{k}")
                    think_s = rng.lognormvariate(mu, sigma) if (mu or sigma) else 0.0
                    row["delay"] = round(think_s * 1000.0, 3)
                turns.append(row)
            rows.append((arrival, task, sid, turns))
            s = stats.setdefault(task, {"sessions": 0, "requests": 0, "prompt_tokens": 0, "output_tokens": 0})
            s["sessions"] += 1
            s["requests"] += len(turns)
            s["prompt_tokens"] += sum(t["input_length"] for t in turns)
            s["output_tokens"] += sum(t["output_length"] for t in turns)
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for _, _, _, turns in rows:
            for row in turns:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
    total = {k: sum(s[k] for s in stats.values()) for k in ("sessions", "requests", "prompt_tokens", "output_tokens")}
    return {"file": out_path.name, "tasks": stats, "total": total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("split_dirs", nargs="+", type=Path)
    args = ap.parse_args()
    ids = PrefixIds()  # shared by both splits so equal prefixes get equal ids
    manifest = {"name": args.name, "block_size": BLOCK, "sources": ["/".join(d.resolve().parts[-4:]) for d in args.split_dirs]}
    for split, label in (("tune", "train"), ("eval", "heldout")):
        manifest[label] = convert(args.split_dirs, split, args.out_dir / f"{args.name}.{label}.jsonl", ids)
    (args.out_dir / f"{args.name}.manifest.json").write_text(json.dumps(manifest, indent=1))
    for label in ("train", "heldout"):
        t = manifest[label]["total"]
        print(f"{args.name}.{label}: {t['sessions']} sessions, {t['requests']} requests, "
              f"{t['prompt_tokens'] / 1e6:.2f}M prompt tokens, {t['output_tokens'] / 1e6:.2f}M output tokens")


if __name__ == "__main__":
    main()
