#!/usr/bin/env python3
"""Find the arrival-rate multiplier at which LRU reaches a target goodput.

  find_load.py --trace traces/x.jsonl --timing-model models/m.json --blocks 12999 --target 50

Tries multipliers on a 5% grid around a first guess and prints each one's LRU
goodput. The choice uses the start policy only (LRU), never another policy.
"""
import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"


def goodput(trace, timing, blocks, speedup, runs):
    out = runs / f"{trace.stem}-b{blocks}-x{speedup:g}"
    if not (out / "summary.json").exists():
        subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(trace), "--policy", "lru",
                        "--blocks", str(blocks), "--speedup", str(speedup), "--timing-model", str(timing),
                        "--out", str(out)], check=True, capture_output=True)
    return json.loads((out / "summary.json").read_text())["goodput_pct"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--timing-model", type=Path, required=True)
    ap.add_argument("--blocks", type=int, default=12999)
    ap.add_argument("--target", type=float, default=50.0)
    ap.add_argument("--start", type=float, default=1.0)
    ap.add_argument("--runs", type=Path, default=ROOT / "runs/find-load")
    args = ap.parse_args()
    step, s = 1.05, args.start
    seen = {s: goodput(args.trace, args.timing_model, args.blocks, s, args.runs)}
    # walk towards the target on a 5% grid, then keep the closest point
    for _ in range(40):
        s = round(s * step if seen[s] > args.target else s / step, 4)
        if s in seen:
            break
        seen[s] = goodput(args.trace, args.timing_model, args.blocks, s, args.runs)
        ordered = sorted(seen)
        if any(seen[a] >= args.target >= seen[b] for a, b in zip(ordered, ordered[1:])):
            break
    best = min(seen, key=lambda k: abs(seen[k] - args.target))
    print(json.dumps({"trace": args.trace.name, "blocks": args.blocks, "target": args.target, "chosen_speedup": best,
                      "lru_goodput_pct": seen[best], "tried": {str(k): seen[k] for k in sorted(seen)}}))


if __name__ == "__main__":
    main()
