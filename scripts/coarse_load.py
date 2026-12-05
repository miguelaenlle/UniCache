#!/usr/bin/env python3
"""LRU goodput of a trace at several arrival-rate multipliers (to find where the knee is).

  coarse_load.py --trace traces/fi.train.jsonl --blocks 12999 --speedups 1 2 4 8
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
ap = argparse.ArgumentParser()
ap.add_argument("--trace", type=Path, required=True)
ap.add_argument("--blocks", type=int, default=12999)
ap.add_argument("--speedups", type=float, nargs="+", required=True)
ap.add_argument("--policy", default="lru")
ap.add_argument("--jobs", type=int, default=3)
args = ap.parse_args()


def run(x):
    out = ROOT / "runs/find-load" / f"{args.trace.stem}-b{args.blocks}-x{x:g}-{args.policy}"
    if not (out / "summary.json").exists():
        subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(args.trace), "--policy", args.policy, "--blocks", str(args.blocks),
                        "--speedup", str(x), "--timing-model", str(ROOT / "models/gh200-qwen3-32b-fp8-v4.json"), "--out", str(out)],
                       check=True, capture_output=True)
    s = json.loads((out / "summary.json").read_text())
    return x, s


with ThreadPoolExecutor(args.jobs) as pool:
    for x, s in pool.map(run, args.speedups):
        print(f"{args.trace.name} x{x:g} {args.policy}: goodput {s['goodput_pct']:.1f}%  hit {s['hit_ratio_pct']:.1f}%  latency {s['latency_mean_ms']:.0f} ms  "
              f"p99 ttft {s['ttft_p99_ms'] / 1000:.1f} s  requests {s['requests']} (dropped over context {s['rejected_over_context']})  wall {s['wall_s']:.0f} s")
