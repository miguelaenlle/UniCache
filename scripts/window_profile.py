#!/usr/bin/env python3
"""One continuous replay per arrival-rate multiplier, scored per window of trace time (to see where a
long trace is loaded and where it is idle).

  window_profile.py --trace traces/online/ch-all.jsonl --window-s 604800 --speedups 3 5 8 11 [--policy lru]

Writes runs/online/profile/<trace>-<policy>-x<speedup>/windows.json and prints one row per window.
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from online_windows import per_window

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
ap = argparse.ArgumentParser()
ap.add_argument("--trace", type=Path, required=True)
ap.add_argument("--window-s", type=float, required=True)
ap.add_argument("--speedups", type=float, nargs="+", required=True)
ap.add_argument("--blocks", type=int, default=12999)
ap.add_argument("--policy", default="lru")
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--joint", action="store_true", help="the policy file also orders the queue")
ap.add_argument("--label", help="name for the output folder (default: the policy name)")
args = ap.parse_args()


def run(x):
    out = ROOT / "runs/online/profile" / f"{args.trace.stem}-{args.label or Path(args.policy).stem}-x{x:g}"
    if not (out / "windows.json").exists():
        subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(args.trace), "--policy", args.policy,
                        "--blocks", str(args.blocks), "--speedup", str(x), "--timing-model", str(ROOT / "models/gh200-qwen3-32b-fp8-v4.json"),
                        "--out", str(out), "--keep-requests"] + (["--joint"] if args.joint else []), check=True, capture_output=True)
        (out / "windows.json").write_text(json.dumps(per_window(out / "requests.jsonl", args.window_s, x)))
        for name in ("requests.jsonl", "execution-events.jsonl", "prediction.json"):
            (out / name).unlink(missing_ok=True)
    return x, json.loads((out / "windows.json").read_text()), json.loads((out / "summary.json").read_text())


with ThreadPoolExecutor(args.jobs) as pool:
    results = list(pool.map(run, args.speedups))
for x, w, s in results:
    print(f"\n{args.trace.name} x{x:g} {args.policy}: {s['requests']} requests, {s['rejected_over_context']} dropped over context, wall {s['wall_s']:.0f} s, peak {s['peak_rss_gb']} GB")
    for k, v in w.items():
        print(f"  window {int(k):3d}: requests {v['requests']:6d}  goodput {v['goodput']:5.1f}%  latency {v['latency']:9,.0f} ms  p99 first token {v['p99'] / 1000:7.1f} s  hit {v['hit']:5.1f}%")
