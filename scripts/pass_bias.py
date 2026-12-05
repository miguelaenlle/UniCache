#!/usr/bin/env python3
"""How far off is the timing model on the passes of a real replay, in total?

  pass_bias.py --steplog runs/gpu/replay-N/steplog.jsonl [--model models/...v4.json]

In async serving a single pass's logged time can belong to its neighbour, but
back-to-back passes tile the busy period, so sums are exact. This prints
predicted / measured total pass time, split by how many requests were waiting.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "aisim/python/aisim/src"))
from aisim_core.sdk.fpm_learned import iter_fpm_records, rust_predictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steplog", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=ROOT / "models/gh200-qwen3-32b-fp8-v4.json")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(ROOT / "scripts/steplog_to_fpm.py"), "--steplog", str(args.steplog),
                        "--out-dir", tmp, "--naive-async"], check=True, capture_output=True)
        records = list(iter_fpm_records([f"{tmp}/fpm-fit.jsonl"]))
        waiting = {}
        import csv
        for row in csv.DictReader(open(f"{tmp}/passes.csv")):
            waiting[int(row["seq"])] = int(row["waiting"])
    predict = rust_predictor(json.loads(args.model.read_text()))
    buckets = defaultdict(lambda: [0, 0.0, 0.0])
    for fpm in records:
        try:
            pred = predict([fpm])
        except (ValueError, RuntimeError):
            continue
        if pred is None:
            continue
        w = waiting.get(fpm.get("counter_id"), 0)
        key = "waiting 0" if w == 0 else "waiting 1-9" if w < 10 else "waiting 10-49" if w < 50 else "waiting 50-199" if w < 200 else "waiting 200+"
        for k in (key, "all passes"):
            b = buckets[k]
            b[0] += 1; b[1] += pred; b[2] += fpm["wall_time"] * 1e3
    print(f"{args.steplog.parent.name}: predicted / measured total pass time (async correction not applied to measured)")
    for key in ("waiting 0", "waiting 1-9", "waiting 10-49", "waiting 50-199", "waiting 200+", "all passes"):
        if key in buckets:
            n, p, a = buckets[key]
            print(f"  {key:16s} passes {n:6d}  measured {a / 1e3:7.1f} s  predicted {p / 1e3:7.1f} s  ratio {p / a:5.3f}  mean measured {a / n:6.2f} ms")


if __name__ == "__main__":
    main()
