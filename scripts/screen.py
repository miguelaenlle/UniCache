#!/usr/bin/env python3
"""Stage 1 screen: traces x cache sizes x policies on the untuned simulator.

Writes results/stage1.csv plus the two tables of the plan (1a run time, 1b
hit-ratio spread) to results/stage1.md.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
FULL = 26434
POLICIES = ["none", "lru", "fifo", "lfu", "lecar", "output_first", "task_aware", "opt"]


SPEEDUP = 1.0
TIMING = None


def run(trace, policy, blocks, out, extra=()):
    if (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text())
    cmd = [str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(trace), "--policy", policy,
           "--blocks", str(blocks), "--speedup", str(SPEEDUP), "--out", str(out), *extra]
    if TIMING:
        cmd += ["--timing-model", str(TIMING)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{trace.name} {policy} {blocks}: {proc.stderr[-1500:]}")
    return json.loads((out / "summary.json").read_text())


def sha(path):
    """Digest of the per-request records without the request uuid, which is random per run."""
    digest = hashlib.sha256()
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            record.pop("uuid", None)
            digest.update(json.dumps(record, sort_keys=True).encode())
    return digest.hexdigest()[:16]


def cell(trace, blocks, runs_dir):
    """All policies for one (trace, cache size). LRU first: OPT needs its record."""
    base = runs_dir / trace.stem / f"b{blocks}"
    uses = base / "lru-uses.pkl"
    rows = [run(trace, "lru", blocks, base / "lru", ["--record", str(uses), "--keep-requests"])]
    native = run(trace, "native", blocks, base / "native", ["--keep-requests"])
    parity = sha(base / "lru/requests.jsonl") == sha(base / "native/requests.jsonl")
    rows[0]["lru_matches_native"] = parity
    rows[0]["native_wall_s"] = native["wall_s"]
    for policy in POLICIES:
        if policy == "lru":
            continue
        extra = ["--params", json.dumps({"uses": str(uses)})] if policy == "opt" else []
        rows.append(run(trace, policy, blocks, base / policy, extra))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", type=Path, required=True)
    ap.add_argument("--fractions", nargs="+", type=float, default=[1.0, 0.5, 0.25])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--speedup", type=float, default=1.0)
    ap.add_argument("--tag", default="stage1")
    ap.add_argument("--timing-model", type=Path, help="fitted timing model; omit for untuned")
    ap.add_argument("--blocks", nargs="+", type=int, help="cache sizes in blocks (overrides --fractions)")
    ap.add_argument("--runs", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    global SPEEDUP, TIMING
    SPEEDUP = args.speedup
    TIMING = args.timing_model.resolve() if args.timing_model else None
    args.runs = args.runs or ROOT / "runs" / args.tag
    sizes = args.blocks or [round(FULL * f) for f in args.fractions]
    cells = [(t.resolve(), b) for t in args.traces for b in sizes]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda c: cell(c[0], c[1], args.runs), cells))
    rows = [r for group in results for r in group]
    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["trace", "speedup", "blocks", "policy", "timing", "requests", "prompt_tokens", "goodput_pct", "hit_ratio_pct",
              "recomputed_after_eviction_pct", "ttft_mean_ms", "ttft_p50_ms", "ttft_p90_ms",
              "wall_s", "peak_rss_gb", "lru_matches_native", "native_wall_s"]
    with open(args.out / f"{args.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} replays -> {args.out / (args.tag + '.csv')}")


if __name__ == "__main__":
    sys.exit(main())
