#!/usr/bin/env python3
"""Simulator sweep: gain over LRU by load, cache size and policy, for one trace family.

  gain_sweep.py --family t2 --half tune --blocks 12999 7999 --speedups 0.9 1.0 1.075 \\
      --policies lfu task_aware opt agent_single agent_multi --out results/gain-sweep.csv

One CSV row per (family, half, blocks, speedup, policy): goodput, hit ratio, mean
first-token time, mean end-to-end latency. LRU always runs (it is the baseline and
OPT's reference). Agent policies replay their own copy of the window (opaque session
ids), exactly as in the agent runs. Rows already in the CSV are not rerun.
"""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
TIMING = ROOT / "models/gh200-qwen3-32b-fp8-v4.json"
WINDOWS = {"t1": ("unicache-t1.train.w240.jsonl", "unicache-t1.heldout.w240.jsonl"),
           "t2": ("unicache-t2.train.w420.jsonl", "unicache-t2.heldout.w420.jsonl"),
           "t3": ("unicache-t3.train.w420.jsonl", "unicache-t3.heldout.w420.jsonl")}
FIELDS = ["family", "half", "blocks", "speedup", "policy", "requests", "goodput_pct", "hit_ratio_pct",
          "ttft_mean_ms", "e2e_mean_ms", "rejected_over_context"]


def resolve(family, half, policy):
    """-> (trace path, policy name for run_replay)"""
    if policy.startswith("agent_"):
        # agent_single, agent_multi: this family's round-a agents; agent_single_b: round b.
        parts = policy.split("_")
        variant, rnd = parts[1], (parts[2] if len(parts) > 2 else "a")
        return ROOT / f"runs/agents/{family}-{variant}-{rnd}/private/{half}.jsonl", f"agent_{family}_{variant}_{rnd}"
    return ROOT / "traces" / WINDOWS[family][0 if half == "tune" else 1], policy


def replay(trace, policy, blocks, speedup, out, extra=()):
    cmd = [str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(trace), "--policy", policy,
           "--blocks", str(blocks), "--speedup", str(speedup), "--timing-model", str(TIMING), "--out", str(out), *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{trace.name} {policy} {blocks} x{speedup}: {proc.stderr[-1500:]}")
    summary = json.loads((out / "summary.json").read_text())
    e2e = [json.loads(line)["e2e_latency_ms"] for line in open(out / "requests.jsonl")]
    summary["e2e_mean_ms"] = sum(e2e) / len(e2e)
    (out / "requests.jsonl").unlink()
    return summary


def cell(family, half, blocks, speedup, policies, runs, have):
    base = runs / f"{family}-{half}-b{blocks}-x{speedup}"
    rows = []
    uses = base / "lru-uses.pkl"
    todo = [p for p in ["lru", *policies] if (family, half, str(blocks), str(speedup), p) not in have]
    if "opt" in todo and "lru" not in todo:
        todo.insert(0, "lru")  # OPT needs LRU's record of block uses
    for policy in todo:
        trace, name = resolve(family, half, policy)
        extra = []
        if policy == "lru":
            extra = ["--record", str(uses)]
        elif policy == "opt":
            extra = ["--params", json.dumps({"uses": str(uses)})]
        s = replay(trace, name, blocks, speedup, base / policy, extra)
        rows.append({"family": family, "half": half, "blocks": blocks, "speedup": speedup, "policy": policy,
                     "requests": s["requests"], "goodput_pct": round(s["goodput_pct"], 2),
                     "hit_ratio_pct": round(s["hit_ratio_pct"], 2), "ttft_mean_ms": round(s["ttft_mean_ms"], 1),
                     "e2e_mean_ms": round(s["e2e_mean_ms"], 1), "rejected_over_context": s["rejected_over_context"]})
    uses.unlink(missing_ok=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", nargs="+", required=True, choices=list(WINDOWS))
    ap.add_argument("--half", nargs="+", default=["tune"], choices=["tune", "heldout"])
    ap.add_argument("--blocks", nargs="+", type=int, required=True)
    ap.add_argument("--speedups", nargs="+", type=float, required=True)
    ap.add_argument("--policies", nargs="+", default=["lfu", "task_aware", "output_first", "opt"])
    ap.add_argument("--out", type=Path, default=ROOT / "results/gain-sweep.csv")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs/gain-sweep")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()

    have = set()
    if args.out.exists():
        have = {(r["family"], r["half"], r["blocks"], r["speedup"], r["policy"]) for r in csv.DictReader(open(args.out))}
    else:
        with open(args.out, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()
    cells = [(fam, half, b, x) for fam in args.family for half in args.half for b in args.blocks for x in args.speedups]
    with ThreadPoolExecutor(args.jobs) as pool:
        for rows in pool.map(lambda c: cell(*c, args.policies, args.runs, have), cells):
            # LRU may have been rerun only as OPT's reference; keep one row per key.
            rows = [r for r in rows if (r["family"], r["half"], str(r["blocks"]), str(r["speedup"]), r["policy"]) not in have]
            with open(args.out, "a", newline="") as f:
                csv.DictWriter(f, FIELDS).writerows(rows)
            lru = next((r for r in rows if r["policy"] == "lru"), None)
            for r in rows:
                gain = f"{r['goodput_pct'] - lru['goodput_pct']:+6.1f}" if lru else "      "
                print(f"{r['family']} {r['half']:7} b{r['blocks']:<6} x{r['speedup']:<6} {r['policy']:13} "
                      f"goodput {r['goodput_pct']:5.1f} ({gain})  hit {r['hit_ratio_pct']:5.1f}  "
                      f"ttft {r['ttft_mean_ms']:8.0f} ms  e2e {r['e2e_mean_ms']:8.0f} ms", flush=True)


if __name__ == "__main__":
    main()
