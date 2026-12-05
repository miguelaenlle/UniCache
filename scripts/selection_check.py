#!/usr/bin/env python3
"""Is picking the submission with the best tune goodput a good way to pick? (simulator only)

  selection_check.py runs/agents/t2-single-b [more runs ...]

Scores every accepted submission of a finished agent run on the held-out window and compares the
one the harness selected (best tune goodput) with the best and the median on held-out. This is
analysis after the fact: nothing here feeds back into which policy is selected or sent to the GPU.
Writes results/selection-check.csv and prints one row per run.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
OUT = ROOT / "results/selection-check.csv"


def replay(cfg, policy, out):
    if not (out / "summary.json").exists():
        subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", cfg["heldout_trace"], "--policy", str(policy),
                        "--blocks", str(cfg["blocks"]), "--speedup", str(cfg["speedup"]), "--timing-model", cfg["timing_model"],
                        "--out", str(out)], check=True, capture_output=True)
        (out / "requests.jsonl").unlink(missing_ok=True)
    return json.loads((out / "summary.json").read_text())


def spearman(a, b):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else float("nan")


rows = []
print("| Run | Accepted submissions | Held-out LRU | Selected (by tune) | Best on held-out | Median on held-out | Rank correlation tune vs held-out |")
print("|---|---:|---:|---:|---:|---:|---:|")
for arg in sys.argv[1:]:
    run = (ROOT / arg).resolve()
    cfg = json.loads((run / "run.json").read_text())
    result = json.loads((run / "result.json").read_text())
    subs = []
    for d in sorted((run / "submissions").glob("[0-9][0-9][0-9]")):
        rep = json.loads((d / "report.json").read_text())
        if rep["status"] != "ok":
            continue
        s = replay(cfg, d / "policy.py", run / "heldout-all" / d.name)
        subs.append((rep["submission"], rep["goodput_pct"], s["goodput_pct"], s["hit_ratio_pct"]))
        rows.append({"run": run.name, "submission": rep["submission"], "tune_goodput_pct": round(rep["goodput_pct"], 2),
                     "heldout_goodput_pct": round(s["goodput_pct"], 2), "heldout_hit_ratio_pct": round(s["hit_ratio_pct"], 2),
                     "selected": int(rep["submission"] == result["selected_submission"])})
    lru = subs[0][2]
    agent = [s for s in subs if s[0] != 0]
    sel = next(s for s in subs if s[0] == result["selected_submission"])
    held = sorted(s[2] for s in agent)
    best = max(agent, key=lambda s: s[2])
    print(f"| {run.name} | {len(agent)} | {lru:.1f}% | {sel[2] - lru:+.1f} (#{sel[0]}) | {best[2] - lru:+.1f} (#{best[0]}) | "
          f"{held[len(held) // 2] - lru:+.1f} | {spearman([s[1] for s in agent], [s[2] for s in agent]):.2f} |", flush=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
