#!/usr/bin/env python3
"""Would scoring submissions at several loads pick better? (simulator only, after the fact)

  selection_multiload.py runs/agents/t3-single-b [more runs ...]

Replays every accepted submission on the TUNE window at 0.95x, 1.0x and 1.05x of the run's rate and
compares three ways of picking one: best tune goodput at the run's rate (what the harness does),
best mean tune goodput over the three rates, best worst-case tune goodput over the three rates.
Each pick is scored by its held-out gain over LRU from results/selection-check.csv.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
held = {(r["run"], int(r["submission"])): float(r["heldout_goodput_pct"])
        for r in csv.DictReader(open(ROOT / "results/selection-check.csv"))}
print("| Run | Pick by tune goodput at one rate | Pick by mean over 3 rates | Pick by worst of 3 rates | Best possible |")
print("|---|---:|---:|---:|---:|")
for arg in sys.argv[1:]:
    run = (ROOT / arg).resolve()
    cfg = json.loads((run / "run.json").read_text())
    scores = {}
    for d in sorted((run / "submissions").glob("[0-9][0-9][0-9]")):
        rep = json.loads((d / "report.json").read_text())
        if rep["status"] != "ok":
            continue
        vals = []
        for f in (0.95, 1.0, 1.05):
            x = round(cfg["speedup"] * f, 4)
            out = run / "tune-rates" / f"x{x}" / d.name
            if not (out / "summary.json").exists():
                subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", cfg["tune_trace"], "--policy", str(d / "policy.py"),
                                "--blocks", str(cfg["blocks"]), "--speedup", str(x), "--timing-model", cfg["timing_model"],
                                "--out", str(out)], check=True, capture_output=True)
                (out / "requests.jsonl").unlink(missing_ok=True)
            vals.append(json.loads((out / "summary.json").read_text())["goodput_pct"])
        scores[rep["submission"]] = vals
    lru = held[(run.name, 0)]
    subs = [s for s in scores if s]
    one = max(subs, key=lambda s: (scores[s][1], -s))
    mean = max(subs, key=lambda s: (sum(scores[s]), -s))
    worst = max(subs, key=lambda s: (min(a - b for a, b in zip(scores[s], scores[0])), -s))
    g = lambda s: f"{held[(run.name, s)] - lru:+.1f} (#{s})"
    print(f"| {run.name} | {g(one)} | {g(mean)} | {g(worst)} | {max(held[(run.name, s)] for s in subs) - lru:+.1f} |", flush=True)
