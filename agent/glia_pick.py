#!/usr/bin/env python3
"""Helpers for agent/run_glia.sh.

  glia_pick.py best <run>               -> "<submission> <mean latency ms> <goodput %>" of the best submission so far
  glia_pick.py final <run> <research>   writes final_submission and best_submission into run.json: the ablator's latest
                                        submission (number > research) whose mean latency is within 1% of the best
                                        submission's and inside the p99 limit (goodput score: whose goodput is
                                        within 0.5 pp of the best's), else the best submission
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submit import GUARD, ranker  # noqa: E402

mode, run = sys.argv[1], Path(sys.argv[2])
cfg = json.loads((run / "run.json").read_text())
reports = [json.loads(p.read_text()) for p in sorted((run / "submissions").glob("*/report.json"))]
ok = [r for r in reports if r["status"] == "ok"]
best = max(ok, key=ranker(cfg.get("objective", "goodput"), reports[0]))
if mode == "best":
    print(best["submission"], round(best.get("latency_mean_ms") or 0), best.get("goodput_pct"))
else:
    research = int(sys.argv[3])
    limit = GUARD * (reports[0].get("ttft_p99_ms") or 1e18)
    final = best["submission"]
    obj = cfg.get("objective", "goodput")
    for r in ok:
        if r["submission"] <= research:
            continue
        if obj == "goodput":
            keep = r["goodput_pct"] >= best["goodput_pct"] - 0.5
        elif obj == "latency":
            keep = r["latency_mean_ms"] <= 1.01 * best["latency_mean_ms"]
        else:
            keep = r["latency_mean_ms"] <= 1.01 * best["latency_mean_ms"] and r["ttft_p99_ms"] <= limit
        if keep:
            final = r["submission"]
    cfg.update(final_submission=final, best_submission=best["submission"])
    (run / "run.json").write_text(json.dumps(cfg, indent=1))
    print("best", best["submission"], "final", final)
