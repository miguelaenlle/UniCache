#!/usr/bin/env python3
"""Close out one re-tune run of the hourly drift study: pick its policy and score it on the hours after the drift point.

  score_tune.py <run-dir>          (run folder from scripts/online2/tune_setup.py, after agent/run_glia.sh)

The run's policy is the team's final submission (run.json: final_submission, set by agent/glia_pick.py), else its best
tune submission. Held-out: server-hours [t + 1, t + 7) of the period, replayed once from an empty cache under the
default, the old deployed policy, the library policy the loop switched to, and the run's policy. Hour t (the hour
that passes while the team works) is the gate hour, scored the same way. Writes <run>/online2-result.json.
The same checks as agent/finalize.py: the policy check and the transcript scan.
"""
import json
import sys
from pathlib import Path

import lib

ROOT = lib.ROOT
sys.path.insert(0, str(ROOT / "agent"))
from finalize import transcript_flags  # noqa: E402
from make_run import ARM  # noqa: E402
from policy_check import check  # noqa: E402
from submit import ranker  # noqa: E402

HELD_HOURS = 6


def main():
    run = Path(sys.argv[1]).resolve()
    cfg = json.loads((run / "run.json").read_text())
    meta = json.loads((run / "online2.json").read_text())
    reports = [json.loads(p.read_text()) for p in sorted((run / "submissions").glob("*/report.json"))]
    ok = [r for r in reports if r["status"] == "ok"]
    best = max(ok, key=ranker(cfg["objective"], reports[0]))
    sel = best
    if cfg.get("final_submission") is not None:
        sel = next(r for r in ok if r["submission"] == cfg["final_submission"])
    policy = run / "submissions" / f"{sel['submission']:03d}" / "policy.py"
    problems = check(policy.read_text(), ARM["both"]["classes"], ARM["both"]["methods"])
    t, period = meta["t"], meta["period"]
    held, gate = lib.slice_hours(period, t + 1, t + 1 + HELD_HOURS), lib.slice_hours(period, t, t + 1)
    cand = "default" if sel["submission"] == 0 or problems else str(policy)
    res = {"run": run.name, **meta, "submissions": len(reports) - 1, "ok_submissions": len(ok) - 1, "selected_submission": sel["submission"],
           "best_submission": best["submission"], "policy_check": problems or "ok", "policy": None if cand == "default" else cand,
           "policy_lines": len(policy.read_text().splitlines()),
           "tune": {"default": {k: reports[0].get(k) for k in ("goodput_pct", "latency_mean_ms", "ttft_p99_ms")},
                    "selected": {k: sel.get(k) for k in ("goodput_pct", "latency_mean_ms", "ttft_p99_ms")}},
           "transcript": transcript_flags(run)}
    for label, trace in (("held", held), ("gate", gate)):
        res[label] = {"default": lib.shadow(trace, "default"), "deployed": lib.shadow(trace, meta["deployed"]),
                      "switch": lib.shadow(trace, meta["switch"]), "candidate": lib.shadow(trace, cand)}
    done, start = run / "agent.done", cfg.get("started_at")
    res["agent_minutes"] = round((done.stat().st_mtime - start) / 60, 1) if done.exists() and start else None
    (run / "online2-result.json").write_text(json.dumps(res, indent=1))
    h = res["held"]
    print(f"{run.name}: submission {sel['submission']} of {res['submissions']}, {res['agent_minutes']} min; held-out goodput default {h['default']['goodput_pct']:.1f}%, "
          f"old deployed {h['deployed']['goodput_pct']:.1f}%, switched-to {h['switch']['goodput_pct']:.1f}%, team {h['candidate']['goodput_pct']:.1f}%; "
          f"outside-workspace file access: {len(res['transcript'].get('file_access_outside_workspace', []))}")


if __name__ == "__main__":
    main()
