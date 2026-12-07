#!/usr/bin/env python3
"""Host side of `./bin/submit` in a whole-engine run: build the engine with the agent's edits and score it on the
tune replay. Same budget rules, score and report as agent/submit.py; nothing about the held-out window is read here.

  engine_submit.py <run-dir>
"""
import csv
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import common as c  # noqa: E402
from submit import GUARD, breakdown, ranker, session_times  # noqa: E402  (agent/submit.py)

KEYS = ("goodput_pct", "hit_ratio_pct", "ttft_mean_ms", "ttft_p50_ms", "ttft_p90_ms", "ttft_p99_ms", "ttft_max_ms", "itl_mean_ms", "latency_mean_ms")


def score(cfg, run: Path, sub: Path, src: Path, changed, deleted, trace=None):
    """Apply, build, replay, audit. -> report fields"""
    tree, target, pysrc = run / "build/tree", run / "build/target", run / "build/pysrc"
    c.apply(tree, src, changed, deleted)
    report = dict(c.snapshot(sub, src, tree, changed, deleted))
    ok, seconds, err = c.build(tree, target, pysrc)
    report["build_seconds"] = round(seconds, 1)
    if not ok:
        return {**report, "status": "build_failed", "error": err}
    t0 = time.time()
    trace = trace or cfg["tune_trace"]
    summary, err = c.replay(cfg, trace, pysrc, sub / "replay")
    if summary is None:
        c.clean_replay(sub / "replay")
        return {**report, "status": "failed", "error": err}
    problems, facts = c.audit(trace, sub / "replay")
    if problems:
        c.clean_replay(sub / "replay")
        return {**report, "status": "rejected", "problems": problems, "audit": facts}
    report.update(status="ok", **{k: summary.get(k) for k in KEYS}, replay_seconds=round(time.time() - t0, 1), audit=facts,
                  breakdown=breakdown(sub / "replay/requests.jsonl"), **session_times(sub / "replay/requests.jsonl"))
    c.clean_replay(sub / "replay")
    return report


def main():
    run = Path(sys.argv[1]).resolve()
    cfg = json.loads((run / "run.json").read_text())
    ws = run / "ws"
    n = len(sorted((run / "submissions").glob("[0-9][0-9][0-9]")))
    remaining_s = cfg["deadline"] - time.time()
    if n > cfg["max_submissions"]:
        print(f"No submissions left ({cfg['max_submissions']} used). Stop here; your best submission is kept.")
        return 2
    if remaining_s <= 0:
        print("The time limit has passed. Stop here; your best submission is kept.")
        return 2
    changed, deleted, ignored = c.scan(ws / "src")
    sub = run / "submissions" / f"{n:03d}"
    sub.mkdir(parents=True)
    report = {"submission": n}
    problems = c.static_check(ws / "src", changed)
    if problems:
        report.update(status="rejected", problems=problems, files=changed)
    else:
        report.update(score(cfg, run, sub, ws / "src", changed, deleted))
    report["ignored_edits"] = ignored
    (sub / "report.json").write_text(json.dumps(report, indent=1))
    (ws / "reports").mkdir(exist_ok=True)
    shutil.copy(sub / "report.json", ws / "reports" / f"{n:03d}.json")
    history = ws / "history.csv"
    new = not history.exists()
    with open(history, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["submission", "status", "goodput_pct", "hit_ratio_pct", "ttft_mean_ms", "latency_mean_ms", "ttft_p99_ms"])
        w.writerow([n, report["status"]] + [report.get(k, "") for k in ("goodput_pct", "hit_ratio_pct", "ttft_mean_ms", "latency_mean_ms", "ttft_p99_ms")])
    reports = [json.loads(p.read_text()) for p in sorted((run / "submissions").glob("*/report.json"))]
    limit = GUARD * (reports[0].get("ttft_p99_ms") or 0)
    best = max(reports, key=ranker("latency_guard", reports[0]))
    print(f"Submission {n}: {report['status']}" + (f"   (build {report['build_seconds']:.0f} s)" if "build_seconds" in report else ""))
    if "files_touched" in report:
        print(f"  applied edits: {report['files_touched']} files, +{report['lines_added']} -{report['lines_removed']} lines against the original engine")
    if ignored:
        print(f"  NOT applied ({len(ignored)} files outside src/engine or protected): " + ", ".join("src/" + p for p in ignored[:5]))
    if report["status"] == "ok":
        print(f"  mean latency {report['latency_mean_ms']:.0f} ms   goodput {report['goodput_pct']:.2f}%   hit ratio {report['hit_ratio_pct']:.2f}%   "
              f"TTFT mean {report['ttft_mean_ms']:.0f} ms, p99 {report['ttft_p99_ms']:.0f} ms, worst {report['ttft_max_ms']:.0f} ms")
        within = report["ttft_p99_ms"] <= limit
        print(f"  p99 time to first token {report['ttft_p99_ms']:.0f} ms against a limit of {limit:.0f} ms: "
              + ("within the limit, this submission counts." if within else "OVER the limit, this submission does not count."))
    elif report["status"] == "rejected":
        print("  A rule in TASK.md is broken; nothing was scored:\n  " + "\n  ".join(report["problems"]))
    else:
        print("  " + report["error"].strip().replace("\n", "\n  "))
    print(f"Best so far: submission {best['submission']} at {best.get('latency_mean_ms') or float('nan'):.0f} ms mean latency.")
    print(f"Full report: reports/{n:03d}.json.  Submissions left: {cfg['max_submissions'] - n}.  Minutes left: {max(0, remaining_s) / 60:.0f}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
