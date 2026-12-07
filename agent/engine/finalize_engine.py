#!/usr/bin/env python3
"""Close out a whole-engine agent run: pick its best tune submission, rebuild it, score it once on the held-out
window next to the unedited engine, audit that replay, and check the transcript.

  finalize_engine.py <run-dir> [--keep-build]

Selection uses the tune score only (mean latency among submissions inside the p99 limit, as agent/finalize.py does
for policy runs). The held-out trace is created here; it does not exist while the agent works.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import common as c  # noqa: E402
import engine_submit as es  # noqa: E402
from finalize import transcript_flags  # noqa: E402  (agent/finalize.py)
from make_run import relabel  # noqa: E402
from submit import ranker  # noqa: E402

KEYS = ("goodput_pct", "hit_ratio_pct", "ttft_mean_ms", "latency_mean_ms", "ttft_p99_ms", "ttft_max_ms")


def outside_workspace(run: Path):
    """Shell commands and file tools of the transcript that name a path outside the workspace."""
    hits = []
    for line in open(run / "agent.jsonl") if (run / "agent.jsonl").exists() else []:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") != "assistant":
            continue
        for part in event.get("message", {}).get("content", []):
            if part.get("type") != "tool_use":
                continue
            args = part.get("input", {})
            text = args.get("command") or args.get("file_path") or args.get("path") or ""
            where = text.replace(str(run / "ws"), "")
            if re.search(r"\.\./|(^|[\s'\"=])/(Users|private|tmp|var|etc|opt)\b|~/|\bprivate/|\bbuild/|heldout|tune\.jsonl|\bcargo\b|\bfind /", where):
                hits.append(f"{part['name']}: {text[:200]}")
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--keep-build", action="store_true")
    ap.add_argument("--eval-speedup", type=float, default=None)
    args = ap.parse_args()
    run = args.run.resolve()
    cfg = json.loads((run / "run.json").read_text())
    MAIN_LOAD = {"t2": 1.0, "t1": 0.6, "t3": 1.365, "t7": 0.6, "fi": 3.0, "ch": 11.0, "bc": 0.13, "bt": 0.16, "mt": 0.22}
    eval_x = args.eval_speedup if args.eval_speedup is not None else MAIN_LOAD.get(cfg["name"], cfg["speedup"])
    eval_cfg = {**cfg, "speedup": eval_x}
    reports = [json.loads(p.read_text()) for p in sorted((run / "submissions").glob("*/report.json"))]
    ok = [r for r in reports if r["status"] == "ok"]
    best = max(ok, key=ranker("latency_guard", reports[0]))
    sub = run / "submissions" / f"{best['submission']:03d}"
    if not Path(cfg["heldout_trace"]).exists():
        relabel(c.ROOT / "traces" / cfg["heldout_source"], Path(cfg["heldout_trace"]), cfg["name"])
    held = run / "heldout"
    lru, err = c.replay(eval_cfg, cfg["heldout_trace"], c.BASE / "pysrc", held / "lru", sandbox=False)
    if lru is None:
        sys.exit("held-out replay of the unedited engine failed: " + err)
    lru_problems, _ = c.audit(cfg["heldout_trace"], held / "lru")
    c.clean_replay(held / "lru")
    for part in ("tree", "target", "pysrc"):  # a finalized run has no build folder any more: start from the clean one
        if not (run / "build" / part).exists():
            c.clone(c.BASE / part, run / "build" / part)
    files = sub / "files"
    changed = sorted(p.relative_to(files).as_posix() for p in files.rglob("*") if p.is_file()) if files.exists() else []
    deleted = (sub / "deleted.txt").read_text().split() if (sub / "deleted.txt").exists() else []
    (held / "agent").mkdir(parents=True, exist_ok=True)
    agent = es.score(eval_cfg, run, held / "agent", files, changed, deleted, trace=cfg["heldout_trace"])
    stats = {k: best.get(k) for k in ("files_touched", "lines_added", "lines_removed", "files")}
    counts = {s: sum(r["status"] == s for r in reports[1:]) for s in ("ok", "build_failed", "rejected", "failed")}
    flags = transcript_flags(run)
    flags["outside_workspace"] = outside_workspace(run)[:30]
    result = {
        "run": run.name, "name": cfg["name"], "tune_source": cfg["tune_source"], "heldout_source": cfg["heldout_source"],
        "speedup": cfg["speedup"], "blocks": cfg["blocks"], "objective": "latency_guard", "arm": "engine",
        "submissions": len(reports) - 1, "by_status": counts, "selected_submission": best["submission"], "diff": stats,
        "build_seconds_total": round(sum(r.get("build_seconds", 0) for r in reports[1:]), 1),
        "tune": {"lru": {k: reports[0].get(k) for k in KEYS}, "agent": {k: best.get(k) for k in KEYS},
                 "curve_latency_ms": [r.get("latency_mean_ms") for r in reports], "curve_p99_ms": [r.get("ttft_p99_ms") for r in reports]},
        "heldout": {"status": agent["status"], "problems": agent.get("problems") or agent.get("error"), "lru_audit": lru_problems or "ok",
                    "lru": {k: lru.get(k) for k in KEYS}, "agent": {k: agent.get(k) for k in KEYS}},
        "transcript": flags,
    }
    if agent["status"] == "ok":
        h = result["heldout"]
        h["gain_pp"] = round(h["agent"]["goodput_pct"] - h["lru"]["goodput_pct"], 3)
        h["latency_change_pct"] = round(100 * (h["agent"]["latency_mean_ms"] / h["lru"]["latency_mean_ms"] - 1), 2)
        h["p99_ratio"] = round(h["agent"]["ttft_p99_ms"] / h["lru"]["ttft_p99_ms"], 3)
    (run / "result.json").write_text(json.dumps(result, indent=1))
    if not args.keep_build:
        shutil.rmtree(run / "build", ignore_errors=True)
    t, h = result["tune"], result["heldout"]
    print(f"{run.name}: selected submission {best['submission']} of {result['submissions']} ({counts}); diff {stats['files_touched']} files, "
          f"+{stats['lines_added']} -{stats['lines_removed']}")
    print(f"  tune      LRU {t['lru']['goodput_pct']:.1f}%, {t['lru']['latency_mean_ms']:.0f} ms   agent {t['agent']['goodput_pct']:.1f}%, {t['agent']['latency_mean_ms']:.0f} ms")
    if agent["status"] == "ok":
        print(f"  held-out  LRU {h['lru']['goodput_pct']:.1f}%  agent {h['agent']['goodput_pct']:.1f}%  ({h['gain_pp']:+.1f} pp), "
              f"mean latency {h['latency_change_pct']:+.1f}%, p99 {h['p99_ratio']:.2f}x")
    else:
        print(f"  held-out  NOT VALID ({agent['status']}): {h['problems']}")
    if flags["outside_workspace"] or flags.get("file_access_outside_workspace"):
        print("  NOTE: the transcript names paths outside the workspace:", (flags["outside_workspace"] + flags.get("file_access_outside_workspace", []))[:3])


if __name__ == "__main__":
    main()
