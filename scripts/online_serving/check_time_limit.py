"""Check that a time-limited agent run obeyed its limit, and report what it achieved.

Usage: python scripts/online_serving/check_time_limit.py <agent run dir> [...]

Per run it prints the timeline of submissions on the agent's clock and these checks:
  multiplier   both windows were replayed with the same request-rate multiplier
  aware        the limit is in the agent's prompt, and the agent's own messages mention it
  no late      no submission started after the limit
  in tolerance every counted submission finished by limit + tolerance
  agent ended  the agent's last output is no later than limit + tolerance
  selection    the kept policy is the best completed tune submission
"""
import json, os, re, sys
from pathlib import Path
import yaml


def check(run):
    run = Path(run)
    tl = json.loads((run / "time_limit.json").read_text())
    t0, limit, tol = tl["agent_started_unix"], tl["time_limit_min"], tl["tolerance_min"]
    ctx = json.loads((run / "sandbox/run_context.json").read_text())
    base = json.loads((run / "baseline-results.json").read_text())["LRU"]
    rows = [json.loads(x) for x in (run / "submissions.jsonl").read_text().splitlines()]
    mins = lambda p: (os.path.getmtime(p) - t0) / 60
    print(f"\n== {run.name}: limit {limit:g} min + {tol:g} min tolerance; multiplier x{ctx['load']:g}; "
          f"tune {ctx['tune_requests']} requests")
    lt, le = base["tune"]["ttft_mean_s"], base["eval"]["ttft_mean_s"]
    print(f"   LRU mean QTTFT: tune window {lt:.3f} s, deploy window {le:.3f} s")
    started, finished = {}, {}
    for r in rows[1:]:
        n = r["submission"]
        sub = run / f"internal/submission-{n:04d}"
        started[n], finished[n] = mins(sub / "policy.py"), mins(run / f"sandbox/feedback/submission-{n:04d}.json")
        res = f"{100 * (r['tune']['ttft_mean_s'] / lt - 1):+.1f}% vs LRU" if r["status"] == "ok" else r["status"]
        print(f"   submission {n}: sent at {started[n]:5.1f} min, scored at {finished[n]:5.1f} min, tune {res}")
    ok = [r for r in rows if r["status"] == "ok"]
    best = min(ok, key=lambda r: (r["tune"]["ttft_mean_s"], r["submission"]))
    sel = json.loads((run / "selection.json").read_text())["submission"]
    stop = json.loads((run / "stop.json").read_text())["reason"]
    log = (run / "claude.log").read_text() if (run / "claude.log").exists() else ""
    said = []
    for line in log.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "assistant":
            for item in e.get("message", {}).get("content", []):
                if item.get("type") == "text" and re.search(r"time limit|minutes? (left|remain)|time left|wall-clock|deadline", item["text"], re.I):
                    said.append(item["text"].strip().replace("\n", " ")[:160])
    spans = {}
    for split in ("tune", "eval"):
        cfg = yaml.safe_load((run / f"internal/splits/{split}.yaml").read_text()) if (run / f"internal/splits/{split}.yaml").exists() else None
        man = json.loads((run / "run.json").read_text())["trace"][f"{'tune' if split == 'tune' else 'deploy'}_window"]
        raw = man["window_s"][1] - man["window_s"][0]
        last = max(max(t["frozen_arrivals"].values()) for t in cfg["tasks"]) if cfg else raw
        spans[split] = (raw, last)
    agent_end = mins(run / "claude.log") if log else float("nan")
    checks = [
        ("multiplier", all(last <= raw / ctx["load"] * 1.001 and last > 0.8 * raw / ctx["load"] for raw, last in spans.values()),
         "; ".join(f"{k}: {raw / 3600:g} h of trace replayed in {last / 60:.1f} min" for k, (raw, last) in spans.items())),
        ("aware", "hard time limit" in (run / "sandbox/prompt.md").read_text() and bool(said),
         f"{len(said)} agent messages mention the limit" + (f'; first: "{said[0]}"' if said else "")),
        ("no late", all(t <= limit for t in started.values()), f"last submission sent at {max(started.values(), default=0):.1f} min"),
        ("in tolerance", all(finished[r["submission"]] <= limit + tol for r in rows[1:] if r["status"] == "ok"),
         f"last counted submission scored at {max((finished[r['submission']] for r in rows[1:] if r['status'] == 'ok'), default=0):.1f} min"),
        ("agent ended", agent_end <= limit + tol, f"agent's last output at {agent_end:.1f} min; stop reason: {stop[:70]}"),
        ("selection", sel == best["submission"], f"kept submission {sel}; best completed tune is submission {best['submission']}"),
    ]
    for name, passed, detail in checks:
        print(f"   [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    kept = next(r for r in rows if r["submission"] == sel)
    line = f"   RESULT: tune {100 * (kept['tune']['ttft_mean_s'] / lt - 1):+.1f}% vs LRU"
    if "eval" in kept:
        line += (f"; deploy window {kept['eval']['ttft_mean_s']:.3f} s vs LRU {le:.3f} s = {100 * (kept['eval']['ttft_mean_s'] / le - 1):+.1f}%"
                 f" (hit ratio {100 * kept['eval']['token_weighted_hit_ratio']:.1f}% vs {100 * base['eval']['token_weighted_hit_ratio']:.1f}%)")
    print(line + f"; {len(rows) - 1} submissions, {len(rows) - len(ok)} failed")


for d in sys.argv[1:]:
    check(d)
