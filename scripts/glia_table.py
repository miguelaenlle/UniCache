#!/usr/bin/env python3
"""Single agent against the Glia-style team (researcher, supervisor, ablator) at an equal budget.

  glia_table.py [--out results/multi-agent.md] [--jobs 5]      (run from scripts/)

Cell: both eviction and scheduling, mean latency with the p99 limit, 30 submissions and 60 minutes in total.
Arms: single agent (runs/arms/<trace>-both-latency_guard-r<k>); team (runs/glia/<trace>-both-latency_guard-glia-r<k>,
agent/run_glia.sh), scored with its final policy (the ablator's) and with its best submission before ablation;
multi-context (three single agents with 10 submissions each, best by tune score: computed from the first 10
submissions of the three single-agent runs, so it has n = 1). Held-out, same loads as scripts/summary_table.py.
"""
import argparse
import json
import re
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import arms_table as at
import summary_table as su

ROOT = at.ROOT
sys.path.insert(0, str(ROOT / "agent"))
from submit import policy_flags, ranker  # noqa: E402

FAMS = [f for f, _ in su.MAIN]  # all nine traces; the role ablations exist on T#2, T#3, Bailian coder and Mooncake only
LOAD = dict(su.MAIN)


def code_lines(path):
    """Lines of code without comments, blank lines and docstrings."""
    import ast
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return sum(1 for line in ast.unparse(tree).splitlines() if line.strip())


def ledger_stats(ws):
    p = ws / "LEDGER.md"
    if not p.exists():
        return None
    entries = re.split(r"(?im)^## submission \d+\s*$", p.read_text())[1:]
    out = {"entries": len(entries), "confirmed": 0, "refuted": 0, "unclear": 0, "no outcome": 0}
    for e in entries:
        m = re.search(r"(?is)outcome\s*:?(.*)", e)
        text = m.group(1).lower() if m else ""
        if not text.strip():
            out["no outcome"] += 1
        elif "refuted" in text and "confirmed" not in text.split("refuted")[0][-40:]:
            out["refuted"] += 1
        elif "confirmed" in text:
            out["confirmed"] += 1
        else:
            out["unclear"] += 1
    return out


def explain_stats(ws):
    p = ws / "EXPLAIN.md"
    if not p.exists():
        return None
    rows = [r.lower() for r in p.read_text().splitlines() if r.strip().startswith("|") and "---" not in r]
    return {"kept": sum("kept" in r for r in rows), "removed": sum("removed" in r for r in rows)}


def ms(xs, unit=" pp", plus=True, d=1):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    f = f"+.{d}f" if plus else f".{d}f"
    return f"{st.mean(xs):{f}} ± {st.stdev(xs):.{d}f}{unit}" if len(xs) > 1 else f"{xs[0]:{f}}{unit}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/multi-agent.md")
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()
    ev = ROOT / "runs/glia-eval"
    jobs, meta, info = [], [], {}
    for fam in FAMS:
        trace, blocks, _, _ = at.EVAL[fam]
        x = LOAD[fam]
        jobs.append((ROOT / "runs/arms-eval" / f"{fam}-x{x}-lru", trace, blocks, x, ["--policy", "lru"]))
        meta.append((fam, "lru", 0))
        singles = []
        for rep in range(1, 7):
            run = ROOT / "runs/arms" / f"{fam}-both-latency_guard-r{rep}"
            if (run / "result.json").exists():
                res = json.loads((run / "result.json").read_text())
                pol = run / "submissions" / f"{res['selected_submission']:03d}" / "policy.py"
                jobs.append((ROOT / "runs/arms-eval" / f"{run.name}-x{x}", trace, blocks, x, policy_flags("both", pol)))
                meta.append((fam, "single", rep))
                info[(fam, "single", rep)] = {"lines": code_lines(pol), "subs": res["submissions"]}
                reports = [json.loads(p.read_text()) for p in sorted((run / "submissions").glob("*/report.json"))][:11]
                ok = [r for r in reports if r["status"] == "ok"]
                best = max(ok, key=ranker("latency_guard", reports[0]))
                within = best["ttft_p99_ms"] <= 1.10 * reports[0]["ttft_p99_ms"]
                if rep <= 3:  # multi-context is built from the first three runs only
                    singles.append((within, -best["latency_mean_ms"] / reports[0]["latency_mean_ms"], run, best["submission"]))
            if rep > 3:
                continue
            for tag, arm in (("", "team"), ("-nosup", "nosup"), ("-noabl", "noabl")):
                team = ROOT / "runs/glia" / f"{fam}-both-latency_guard-glia{tag}-r{rep}"
                if not (team / "result.json").exists():
                    continue
                res = json.loads((team / "result.json").read_text())
                cfg = json.loads((team / "run.json").read_text())
                if arm == "noabl" and res["selected_submission"] > (cfg.get("research_submissions") or 10 ** 9):
                    # Two of these runs still got an ablator call on a last unused submission (a bug in the
                    # first version of agent/run_glia.sh). The arm is scored on its best research submission.
                    res["selected_submission"] = cfg["best_before_ablation"]
                    res["best_submission"] = cfg["best_before_ablation"]
                    res["ablator_ran_by_mistake"] = True
                pol = team / "submissions" / f"{res['selected_submission']:03d}" / "policy.py"
                jobs.append((ev / f"{team.name}-final{'-research' if res.get('ablator_ran_by_mistake') else ''}-x{x}", trace, blocks, x, policy_flags("both", pol)))
                meta.append((fam, arm, rep))
                b = res.get("best_submission")
                bpol = team / "submissions" / f"{(b if b is not None else res['selected_submission']):03d}" / "policy.py"
                if arm == "team":
                    jobs.append((ev / f"{team.name}-best-x{x}", trace, blocks, x, policy_flags("both", bpol)))
                    meta.append((fam, "team-best", rep))
                info[(fam, arm, rep)] = {"lines": code_lines(pol), "lines_best": code_lines(bpol), "subs": res["submissions"],
                                            "research": res.get("research_submissions"), "simplified": b is not None and b != res["selected_submission"],
                                            "ledger": ledger_stats(team / "ws"), "explain": explain_stats(team / "ws")}
        if len(singles) == 3:  # multi-context: best of three 10-submission runs by tune score
            _, _, run, sub = max(singles)
            pol = run / "submissions" / f"{sub:03d}" / "policy.py"
            jobs.append((ev / f"{fam}-multicontext-x{x}", trace, blocks, x, policy_flags("both", pol)))
            meta.append((fam, "multi-context", 0))
            info[(fam, "multi-context", 0)] = {"lines": code_lines(pol), "from": f"{run.name} submission {sub}"}
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(at.replay, jobs))
    cell = {}
    for (fam, arm, rep), m in zip(meta, results):
        if m is not None:
            cell.setdefault((fam, arm), {})[rep] = m
    lines = ["# Single agent against a Glia-style team at an equal budget (simulator, held-out)", "",
             "Cell: eviction and scheduling, mean latency with the p99 limit, 30 submissions and 60 minutes in total per run.",
             "Team: a researcher (blocks of 6 submissions, one ledger entry before each), a supervisor (questions after each",
             "block, reads no code, proposes no ideas) and an ablator (last 6 submissions: removes mechanisms that do not pay,",
             "writes EXPLAIN.md). The team's policy is the ablator's last submission within 1% of the best mean latency and",
             "inside the p99 limit, else the best. Multi-context: three single agents with 10 submissions each, best by tune",
             "score (from the first 10 submissions of single-agent runs r1 to r3, so one value per trace). Mean ± sample SD over runs.", "",
             "| Trace, load | Arm | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Sessions 2x slower | Policy, lines of code |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    names = {"single": "Single agent", "team": "Team, final policy (after ablation)", "team-best": "Team, best submission before ablation",
             "nosup": "Team without the supervisor (researcher with ledger, ablator)",
             "noabl": "Team without the ablator (researcher with ledger, supervisor; 30 submissions of research)",
             "multi-context": "Multi-context, 3 x 10 submissions"}
    for fam in FAMS:
        lru = cell.get((fam, "lru"), {}).get(0)
        if lru is None:
            continue
        for arm in ("single", "team", "team-best", "nosup", "noabl", "multi-context"):
            reps = cell.get((fam, arm), {})
            if not reps:
                continue
            ms_ = list(reps.values())
            slow = []
            for m in ms_:
                a, b = m["sess"]["server"], lru["sess"]["server"]
                slow.append(100 * sum(u >= 2 * v and u - v >= 2000 for u, v in zip(a, b)) / len(a))
            key = "lines_best" if arm == "team-best" else "lines"
            loc = [info[(fam, "team" if arm == "team-best" else arm, r)][key] for r in reps]
            lines.append(f"| {su.SHORT[fam]}, {LOAD[fam]}x | {names[arm]} | {len(ms_)} | {ms([m['goodput'] - lru['goodput'] for m in ms_])} | "
                         f"{ms([100 * (m['e2e'] / lru['e2e'] - 1) for m in ms_], '%', True, 0)} | {ms([m['p99'] / lru['p99'] for m in ms_], 'x', False, 2)} | "
                         f"{ms(slow, '%', False, 1)} | {ms(loc, '', False, 0)} |")
    lines += ["", "## What the team's files show", "",
              "| Trace | Variant | Run | Submissions (research + ablation) | Ledger entries | Predictions confirmed / refuted / unclear / no outcome | Mechanisms kept / removed by the ablator | Final policy differs from best | Lines of code, best -> final |",
              "|---|---|---|---:|---:|---:|---:|---|---:|"]
    for fam in FAMS:
      for arm, vname in (("team", "full team"), ("nosup", "no supervisor"), ("noabl", "no ablator")):
        for rep in (1, 2, 3):
            i = info.get((fam, arm, rep))
            if not i:
                continue
            led, ex = i["ledger"] or {}, i["explain"] or {}
            lines.append(f"| {su.SHORT[fam]} | {vname} | r{rep} | {i['research']} + {i['subs'] - (i['research'] or 0)} | {led.get('entries', '—')} | "
                         f"{led.get('confirmed', '—')} / {led.get('refuted', '—')} / {led.get('unclear', '—')} / {led.get('no outcome', '—')} | "
                         f"{ex.get('kept', '—')} / {ex.get('removed', '—')} | {'yes' if i['simplified'] else 'no'} | {i['lines_best']} -> {i['lines']} |")
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
