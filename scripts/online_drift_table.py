#!/usr/bin/env python3
"""Online serving with a drift check, a deploy gate and memory: whole-week scores (runs from scripts/online_drift.py).

  online_drift_table.py --speedup 8.0 [--reps 1 2 3] [--out results/online-drift.md] [--jobs 6]    (run from scripts/)

Each week is replayed on its own, from an empty cache, with the policy the loop had in force that week (the
decision at the end of week k serves week k+1; week 0 runs the default). Arms:
  default            LRU, first come first served, every week
  static             the first policy the loop deployed, kept from then on (no drift check)
  drift loop         what the loop deployed
  every week         one agent re-tunes every week from the default (results/online-chutes.md), for the cost comparison
Weeks a repeat's log has not reached yet are left out of that repeat; totals use the weeks every repeat covers.
"""
import argparse
import json
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import online_drift as od
import online_weeks_table as ow

ROOT = ow.ROOT
WEEKS = ow.WEEKS


def name(policy):
    return "default" if policy is None else Path(policy).parents[2].name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speedup", type=float, required=True)
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=Path, default=ROOT / "results/online-drift.md")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    x = args.speedup
    logs = {}
    for rep in args.reps:
        p = ROOT / "runs/online-drift" / f"r{rep}{args.tag}" / "log.jsonl"
        if p.exists():
            logs[rep] = [json.loads(line) for line in open(p)]
    plan = {"static": {}, "drift": {}, "weekly": {}}
    for rep, log in logs.items():
        serves = {e["week"] + 1: e["serves_next_week"] for e in log}  # week -> policy path or None
        first_week = next((w for w in sorted(serves) if serves[w] is not None), None)
        plan["drift"][rep] = serves
        plan["static"][rep] = {w: (serves[first_week] if first_week is not None and w >= first_week else None) for w in serves}
        weekly = {}
        for w in serves:
            run = ow.run_of("retune", w, rep)
            if (run / "result.json").exists():
                weekly[w] = ow.selected(run)
        plan["weekly"][rep] = weekly
    jobs = [("default", w, x, None) for w in WEEKS]
    for reps in plan.values():
        for weeks in reps.values():
            jobs += [(f"run-{name(p)}", w, x, str(p)) for w, p in weeks.items() if p is not None]
    jobs = list(dict.fromkeys(jobs))
    with ThreadPoolExecutor(args.jobs) as pool:
        done = dict(zip([(j[0], j[1]) for j in jobs], pool.map(ow.week_replay, jobs)))
    default = {w: done[("default", w)] for w in WEEKS if done.get(("default", w))}
    arms = {arm: {rep: {w: (default.get(w) if p is None else done.get((f"run-{name(p)}", w))) for w, p in weeks.items()}
                  for rep, weeks in reps.items()} for arm, reps in plan.items()}
    arms = {arm: {rep: {w: s for w, s in weeks.items() if s} for rep, weeks in reps.items()} for arm, reps in arms.items()}
    common = [w for w in WEEKS if w in default and logs and all(w in weeks for arm in ("static", "drift") for weeks in arms[arm].values())]
    f = lambda xs, unit, d=1, plus=False: "—" if not xs else (f"{st.mean(xs):{'+' if plus else ''}.{d}f} ± {st.stdev(xs):.{d}f}{unit}" if len(xs) > 1 else f"{xs[0]:{'+' if plus else ''}.{d}f}{unit}")
    labels = {"static": "Static: the loop's first deployed policy, kept", "drift": "Drift loop: check, gate, memory (team re-tunes on a trigger)",
              "weekly": "Re-tuned every week by one agent, from the default, no gate"}
    def first_runs(rep):  # agent runs up to and including the first accepted one
        n = 0
        for e in logs[rep]:
            n += bool(e["agent_run"])
            if "accepted" in e["action"]:
                return n
        return n
    runs = {"static": first_runs,
            "drift": lambda rep: sum(1 for e in logs[rep] if e["agent_run"] and e["week"] + 1 <= common[-1]),
            "weekly": lambda rep: len(common)}
    lines = [f"# Online serving with a drift check, a deploy gate and memory: whole Chutes trace (simulator), {x}x, 13,000 blocks", "",
             "131 days of real chat traffic in 19 weekly windows; one arrival-rate multiplier throughout. Week 0 runs the default",
             "(LRU, first come first served). At the end of each week the loop replays that week's slice (its busiest 3,000",
             "consecutive requests before day 6) under the default and under the deployed policy, and then:",
             f"falls back to the default if the deployed policy is at least {od.HARM_PP:.0f} pp of goodput below it or its p99 first-token",
             f"time is over {od.GUARD:.2f}x the default's; looks for a better policy if the deployed one leads the default by less than",
             f"{od.LEAD_PP:.0f} pp while the default is under {od.HEADROOM:.0f}% goodput; otherwise keeps it without an agent run. Looking for a better policy:",
             "first every policy deployed earlier is tried on the last 1,000 requests of the slice (memory); if none passes the",
             "gate, the team (researcher, supervisor, ablator; eviction and scheduling; mean latency with the p99 limit; 30",
             "minutes) tunes on the first 2,000 requests, starting from the deployed policy and the notes of the last run. The",
             f"gate, on the last 1,000 requests, which the tuner never saw: p99 at most {od.GUARD:.2f}x the default's, and goodput at least",
             f"{od.GATE_PP} pp higher than the current policy's or mean latency at least {100 * od.GATE_LAT:.0f}% lower with goodput not more than {od.GATE_PP} pp lower.",
             "All thresholds were fixed before the first run. Each week is scored on all of its requests, replayed on its own from",
             "an empty cache. Mean ± sample SD over repeats; totals weighted by requests.", ""]
    if not common:
        lines.append("No week is covered by every repeat yet.")
        args.out.write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    base = ow.total({w: default[w] for w in common})
    lines += [f"Weeks in the totals: {common[0]} to {common[-1]} ({len(common)} weeks, {base['requests']:,} requests); n = {len(logs)} repeats of the loop.", "",
              "| Arm | n | Agent runs | Goodput | Gain over default | Mean latency | Change | Weeks better than default by 1 pp or more | Weeks worse by 1 pp or more | Weeks with p99 first-token time over 1.10x the default's |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
              f"| Default throughout (LRU, first come first served) | 1 | 0 | {base['goodput']:.1f}% | | {base['latency'] / 1000:.1f} s | | | | |"]
    for arm in ("static", "drift", "weekly"):
        reps = {rep: weeks for rep, weeks in arms[arm].items() if all(w in weeks for w in common)}
        if not reps:
            continue
        tots = [ow.total({w: weeks[w] for w in common}) for weeks in reps.values()]
        cnt = lambda test: [sum(test(weeks[w], default[w]) for w in common) for weeks in reps.values()]
        lines.append(f"| {labels[arm]} | {len(reps)} | {f([runs[arm](rep) for rep in reps], '', 1)} | {f([t['goodput'] for t in tots], '%')} | "
                     f"{f([t['goodput'] - base['goodput'] for t in tots], ' pp', 1, True)} | {f([t['latency'] / 1000 for t in tots], ' s')} | "
                     f"{f([100 * (t['latency'] / base['latency'] - 1) for t in tots], '%', 0, True)} | "
                     f"{f(cnt(lambda s, d: s['goodput_pct'] - d['goodput_pct'] >= 1), '', 1)} | {f(cnt(lambda s, d: s['goodput_pct'] - d['goodput_pct'] <= -1), '', 1)} | "
                     f"{f(cnt(lambda s, d: s['ttft_p99_ms'] > 1.10 * d['ttft_p99_ms']), '', 1)} |")
    head = ["| | " + " | ".join(f"W{w}" for w in WEEKS) + " |", "|---|" + "---:|" * len(WEEKS)]
    lines += ["", "## By week: goodput gain over the default, pp (mean over repeats)", "", *head,
              "| Requests | " + " | ".join(f"{default[w]['requests']:,}" if w in default else "" for w in WEEKS) + " |",
              "| Default goodput, % | " + " | ".join(f"{default[w]['goodput_pct']:.1f}" if w in default else "" for w in WEEKS) + " |"]
    for arm in ("static", "drift", "weekly"):
        cells = []
        for w in WEEKS:
            xs = [weeks[w]["goodput_pct"] - default[w]["goodput_pct"] for weeks in arms[arm].values() if w in weeks and w in default]
            cells.append(f"{st.mean(xs):+.1f}" if xs else "")
        lines.append(f"| {labels[arm]} | " + " | ".join(cells) + " |")
    lines += ["", "## By week: p99 first-token time against the default's (mean over repeats)", "", *head]
    for arm in ("static", "drift", "weekly"):
        cells = []
        for w in WEEKS:
            xs = [weeks[w]["ttft_p99_ms"] / default[w]["ttft_p99_ms"] for weeks in arms[arm].values() if w in weeks and w in default]
            cells.append(f"{st.mean(xs):.2f}" if xs else "")
        lines.append(f"| {labels[arm]} | " + " | ".join(cells) + " |")
    short = {"keep": "keep", "fall back": "FALL BACK", "reuse": "reuse", "re-tune, accepted": "tune: accepted", "re-tune, rejected": "tune: rejected", "re-tune, no result": "tune: NO RESULT", "fall back, re-tune, no result": "FALL BACK, tune: NO RESULT",
             "fall back, reuse": "FALL BACK, reuse", "fall back, re-tune, accepted": "FALL BACK, tune: accepted", "fall back, re-tune, rejected": "FALL BACK, tune: rejected"}
    lines += ["", "## What the loop did at the end of each week", "",
              "\"keep\": no agent run. \"tune: rejected\": the team ran and its policy did not pass the gate, so the current policy stayed.", "",
              "| Repeat | " + " | ".join(f"W{w}" for w in range(0, 18)) + " | Agent runs | Accepted | Reused from memory | Fall-backs |", "|---|" + "---|" * 18 + "---:|---:|---:|---:|"]
    for rep, log in logs.items():
        acts = {e["week"]: e["action"] for e in log}
        lines.append(f"| r{rep} | " + " | ".join(short.get(acts.get(w, ""), acts.get(w, "")) for w in range(0, 18)) + f" | {sum(1 for e in log if e['agent_run'])} | "
                     f"{sum('accepted' in e['action'] for e in log)} | {sum('reuse' in e['action'] for e in log)} | {sum('fall back' in e['action'] for e in log)} |")
    lines += ["", "## Every decision", "",
              "| Repeat | Week | Default goodput on the slice | Deployed policy's lead | Decision | Gate part: default | Gate part: current | Gate part: candidate | Serves the next week |",
              "|---|---:|---:|---:|---|---|---|---|---|"]
    g = lambda m: "" if not m else f"{m['goodput_pct']:.1f}%, {m['latency_mean_ms'] / 1000:.1f} s, p99 {m['ttft_p99_ms'] / 1000:.1f} s"
    for rep, log in logs.items():
        for e in log:
            lines.append(f"| r{rep} | {e['week']} | {e['slice_default']['goodput_pct']:.1f}% | {e['lead_pp']:+.1f} pp | {e['action']}{' (' + e['harm'] + ')' if e.get('harm') else ''} | "
                         f"{g(e.get('gate_default'))} | {g(e.get('gate_current'))} | {g(e.get('gate_candidate'))} | {name(e['serves_next_week'])} |")
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:lines.index("## Every decision")]))


if __name__ == "__main__":
    main()
