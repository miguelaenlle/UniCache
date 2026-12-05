#!/usr/bin/env python3
"""Online serving on the whole Chutes trace, weekly (runs from scripts/online_weeks.sh).

  online_weeks_table.py [--reps 1 2 3] [--out results/online-chutes.md] [--jobs 6]     (run from scripts/)

Each week is replayed on its own, from an empty cache, with the policy in force that week. Week 0 always runs
the default. Arms: default throughout; tuned once (the week-0 policy kept for weeks 1 to 18); re-tuned every
week from the default; re-tuned every week starting from the previous policy and notes. A week whose run kept the
default is served by the default.
"""
import argparse
import json
import statistics as st
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
RUNS = ROOT / "runs/online-agents"
WEEKS = list(range(1, 19))
KEYS = ("requests", "goodput_pct", "latency_mean_ms", "ttft_p99_ms")


def summary(path):
    p = Path(path) / "summary.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    return {k: s[k] for k in KEYS}


def run_of(mode, week, rep):
    """The run whose policy serves `week` (tuned on week - 1). Experience chains start from the retune w0 run."""
    i = week - 1
    return RUNS / f"chw-{'retune' if mode == 'retune' or i == 0 else mode}-w{i}-r{rep}"


def selected(run):
    """-> path of the run's selected policy, or None if the run kept the default (or has no result)."""
    if not (run / "result.json").exists():
        return None
    res = json.loads((run / "result.json").read_text())
    if res.get("policy_check") != "ok" or res["selected_submission"] == 0:
        return None
    return str(run / "submissions" / f"{res['selected_submission']:03d}" / "policy.py")


def week_replay(job):
    """One whole week under one policy (None: the default, on the engine's own LRU, which the LRU hook reproduces exactly)."""
    name, week, x, policy = job
    out = ROOT / "runs/online/weeks" / f"{name}-w{week}"
    if not (out / "summary.json").exists():
        flags = ["--policy", "native"] if policy is None else ["--policy", policy, "--joint"]
        subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(ROOT / f"traces/online/chw-w{week}.jsonl"), "--blocks", "12999",
                        "--speedup", str(x), "--timing-model", str(ROOT / "models/gh200-qwen3-32b-fp8-v4.json"), "--out", str(out), *flags],
                       capture_output=True)
    return summary(out)


def total(weeks):
    """Request-weighted totals over the weeks given as {week: summary}."""
    n = sum(w["requests"] for w in weeks.values())
    return {"requests": n, "goodput": sum(w["goodput_pct"] * w["requests"] for w in weeks.values()) / n,
            "latency": sum(w["latency_mean_ms"] * w["requests"] for w in weeks.values()) / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", type=Path, default=ROOT / "results/online-chutes.md")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--speedup", type=float, required=True)
    args = ap.parse_args()
    x = args.speedup
    jobs = [("default", week, x, None) for week in WEEKS]
    plan, missing = {"once": {}, "retune": {}, "experience": {}}, []
    for rep in args.reps:
        first = selected(RUNS / f"chw-retune-w0-r{rep}")
        if (RUNS / f"chw-retune-w0-r{rep}" / "result.json").exists():
            plan["once"][rep] = {week: first for week in WEEKS}
        for mode in ("retune", "experience"):
            weeks = {}
            for week in WEEKS:
                run = run_of(mode, week, rep)
                if not (run / "result.json").exists():
                    missing.append(run.name)
                    continue
                weeks[week] = selected(run)
            plan[mode][rep] = weeks
    for arm, reps in plan.items():
        for rep, weeks in reps.items():
            for week, policy in weeks.items():
                if policy is not None:
                    # the same run serves the same week in more than one arm (week 1 everywhere): replay it once
                    jobs.append((f"run-{Path(policy).parents[2].name}", week, x, policy))
    jobs = list(dict.fromkeys(jobs))
    with ThreadPoolExecutor(args.jobs) as pool:
        done = dict(zip([(j[0], j[1]) for j in jobs], pool.map(week_replay, jobs)))
    default = {week: done[("default", week)] for week in WEEKS if done.get(("default", week))}
    arms = {}
    for arm, reps in plan.items():
        arms[arm] = {}
        for rep, weeks in reps.items():
            got = {}
            for week, policy in weeks.items():
                s = default.get(week) if policy is None else done.get((f"run-{Path(policy).parents[2].name}", week))
                if s:
                    got[week] = s
            arms[arm][rep] = got
    labels = {"once": "Tuned once on week 0, kept for weeks 1 to 18", "retune": "Re-tuned every week, from the default",
              "experience": "Re-tuned every week, from the previous policy and notes"}
    f = lambda xs, unit, d=1, plus=False: "—" if not xs else (f"{st.mean(xs):{'+' if plus else ''}.{d}f} ± {st.stdev(xs):.{d}f}{unit}" if len(xs) > 1 else f"{xs[0]:{'+' if plus else ''}.{d}f}{unit}")
    lines = [f"# Online serving on the whole Chutes trace (simulator), {x}x, 13,000 blocks", "",
             "131 days of real chat traffic in 19 weekly windows; one arrival-rate multiplier for every week, for tuning and for",
             "serving. The policy for week k+1 is tuned by one agent (eviction and scheduling, mean latency with the p99",
             "limit, 20 minutes) on the 3,000 consecutive requests of week k, before its day 6, with the most prompt tokens",
             "per second. It is scored on all of week k+1, replayed on its own from an empty cache.",
             "Totals are over the weeks every repeat of every arm covers, weighted by requests; mean ± sample SD over repeats.",
             "The p99 limit applies on the tuning slice only, relative to the default there. On the slices of weeks 0, 1 and 2",
             "the default is collapsed (p99 first-token time 5,693 s, 502 s and 1,273 s), so the limit constrains nothing for the",
             "policies that serve weeks 1 to 3, the tuned-once policy included; the last column checks the tail on the weeks served.", ""]
    common = [w for w in WEEKS if w in default and all(w in weeks for arm in arms.values() for weeks in arm.values())]
    if not common:
        common = [w for w in WEEKS if w in default]
    base = total({w: default[w] for w in common})
    lines += [f"Weeks in the totals: {common[0]} to {common[-1]} ({len(common)} weeks, {base['requests']:,} requests).", "",
              "| Arm | n | Goodput | Gain over default | Mean latency | Change | Weeks better than default by 1 pp or more | Weeks worse by 1 pp or more | Weeks with p99 first-token time over 1.10x the default's |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
              f"| Default throughout (LRU, first come first served) | 1 | {base['goodput']:.1f}% | | {base['latency'] / 1000:.1f} s | | | | |"]
    for arm in ("once", "retune", "experience"):
        reps = [weeks for weeks in arms[arm].values() if all(w in weeks for w in common)]
        tots = [total({w: weeks[w] for w in common}) for weeks in reps]
        better = [sum(weeks[w]["goodput_pct"] - default[w]["goodput_pct"] >= 1 for w in common) for weeks in reps]
        worse = [sum(weeks[w]["goodput_pct"] - default[w]["goodput_pct"] <= -1 for w in common) for weeks in reps]
        tail = [sum(weeks[w]["ttft_p99_ms"] > 1.10 * default[w]["ttft_p99_ms"] for w in common) for weeks in reps]
        lines.append(f"| {labels[arm]} | {len(reps)} | {f([t['goodput'] for t in tots], '%')} | {f([t['goodput'] - base['goodput'] for t in tots], ' pp', 1, True)} | "
                     f"{f([t['latency'] / 1000 for t in tots], ' s')} | {f([100 * (t['latency'] / base['latency'] - 1) for t in tots], '%', 0, True)} | "
                     f"{f(better, '', 1)} | {f(worse, '', 1)} | {f(tail, '', 1)} |")
    lines += ["", "## By week: goodput gain over the default, pp (mean over repeats; default goodput and requests in the first rows)", "",
              "| | " + " | ".join(f"W{w}" for w in WEEKS) + " |", "|---|" + "---:|" * len(WEEKS),
              "| Requests | " + " | ".join(f"{default[w]['requests']:,}" if w in default else "" for w in WEEKS) + " |",
              "| Default goodput, % | " + " | ".join(f"{default[w]['goodput_pct']:.1f}" if w in default else "" for w in WEEKS) + " |"]
    for arm in ("once", "retune", "experience"):
        cells = []
        for w in WEEKS:
            xs = [weeks[w]["goodput_pct"] - default[w]["goodput_pct"] for weeks in arms[arm].values() if w in weeks and w in default]
            cells.append(f"{st.mean(xs):+.1f}" if xs else "")
        lines.append(f"| {labels[arm]} | " + " | ".join(cells) + " |")
    lines += ["", "## By week: mean latency change against the default, % (mean over repeats)", "",
              "| | " + " | ".join(f"W{w}" for w in WEEKS) + " |", "|---|" + "---:|" * len(WEEKS)]
    for arm in ("once", "retune", "experience"):
        cells = []
        for w in WEEKS:
            xs = [100 * (weeks[w]["latency_mean_ms"] / default[w]["latency_mean_ms"] - 1) for weeks in arms[arm].values() if w in weeks and w in default]
            cells.append(f"{st.mean(xs):+.0f}" if xs else "")
        lines.append(f"| {labels[arm]} | " + " | ".join(cells) + " |")
    if missing:
        lines += ["", f"Runs not finished when this table was built: {len(set(missing))}."]
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
