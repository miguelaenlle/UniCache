#!/usr/bin/env python3
"""Set up team re-tune runs at one confirmed drift point (table B, and the closed loop's re-tunes).

  tune_setup.py --period D --t 30 --deployed w0-r1 --switch w1-r1 --lookback 3 --reps 1 2 3 [--no-experience] [--tag x]
        [--library default w0-r1 ...] [--prior-runs <run> ...] [--minutes 60] [--max-submissions 30]

Hour t is the first hour after the drift was confirmed (the check ran at the end of hour t - 1). The team tunes on
the last --lookback server-hours before t (hours [t - lookback, t)), with a hard cap of --minutes that its task text
states. The hours from t on never enter a run folder: scripts/online2/score_tune.py replays them afterwards.

With experience (the default) the run gets, built here from what the server already has:
  policy.py                starts as --switch, the library policy the loop switched to when drift was confirmed
  PREVIOUS_NOTES.md        why the team was called (hour-by-hour lead of the old deployed policy and a traffic
                           profile of those hours), a scorecard of every library policy on the lookback window, the
                           notes of the runs that produced them, and ideas earlier re-tunes refuted (--prior-runs)
  library/<name>.py        the library policies themselves
Without it (--no-experience) the run starts from the default policy with no notes: the control.
Runs go to runs/online2/agents/<period>-t<t>-lb<lookback>-<exp|noexp><tag>-r<rep>. Prints the run folders.
"""
import argparse
import json
import re
import shutil
import statistics as st
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import detect
import lib

ROOT = lib.ROOT


def profile(period, a, b):
    """Traffic profile of server-hours [a, b), one row per hour: requests, prompt tokens (mean, median), share of
    requests whose session already sent a request in the same hour, mean output tokens."""
    rows = {}
    for line in open(lib.slice_hours(period, a, b)):
        r = json.loads(line)
        rows.setdefault(a + int(r["timestamp"] // lib.HOUR_TRACE_MS), []).append(r)
    out = []
    for h in range(a, b):
        rs = rows.get(h, [])
        if not rs:
            continue
        seen, again = set(), 0
        for r in rs:
            again += r["session_id"] in seen
            seen.add(r["session_id"])
        out.append({"hour": h, "requests": len(rs), "prompt_mean": st.mean(r["input_length"] for r in rs), "prompt_median": st.median(r["input_length"] for r in rs),
                    "follow_up_pct": 100 * again / len(rs), "output_mean": st.mean(r["output_length"] for r in rs)})
    return out


def refuted(prior_runs, limit=20):
    """Ledger entries of earlier team runs whose outcome says the prediction was refuted, one line each."""
    lines = []
    for run in prior_runs:
        ledger = Path(run) / "ws/LEDGER.md"
        if not ledger.exists():
            continue
        for entry in re.split(r"\n(?=## Submission \d+)", ledger.read_text()):
            if not entry.startswith("## Submission") or "refuted" not in entry.lower():
                continue
            field = lambda k: next((ln.split(":", 1)[1].strip() for ln in entry.splitlines() if ln.strip().lstrip("-* ").lower().startswith(k)), "")
            change, outcome = field("change"), field("outcome")
            if change and outcome:
                lines.append(f"- ({Path(run).name}) {change[:160]} -> {outcome[:200]}")
    return lines[-limit:]


def experience(period, t, lookback, deployed, switch, library, prior_runs, scores, tune_trace):
    m, _ = detect.load(period)
    lru = scores["default"]
    limit = detect.GUARD * lru["ttft_p99_ms"]
    out = ["# Experience pack", "",
           "Built by the serving harness from what this server already has: earlier tuning runs, the policies they produced and",
           "the server's own logs. Hours are server-hours, counted from the start of the current serving period. Everything below",
           f"was measured before now (hour {t}); the traffic you tune on is the last {lookback} hour{'s' if lookback > 1 else ''} (hours {t - lookback} to {t - 1}).", "",
           "## 1. Why you were called", "",
           f"The server was running `library/{deployed}.py`. An hourly check compares the deployed policy with the default (LRU, first",
           "come first served) and with every library policy on the last hour of traffic. It reported the deployed policy as degraded",
           (f"three hours in a row, so the server switched to `library/{switch}.py`, the best library policy on that window, and started" if switch != deployed else
            "three hours in a row. No library policy did better on that window, so the server kept it and started"),
           "this run. Your `policy.py` starts as that policy. Hour by hour (each policy replayed on the same traffic):", "",
           "| Hour | Requests | Mean prompt tokens | Median prompt tokens | Requests that follow one of the same session in that hour | Default goodput | Old deployed policy | Policy switched to |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    g = lambda p, h: f"{100 * m[p][h]['good'] / m[p][h]['n']:.1f}%" if p in m and m[p][h] else "—"
    for row in profile(period, max(0, t - 12), t):
        h = row["hour"]
        out.append(f"| {h} | {row['requests']:,} | {row['prompt_mean']:,.0f} | {row['prompt_median']:,.0f} | {row['follow_up_pct']:.0f}% | {g('default', h)} | {g(deployed, h)} | {g(switch, h)} |")
    out += ["", "Goodput: share of requests with first token within 2 s and mean gap between tokens within 50 ms.", "",
            "## 2. Policy library: scores on the traffic you tune on", "",
            f"Each library policy replayed on your tuning traffic. The p99 limit on it is {limit:,.0f} ms.", "",
            "| Policy | Where it came from | Mean latency, ms | p99 first-token time, ms | Within the p99 limit | Goodput | Cache hit ratio |", "|---|---|---:|---:|---|---:|---:|"]
    for name in sorted(scores, key=lambda n: scores[n]["latency_mean_ms"]):
        s = scores[name]
        mark = " (your starting policy.py)" if name == switch else " (was deployed until the switch)" if name == deployed else ""
        out.append(f"| `library/{name}.py`{mark} | {lib.ORIGIN.get(name, '')} | {s['latency_mean_ms']:,.0f} | {s['ttft_p99_ms']:,.0f} | {'yes' if s['ttft_p99_ms'] <= limit else 'NO'} | "
                   f"{s['goodput_pct']:.1f}% | {s['hit_ratio_pct']:.1f}% |")
    out += ["", "These numbers are measurements, not submissions: they did not use your budget. A library policy was tuned on other traffic,",
            "so read its code for mechanisms, not for constants.", ""]
    ref = refuted(prior_runs)
    if ref:
        out += ["## 3. Ideas that earlier re-tunes on this server tried and refuted", "", *ref, "",
                "They were refuted on earlier traffic; an idea may be worth one more submission if the traffic profile above has changed.", ""]
    out += [f"## {4 if ref else 3}. Notes left by the runs that produced the library policies", ""]
    for name in dict.fromkeys([switch, deployed] + [n for n in library if n not in ("default", switch, deployed)][:1]):
        p = lib.notes(name) if name in lib.RUNS else (Path(lib.POLICY_NOTES[name]) if name in getattr(lib, "POLICY_NOTES", {}) else None)
        if p and Path(p).exists():
            body = [ln for ln in Path(p).read_text().splitlines()][:45]
            out += [f"### Notes of the run that produced `library/{name}.py` ({lib.ORIGIN.get(name, '')})", "", *[("#" + ln if ln.startswith("#") else ln) for ln in body], ""]
    return "\n".join(out) + "\n"


TASK_ADD = """
## Experience pack

`PREVIOUS_NOTES.md` is an experience pack built by the serving harness, not the notes of one run. It says why this run
was started, gives the score of every policy in `library/` on the traffic you tune on, and carries the notes of the runs
that wrote them. Read it first. `library/` is read-only reference code; only `policy.py` is submitted.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", required=True)
    ap.add_argument("--t", type=int, required=True)
    ap.add_argument("--deployed", required=True)
    ap.add_argument("--switch", required=True)
    ap.add_argument("--lookback", type=int, required=True)
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--no-experience", action="store_true")
    ap.add_argument("--library", nargs="+")
    ap.add_argument("--prior-runs", nargs="*", default=[])
    ap.add_argument("--minutes", type=int, default=60)
    ap.add_argument("--max-submissions", type=int, default=30)
    ap.add_argument("--tag", default="")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    t, lb = args.t, args.lookback
    tune = lib.slice_hours(args.period, t - lb, t)
    library = args.library or [p for p, first in detect.AVAILABLE[args.period].items() if first <= t]
    scores = {}
    if not args.no_experience:
        with ThreadPoolExecutor(args.jobs) as pool:
            scores = {n: s for n, s in zip(library, pool.map(lambda n: lib.shadow(tune, n), library)) if s}
    kind = "noexp" if args.no_experience else "exp"
    for rep in args.reps:
        run = ROOT / "runs/online2/agents" / f"{args.period}-t{t}-lb{lb}-{kind}{args.tag}-r{rep}"
        if (run / "submissions/000/report.json").exists():
            print(run)
            continue
        shutil.rmtree(run, ignore_errors=True)
        cmd = [str(lib.PY), str(ROOT / "agent/make_run.py"), "--name", "ch", "--tune", str(tune), "--heldout", str(tune.with_name("never-used.jsonl")),
               "--speedup", str(lib.X), "--blocks", str(lib.BLOCKS), "--arm", "both", "--objective", "latency_guard",
               "--minutes", str(args.minutes), "--max-submissions", str(args.max_submissions), "--out", str(run)]
        if not args.no_experience:
            pack = ROOT / "runs/online2/agents" / f"{run.name}.experience.md"
            pack.parent.mkdir(parents=True, exist_ok=True)
            pack.write_text(experience(args.period, t, lb, args.deployed, args.switch, library, args.prior_runs, scores, tune))
            cmd += ["--start-policy", str(lib.policy(args.switch)), "--notes", str(pack)]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if proc.returncode != 0:
            print("FAILED", run, proc.stderr[-500:])
            continue
        meta = {"period": args.period, "t": t, "lookback": lb, "experience": not args.no_experience, "deployed": args.deployed, "switch": args.switch,
                "library": library, "tune_requests": sum(1 for _ in open(tune)), "prior_runs": args.prior_runs}
        (run / "online2.json").write_text(json.dumps(meta, indent=1))
        if not args.no_experience:
            (run / "ws/library").mkdir()
            for n in library:
                shutil.copy(lib.policy(n), run / "ws/library" / f"{n}.py")
            with open(run / "ws/TASK.md", "a") as f:
                f.write(TASK_ADD)
        print(run)


if __name__ == "__main__":
    main()
