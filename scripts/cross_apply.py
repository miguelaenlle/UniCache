#!/usr/bin/env python3
"""Does a policy found on one trace work on the others without re-tuning?

  cross_apply.py [--runs fi-both-latency_guard-r6 t1-both-latency_guard-r4] [--out results/hold-back.md] [--jobs 3]

Takes the selected policy of each named agent run (runs/arms/<run>) and replays it unchanged on every trace's
held-out window at the loads of scripts/summary_table.py. Compared with LRU and first come, first served, and
with the six agents tuned on that trace (cell: eviction and scheduling, mean latency with the p99 limit).
Also counts, per tuned run, how often its policy held a request back (sched-stats.json of its held-out replay).
"""
import argparse
import json
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import arms_table as at
import summary_table as su

ROOT = at.ROOT
sys.path.insert(0, str(ROOT / "agent"))
from submit import policy_flags  # noqa: E402

CELL = "both-latency_guard"


def selected(run):
    res = json.loads((ROOT / "runs/arms" / run / "result.json").read_text())
    return ROOT / "runs/arms" / run / "submissions" / f"{res['selected_submission']:03d}" / "policy.py"


def fmt(m, lru):
    return f"{m['goodput'] - lru['goodput']:+.1f} pp, {100 * (m['e2e'] / lru['e2e'] - 1):+.0f}%, p99 {m['p99'] / lru['p99']:.2f}x"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["fi-both-latency_guard-r6", "t1-both-latency_guard-r4"])
    ap.add_argument("--out", type=Path, default=ROOT / "results/hold-back.md")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    jobs, meta = [], []
    for run in args.runs:
        pol = selected(run)
        for fam, x in su.MAIN:
            if run.startswith(fam + "-"):
                continue  # its own trace: the tuned replay already exists
            trace, blocks, _, _ = at.EVAL[fam]
            jobs.append((ROOT / "runs/cross-eval" / f"{run}-on-{fam}-x{x}", trace, blocks, x, policy_flags("both", pol)))
            meta.append((run, fam))
    with ThreadPoolExecutor(args.jobs) as pool:
        res = dict(zip(meta, pool.map(at.replay, jobs)))
    lines = ["# Policies that hold requests back, and whether they carry over to other traces (simulator, held-out)", "",
             "Cell: eviction and scheduling, mean latency with the p99 limit; six single-agent runs per trace. Each entry: goodput",
             "gain over LRU with first come, first served; mean latency change; p99 first-token time as a multiple of LRU's.",
             "Hold-back: the queue-order policy may leave a waiting request out of its answer, which keeps it waiting.",
             "Carried-over policies run unchanged (constants included) on a trace they were not tuned on.", "",
             "| Trace, load | Tuned agents, mean ± SD (n) | Tuned runs that hold back | Best tuned run | " + " | ".join(f"{r}, unchanged" for r in args.runs) + " |",
             "|---|---:|---:|---:|" + "---:|" * len(args.runs)]
    for fam, x in su.MAIN:
        lru = su.load(ROOT / "runs/baselines-eval" / f"{fam}-x{x}-lru")
        tuned, holders = [], []
        for rep in range(1, 20):
            d = ROOT / "runs/arms-eval" / f"{fam}-{CELL}-r{rep}-x{x}"
            m = su.load(d)
            if m is None:
                continue
            held = json.loads((d / "sched-stats.json").read_text()).get("held", 0) if (d / "sched-stats.json").exists() else 0
            tuned.append((m["goodput"] - lru["goodput"], rep, m, held))
            if held:
                holders.append(f"r{rep}")
        gains = [t[0] for t in tuned]
        best = max(tuned)
        cells = []
        for run in args.runs:
            if run.startswith(fam + "-"):
                cells.append("(tuned here)")
            else:
                m = res.get((run, fam))
                cells.append("replay failed" if m is None else fmt(m, lru))
        lines.append(f"| {su.SHORT[fam]}, {x}x | {st.mean(gains):+.1f} ± {st.stdev(gains):.1f} pp ({len(gains)}) | "
                     f"{len(holders)} of {len(tuned)}{' (' + ', '.join(holders) + ')' if holders else ''} | "
                     f"r{best[1]}{' (holds back)' if best[3] else ''}: {fmt(best[2], lru)} | " + " | ".join(cells) + " |")
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
