#!/usr/bin/env python3
"""Which lever matters: eviction only, scheduling only, or both, all three scored the same way.

  lever_table.py [--out results/levers.md]      (run from scripts/, after arms_table.py has scored the runs)

Single agents, 30 submissions and 60 minutes, scored on mean latency with the p99 limit (runs/arms/<trace>-<arm>-
latency_guard-r<k>); selected policies replayed on the held-out window at the load of scripts/summary_table.py
(cached by arms_table.py in runs/arms-eval). The rule for the verdict columns was fixed before the runs: arm A is
"better" than arm B if its mean latency is lower by at least two standard errors of the difference and its mean
held-out p99 first-token time is at most 1.10 times LRU's; "level" otherwise.
"""
import argparse
import math
import statistics as st
from pathlib import Path

import arms_table as at
import summary_table as su

ROOT = at.ROOT
ARMS = (("kv", "Eviction only"), ("sched", "Scheduling only"), ("both", "Both"))


def cell(ms_, lru):
    if not ms_:
        return "—"
    f = lambda xs, fmt, unit: f"{st.mean(xs):{fmt}} ± {st.stdev(xs):{fmt.lstrip('+')}}{unit}" if len(xs) > 1 else f"{xs[0]:{fmt}}{unit}"
    return (f"{f([m['goodput'] - lru['goodput'] for m in ms_], '+.1f', ' pp')}, {f([100 * (m['e2e'] / lru['e2e'] - 1) for m in ms_], '+.0f', '%')}, "
            f"{f([m['p99'] / lru['p99'] for m in ms_], '.2f', 'x')} (n = {len(ms_)})")


def verdict(a, b, lru, name_a, name_b):
    """Is arm a better than arm b, or b than a, on mean latency (two standard errors), with the tail inside the limit?"""
    if len(a) < 2 or len(b) < 2:
        return "—"
    la, lb = [m["e2e"] / lru["e2e"] for m in a], [m["e2e"] / lru["e2e"] for m in b]
    se = math.sqrt(st.variance(la) / len(la) + st.variance(lb) / len(lb))
    diff = st.mean(la) - st.mean(lb)
    tail = lambda ms_: st.mean(m["p99"] / lru["p99"] for m in ms_) <= 1.10
    if se == 0 or abs(diff) < 2 * se:
        return f"level ({100 * diff:+.1f} ± {100 * se:.1f} points of LRU's latency)"
    win, ms_ = (name_a, a) if diff < 0 else (name_b, b)
    if not tail(ms_):
        return f"level ({win} faster, {100 * diff:+.1f} ± {100 * se:.1f}, but its tail is over the limit)"
    return f"{win} better ({100 * diff:+.1f} ± {100 * se:.1f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/levers.md")
    args = ap.parse_args()
    ev = ROOT / "runs/arms-eval"
    lines = ["# Which lever matters: eviction only, scheduling only, or both (simulator, held-out)", "",
             "Single agents, 30 submissions and 60 minutes, all scored on mean latency with the p99 limit (p99 first-token",
             "time at most 1.10 times LRU's on the tune window). Each cell: goodput gain over LRU with first come first",
             "served, mean latency change, p99 first-token time against LRU's; mean ± sample SD over n identical runs.",
             "Verdicts compare mean latency (the score): one arm is better if the difference is at least two standard",
             "errors and its mean held-out p99 is within 1.10 times LRU's; the number is the difference in points of LRU's",
             "mean latency (negative: the first-named arm is faster) ± one standard error.", "",
             "| Trace, load | Eviction only | Scheduling only | Both | Scheduling only against eviction only | Both against eviction only | Both against scheduling only |",
             "|---|---|---|---|---|---|---|"]
    counts = {}
    for fam, x in su.MAIN:
        lru = su.load(ROOT / "runs/baselines-eval" / f"{fam}-x{x}-lru")
        got = {arm: [m for m in map(su.load, sorted(ev.glob(f"{fam}-{arm}-latency_guard-r[0-9]-x{x}"))) if m] for arm, _ in ARMS}
        v = [verdict(got["sched"], got["kv"], lru, "scheduling", "eviction"), verdict(got["both"], got["kv"], lru, "both", "eviction"),
             verdict(got["both"], got["sched"], lru, "both", "scheduling")]
        for i, text in enumerate(v):
            counts.setdefault(i, []).append(text.split(" (")[0])
        lines.append(f"| {su.SHORT[fam]}, {x}x | " + " | ".join(cell(got[arm], lru) for arm, _ in ARMS) + " | " + " | ".join(v) + " |")
    tally = lambda xs: ", ".join(f"{k}: {xs.count(k)}" for k in dict.fromkeys(xs))
    lines += ["", "Verdict counts over the nine traces. Scheduling only against eviction only: " + tally(counts[0]) + ". Both against eviction only: "
              + tally(counts[1]) + ". Both against scheduling only: " + tally(counts[2]) + "."]
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
