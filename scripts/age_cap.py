#!/usr/bin/env python3
"""Does a waiting-time cap enforced outside the policy fix the tail on Bailian thinking?

  age_cap.py [--fam bt] [--caps 30 60 120 240] [--out results/age-cap.md] [--jobs 3]      (run from scripts/)

Takes the selected policy of each single-agent run of the cell "eviction and scheduling, mean latency with the
p99 limit" and wraps its queue order: a request that has waited longer than the cap is admitted first, oldest
first, whatever the policy answered (it can no longer be held back or overtaken). Eviction is untouched. The
wrapped policies are replayed on the held-out window at the load of scripts/summary_table.py. No agent runs.
The caps are a scan on held-out, not chosen on the tune window: the table is a trade-off curve, not a result
for one tuned cap.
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
WRAP = '''"""{inner} with a waiting-time cap of {cap} s on its queue order (scripts/age_cap.py)."""
import importlib.util

_spec = importlib.util.spec_from_file_location("inner_policy", {inner!r})
_inner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inner)
CAP_MS = {cap} * 1000.0


class Policy(_inner.Policy):
    def order(self, waiting, running, now):
        answer = super().order(waiting, running, now)
        old = [i for i, w in enumerate(waiting) if now - w.first_seen > CAP_MS]  # queue order: oldest first
        if not old:
            return answer
        first = set(old)
        return old + [i for i in answer if i not in first]
'''


def ms(xs, unit, fmt):
    return f"{st.mean(xs):{fmt}} ± {st.stdev(xs):{fmt.lstrip('+')}}{unit}" if len(xs) > 1 else f"{xs[0]:{fmt}}{unit}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", default="bt")
    ap.add_argument("--caps", nargs="+", type=int, default=[30, 60, 120, 240])
    ap.add_argument("--out", type=Path, default=ROOT / "results/age-cap.md")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    fam, x = args.fam, dict(su.MAIN)[args.fam]
    trace, blocks, _, _ = at.EVAL[fam]
    work = ROOT / "runs/age-cap"
    (work / "policies").mkdir(parents=True, exist_ok=True)
    lru = su.load(ROOT / "runs/baselines-eval" / f"{fam}-x{x}-lru")
    rows = {None: []}
    jobs, meta = [], []
    for rep in range(1, 20):
        run = ROOT / "runs/arms" / f"{fam}-{CELL}-r{rep}"
        m = su.load(ROOT / "runs/arms-eval" / f"{run.name}-x{x}")
        if m is None:
            continue
        rows[None].append(m)
        res = json.loads((run / "result.json").read_text())
        inner = run / "submissions" / f"{res['selected_submission']:03d}" / "policy.py"
        for cap in args.caps:
            pol = work / "policies" / f"{run.name}-cap{cap}.py"
            pol.write_text(WRAP.format(inner=str(inner), cap=cap))
            jobs.append((work / f"{run.name}-cap{cap}-x{x}", trace, blocks, x, policy_flags("both", pol)))
            meta.append(cap)
    with ThreadPoolExecutor(args.jobs) as pool:
        for cap, m in zip(meta, pool.map(at.replay, jobs)):
            rows.setdefault(cap, []).append(m)
    lines = [f"# A waiting-time cap enforced outside the policy: {su.SHORT[fam]}, {x}x (simulator, held-out)", "",
             "Cell: eviction and scheduling, mean latency with the p99 limit; the selected policies of the single-agent runs,",
             "unchanged except for the cap: a request that has waited longer than the cap is admitted first, oldest first.",
             f"LRU with first come, first served: goodput {lru['goodput']:.1f}%, mean latency {lru['e2e'] / 1000:.1f} s, p99 first-token time",
             f"{lru['p99'] / 1000:.1f} s, longest first-token time {lru['max'] / 1000:.1f} s. The caps were scanned on held-out, not chosen on tune.",
             "Mean ± sample SD over the n policies.", "",
             "| Cap on waiting time | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Longest first-token time against LRU's | Policies within 1.10x of LRU's p99 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for cap in [None] + args.caps:
        ok = [m for m in rows.get(cap, []) if m is not None]
        if not ok:
            continue
        failed = len(rows[cap]) - len(ok)
        lines.append(f"| {'none (as tuned)' if cap is None else f'{cap} s'} | {len(ok)}{f' ({failed} failed)' if failed else ''} | "
                     f"{ms([m['goodput'] - lru['goodput'] for m in ok], ' pp', '+.1f')} | {ms([100 * (m['e2e'] / lru['e2e'] - 1) for m in ok], '%', '+.0f')} | "
                     f"{ms([m['p99'] / lru['p99'] for m in ok], 'x', '.2f')} | {ms([m['max'] / lru['max'] for m in ok], 'x', '.2f')} | "
                     f"{sum(m['p99'] <= 1.10 * lru['p99'] for m in ok)} of {len(ok)} |")
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
