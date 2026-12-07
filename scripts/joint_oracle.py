#!/usr/bin/env python3
"""A clairvoyant joint reference: oracle queue order plus Belady eviction computed under that order.

  joint_oracle.py [--fams t2 ...] [--out results/joint-oracle.md] [--jobs 3]      (run from scripts/)

Queue order: shortest output first with the true output lengths (kvpolicy/sched/oracle_sjf.py). Eviction: Belady's
rule (kvpolicy/policies/opt.py), which needs the times each block is used. Those times depend on the queue order, so
they are recorded under the oracle order and refined once more:
  pass 0  LRU eviction + oracle order                       -> block-use times 1
  pass k  Belady on times k + oracle order (k = 1..5)       -> block-use times k + 1
The table shows every pass: the iteration need not settle, since each pass changes when blocks are used.
It uses the future twice (output lengths, block reuse) and is a reference built from two greedy rules, not an upper
bound: nothing proves a better joint policy does not exist, and Belady maximizes hits, not goodput.
Held-out windows at the loads of scripts/summary_table.py. No agent runs.
"""
import argparse
import json
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import arms_table as at
import summary_table as su

ROOT = at.ROOT
EV = ROOT / "runs/baselines-eval"
PASSES = 5


def chain(job):
    """-> the measures of every Belady pass, in order (the last one is the joint oracle reported)."""
    fam, x = job
    trace, blocks, _, _ = at.EVAL[fam]
    order = ["--sched", "oracle_sjf", "--sched-params", json.dumps({"trace": str(ROOT / "traces" / trace)})]
    uses = lambda k: EV / f"{fam}-x{x}-uses-oracle-{k}.pkl"
    if not uses(1).exists():
        (EV / f"{fam}-x{x}-oracle-sjf-record" / "measure.json").unlink(missing_ok=True)
    at.replay((EV / f"{fam}-x{x}-oracle-sjf-record", trace, blocks, x, ["--policy", "lru", "--record", str(uses(1)), *order]))
    out = []
    for k in range(1, PASSES + 1):  # pass k: Belady on the block-use times of the replay before it; records its own
        folder = EV / f"{fam}-x{x}-joint-oracle-p{k}"
        if not uses(k + 1).exists():
            (folder / "measure.json").unlink(missing_ok=True)
        out.append(at.replay((folder, trace, blocks, x, ["--policy", "opt", "--params", json.dumps({"uses": str(uses(k))}), "--record", str(uses(k + 1)), *order])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fams", nargs="+", default=[f for f, _ in su.MAIN])
    ap.add_argument("--out", type=Path, default=ROOT / "results/joint-oracle.md")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    loads = dict(su.MAIN)
    jobs = [(fam, loads[fam]) for fam in args.fams]
    with ThreadPoolExecutor(args.jobs) as pool:
        done = dict(zip(jobs, pool.map(chain, jobs)))
    one = lambda m, lru: "—" if not m else f"{m['goodput'] - lru['goodput']:+.1f} pp, {100 * (m['e2e'] / lru['e2e'] - 1):+.0f}%, {m['p99'] / lru['p99']:.2f}x"

    def agents(runs, lru):
        ms_ = [m for m in map(su.load, runs) if m]
        if not ms_:
            return "—"
        f = lambda xs, fmt, unit: f"{st.mean(xs):{fmt}} ± {st.stdev(xs):{fmt.lstrip('+')}}{unit}" if len(xs) > 1 else f"{xs[0]:{fmt}}{unit}"
        return (f"{f([m['goodput'] - lru['goodput'] for m in ms_], '+.1f', ' pp')}, {f([100 * (m['e2e'] / lru['e2e'] - 1) for m in ms_], '+.0f', '%')}, "
                f"{f([m['p99'] / lru['p99'] for m in ms_], '.2f', 'x')} (n = {len(ms_)})")

    lines = ["# A clairvoyant joint reference (simulator, held-out)", "",
             "Each cell: goodput gain over LRU with first come first served, mean latency change, p99 first-token time against",
             "LRU's. \"Belady\": offline eviction oracle on block-use times recorded under LRU, first come first served.",
             "\"Oracle order\": shortest output first with the true output lengths, LRU eviction. \"Joint oracle\": that order",
             "plus Belady on block-use times recorded under that order, refined five times (pass k uses the times recorded in",
             "pass k - 1); the last pass is reported and the goodput gain of every pass is listed, because the refinement need",
             "not settle. The joint oracle is a reference built from two greedy rules that see the future, not an upper bound:",
             "where an agent cell is above it, the agents found something neither rule does.",
             "Agents: eviction and scheduling, mean latency with the p99 limit; mean ± sample SD.", "",
             "| Trace, load | LRU goodput | Belady alone | Oracle order alone | Joint oracle (pass 5) | Joint oracle goodput gain, passes 1 to 5 | Single agents | Team |",
             "|---|---:|---|---|---|---|---|---|"]
    for fam, x in jobs:
        lru = su.load(EV / f"{fam}-x{x}-lru")
        passes = done[(fam, x)]
        single = sorted((ROOT / "runs/arms-eval").glob(f"{fam}-both-latency_guard-r[0-9]-x{x}"))
        team = sorted((ROOT / "runs/glia-eval").glob(f"{fam}-both-latency_guard-glia-r[0-9]-final-x{x}"))
        lines.append(f"| {su.SHORT[fam]}, {x}x | {lru['goodput']:.1f}% | {one(su.load(EV / f'{fam}-x{x}-opt'), lru)} | {one(su.load(EV / f'{fam}-x{x}-oracle-sjf'), lru)} | "
                     f"{one(passes[-1], lru)} | {', '.join(f'{m['goodput'] - lru['goodput']:+.1f}' if m else '—' for m in passes)} | "
                     f"{agents(single, lru)} | {agents(team, lru)} |")
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
