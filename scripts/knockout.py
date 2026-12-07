#!/usr/bin/env python3
"""Which part of a joint policy does the work: its eviction rule, its queue order, or both?

  knockout.py [--fams t2 t1 ...] [--out results/knockout.md] [--jobs 6]      (run from scripts/)

For the selected policy of every single-agent run of the cell "eviction and scheduling, mean latency with the p99
limit" (runs/arms/<trace>-both-latency_guard-r<k>), and of every team run of the same cell (runs/glia/...-glia-r<k>),
three replays on the held-out window at the load of scripts/summary_table.py:
  full              the policy as selected (cached in runs/arms-eval or runs/glia-eval)
  eviction alone    its eviction rule, queue order forced to first come first served
  queue order alone its queue order, eviction forced to LRU
In both knock-outs the policy object still receives every event and every order() call, so whatever state its other
half reads stays current; only the answer of the knocked-out half is replaced. A part "is used" if knocking it out
costs at least 1 pp of goodput or 2% of mean latency. No agent runs.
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
HEAD = '''"""{inner} with one half knocked out: {what} (scripts/knockout.py)."""
import importlib.util
from itertools import islice

_spec = importlib.util.spec_from_file_location("inner_policy", {inner!r})
_inner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inner)

'''
EVICT_ONLY = HEAD + '''
class Policy(_inner.Policy):
    def order(self, waiting, running, now):
        try:
            super().order(waiting, running, now)  # keeps the policy's own state current; the answer is not used
        except Exception:
            pass
        return list(range(len(waiting)))
'''
ORDER_ONLY = HEAD + '''
class Policy(_inner.Policy):
    """Eviction is plain LRU (blocks leave in the order they turned idle); the inner policy still sees every event."""

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size, **params)
        self._ko_idle = dict()

    def on_idle(self, block, now):
        self._ko_idle[block.id] = None
        return super().on_idle(block, now)

    def on_hit(self, block, now, was_idle):
        self._ko_idle.pop(block.id, None)
        return super().on_hit(block, now, was_idle)

    def on_evicted(self, block, now):
        self._ko_idle.pop(block.id, None)
        return super().on_evicted(block, now)

    def select_victims(self, n, now):
        return list(islice(self._ko_idle, n))
'''
KINDS = {"evict": (EVICT_ONLY, "queue order forced to first come first served"), "order": (ORDER_ONLY, "eviction forced to LRU")}


def selected(run: Path):
    """(policy path, name of the cached full replay) for a single-agent or team run, or None if it has not finished."""
    if (run / "result.json").exists():
        res = json.loads((run / "result.json").read_text())
        return run / "submissions" / f"{res['selected_submission']:03d}" / "policy.py"
    return None


def used(full, without):
    return full["goodput"] - without["goodput"] >= 1.0 or without["e2e"] >= 1.02 * full["e2e"]


def cell(ms_, lru):
    g = [m["goodput"] - lru["goodput"] for m in ms_]
    lat = [100 * (m["e2e"] / lru["e2e"] - 1) for m in ms_]
    p = [m["p99"] / lru["p99"] for m in ms_]
    f = lambda xs, fmt, unit: f"{st.mean(xs):{fmt}} ± {st.stdev(xs):{fmt.lstrip('+')}}{unit}" if len(xs) > 1 else f"{xs[0]:{fmt}}{unit}"
    return f"{f(g, '+.1f', ' pp')}, {f(lat, '+.0f', '%')}, {f(p, '.2f', 'x')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fams", nargs="+", default=[f for f, _ in su.MAIN])
    ap.add_argument("--out", type=Path, default=ROOT / "results/knockout.md")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    work = ROOT / "runs/knockout"
    (work / "policies").mkdir(parents=True, exist_ok=True)
    loads = dict(su.MAIN)
    rows, jobs, meta = {}, [], []
    for fam in args.fams:
        x = loads[fam]
        trace, blocks, _, _ = at.EVAL[fam]
        for group, runs, evaldir in (("single", sorted((ROOT / "runs/arms").glob(f"{fam}-{CELL}-r[0-9]")), "arms-eval"),
                                     ("team", sorted((ROOT / "runs/glia").glob(f"{fam}-{CELL}-glia-r[0-9]")), "glia-eval")):
            for run in runs:
                pol = selected(run)
                if pol is None:
                    continue
                full_dir = ROOT / "runs" / evaldir / (f"{run.name}-final-x{x}" if group == "team" else f"{run.name}-x{x}")
                jobs.append((full_dir, trace, blocks, x, policy_flags("both", pol)))
                meta.append((fam, group, run.name, "full"))
                for kind, (template, what) in KINDS.items():
                    wrap = work / "policies" / f"{run.name}-{kind}.py"
                    wrap.write_text(template.format(inner=str(pol), what=what))
                    jobs.append((work / f"{run.name}-{kind}-x{x}", trace, blocks, x, policy_flags("both", wrap)))
                    meta.append((fam, group, run.name, kind))
    with ThreadPoolExecutor(args.jobs) as pool:
        for (fam, group, name, kind), m, job in zip(meta, pool.map(at.replay, jobs), jobs):
            rows.setdefault((fam, group), {}).setdefault(name, {})[kind] = m
            stats = job[0] / "sched-stats.json"
            if kind == "full" and stats.exists():
                rows[(fam, group)][name]["sched"] = json.loads(stats.read_text())
    lines = ["# What the joint agents used: knock-outs of each selected policy (simulator, held-out)", "",
             "Cell: eviction and scheduling, mean latency with the p99 limit. Each selected policy is replayed three times:",
             "as selected; with its queue order forced to first come first served (\"its eviction alone\"); and with its",
             "eviction forced to LRU (\"its queue order alone\"). Cells: goodput gain over LRU with first come first served,",
             "mean latency change, p99 first-token time against LRU's; mean ± sample SD over the n policies. A part counts",
             "as used if knocking it out costs at least 1 pp of goodput or 2% of mean latency. \"Reorders\": share of",
             "scheduling passes in which the full policy's order differed from first come first served.", "",
             "| Trace, load | Agents | n | Full policy | Its eviction alone | Its queue order alone | Used both | Eviction only | Queue order only | Neither | Reorders | Policies that hold requests back |",
             "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|"]
    detail = ["", "## Per policy", "",
              "| Policy | Full: goodput gain, latency | Eviction alone | Queue order alone | Uses | Passes reordered | Requests held (count of pass-holds) |",
              "|---|---|---|---|---|---:|---:|"]
    for fam in args.fams:
        x = loads[fam]
        lru = su.load(ROOT / "runs/baselines-eval" / f"{fam}-x{x}-lru")
        for group in ("single", "team"):
            pols = {k: v for k, v in rows.get((fam, group), {}).items() if all(v.get(kind) for kind in ("full", "evict", "order"))}
            if not pols:
                continue
            counts = {"both": 0, "eviction": 0, "queue order": 0, "neither": 0}
            reorder, holders = [], 0
            for name, v in sorted(pols.items()):
                e, o = used(v["full"], v["order"]), used(v["full"], v["evict"])  # eviction is used if LRU eviction is worse
                label = "both" if e and o else "eviction" if e else "queue order" if o else "neither"
                counts[label] += 1
                s = v.get("sched") or {}
                share = 100 * s.get("reordered", 0) / max(1, s.get("order_calls", 0))
                reorder.append(share)
                holders += bool(s.get("held", 0))
                one = lambda m: f"{m['goodput'] - lru['goodput']:+.1f} pp, {100 * (m['e2e'] / lru['e2e'] - 1):+.0f}%"
                detail.append(f"| {name} | {one(v['full'])} | {one(v['evict'])} | {one(v['order'])} | {label} | {share:.0f}% | {s.get('held', 0):,} |")
            lines.append(f"| {su.SHORT[fam]}, {x}x | {'single agent' if group == 'single' else 'team'} | {len(pols)} | "
                         f"{cell([v['full'] for v in pols.values()], lru)} | {cell([v['evict'] for v in pols.values()], lru)} | "
                         f"{cell([v['order'] for v in pols.values()], lru)} | {counts['both']} | {counts['eviction']} | {counts['queue order']} | "
                         f"{counts['neither']} | {st.mean(reorder):.0f}% | {holders} of {len(pols)} |")
    args.out.write_text("\n".join(lines + detail) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
