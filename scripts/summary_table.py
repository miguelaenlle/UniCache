#!/usr/bin/env python3
"""One consolidated table per question, from the cached held-out replays of arms_table.py and baselines_table.py.

  summary_table.py [--out results/summary-tables.md]      (run from scripts/, after the other two)
"""
import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import arms_table as at
import baselines_table as bt

ROOT = at.ROOT
MAIN = [("t2", 1.0), ("t1", 0.6), ("t3", 1.365), ("t7", 0.6), ("fi", 3.0), ("ch", 11.0), ("bc", 0.13), ("bt", 0.16), ("mt", 0.22)]
SHORT = {"t1": "T#1", "t2": "T#2", "t3": "T#3", "t7": "T#7 (multi-turn only)", "fi": "FreeInference (coding agents)", "ch": "Chutes (chat)", "bc": "Bailian coder", "bt": "Bailian thinking", "mt": "Mooncake toolagent"}
EVICT = [("fifo", "FIFO"), ("lfu", "LFU"), ("lecar", "LeCaR"), ("output_first", "output first")]
LABELLED = [("task_aware", "task-aware"), ("unicache", "UniCache port"), ("unicache-of", "UniCache port + output first")]
HAS_LABELS = {"t1", "t2", "t3", "t7"}  # session ids carry a task name only in the UniCache mixes


def load(path):
    p = Path(path) / "measure.json"
    return json.loads(p.read_text()) if p.exists() else None


def ms(xs, unit=" pp", plus=True, d=1):
    if not xs:
        return "—"
    f = f"+.{d}f" if plus else f".{d}f"
    return f"{st.mean(xs):{f}} ± {st.stdev(xs):.{d}f}{unit}" if len(xs) > 1 else f"{xs[0]:{f}}{unit}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/summary-tables.md")
    args = ap.parse_args()
    be, ae = ROOT / "runs/baselines-eval", ROOT / "runs/arms-eval"
    agents = defaultdict(list)  # (fam, x, arm, obj, data) -> [measure]
    for run in sorted((ROOT / "runs/arms").iterdir()):
        m = re.fullmatch(r"(t\d|fi|ch|bc|bt|mt)-(kv|sched|both)-(goodput|latency_guard2|latency_guard|latency|session)(-data)?-r(\d+)", run.name)
        if not m or not (run / "result.json").exists():
            continue
        fam, arm, obj, data, _ = m.groups()
        for x in at.EVAL[fam][2]:
            r = load(ae / f"{run.name}-x{x}")
            if r:
                agents[(fam, x, arm, obj, bool(data))].append(r)
    A = ["## A. Eviction only: agents against every baseline (held-out, simulator, goodput gain over LRU in pp)", "",
         "| Trace, load | LRU goodput | OPT (hit-maximizing; a reference, not a bound) | Output first | Best hand-written, no labels | Best of the policies written for task labels | Agent, eviction only (mean ± SD, n) | Agent gain as a share of OPT's | Agent lead over best hand-written | Runs that beat it |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    B = ["## B. Does exposing scheduling help? Agents by what they edit and how they are scored (held-out, simulator)", "",
         "Each cell: goodput gain over LRU with first come first served, mean latency change, p99 first-token time, and the number of agent runs n. LRU's p99 is in the second column.", "",
         "| Trace, load | LRU p99 | Eviction only, goodput-scored | Scheduling only, goodput-scored | Both, goodput-scored | Both, latency-scored | Scheduling only, latency with p99 limit | Both, latency with p99 limit | Continuum-style baseline |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fam, x in MAIN:
        lru = load(be / f"{fam}-x{x}-lru")
        if lru is None:
            continue
        g = lambda key: (lambda m: None if m is None else m["goodput"] - lru["goodput"])(load(be / f"{fam}-x{x}-{key}"))
        name = f"{SHORT[fam]}, {x}x"
        free = max(((g(k), lab) for k, lab in EVICT if g(k) is not None), default=(None, ""))
        lab = max(((g(k), l) for k, l in LABELLED if g(k) is not None), default=(None, ""))
        best = max(free, lab)
        runs = agents.get((fam, x, "kv", "goodput", False), [])
        gains = [m["goodput"] - lru["goodput"] for m in runs]
        opt = g("opt")
        lab_note = "" if fam in HAS_LABELS else "; this trace has no task labels, so it runs with one task"
        A.append(f"| {name} | {lru['goodput']:.1f}% | {opt:+.1f} | {g('output_first'):+.1f} | {free[0]:+.1f} ({free[1]}) | {lab[0]:+.1f} ({lab[1]}{lab_note}) | "
                 f"{ms(gains)} ({len(gains)}) | {ms([100 * v / opt for v in gains], '%', False, 0) if opt and opt > 0 else '—'} | "
                 f"{ms([v - best[0] for v in gains])} | {sum(v > best[0] for v in gains)} of {len(gains)} |")

        def cell(ms_, n=True):
            if not ms_:
                return "—"
            return (f"{ms([m['goodput'] - lru['goodput'] for m in ms_])}, {ms([100 * (m['e2e'] / lru['e2e'] - 1) for m in ms_], '%', True, 0)}, "
                    f"p99 {ms([m['p99'] / 1000 for m in ms_], ' s', False)}" + (f" (n = {len(ms_)})" if n else ""))
        cont = load(be / f"{fam}-x{x}-continuum-1.0")
        B.append(f"| {name} | {lru['p99'] / 1000:.1f} s | " + " | ".join(cell(agents.get((fam, x, arm, obj, False), [])) for arm, obj in
                 (("kv", "goodput"), ("sched", "goodput"), ("both", "goodput"), ("both", "latency"), ("sched", "latency_guard"), ("both", "latency_guard")))
                 + f" | {cell([cont], False) if cont else '—'} |")
    C = ["## C. Does handing the agent heuristic sweep data help? (held-out, simulator, mean ± SD over the n runs shown)", "",
         "| Trace, load | Cell | Without the data: goodput gain, latency, submissions | With the data |", "|---|---|---:|---:|"]
    subs = {}
    for run in sorted((ROOT / "runs/arms").iterdir()):
        if (run / "result.json").exists():
            subs[run.name] = json.loads((run / "result.json").read_text())["submissions"]
    for fam, x in MAIN[:3]:
        lru = load(be / f"{fam}-x{x}-lru")
        for arm, obj, label in (("kv", "goodput", "Eviction only, goodput-scored"), ("both", "latency", "Both, latency-scored")):
            cells = []
            for data in (False, True):
                ms_ = agents.get((fam, x, arm, obj, data), [])
                n = [v for k, v in subs.items() if re.fullmatch(rf"{fam}-{arm}-{obj}{'-data' if data else ''}-r\d+", k)]
                cells.append(f"{ms([m['goodput'] - lru['goodput'] for m in ms_])}, {ms([100 * (m['e2e'] / lru['e2e'] - 1) for m in ms_], '%', True, 0)}, "
                             f"{ms(n, '', False, 0)} submissions (n = {len(ms_)})")
            C.append(f"| {SHORT[fam]}, {x}x | {label} | {cells[0]} | {cells[1]} |")
    text = "\n".join(["# Summary tables (simulator, held-out windows)", "",
                      "Built from the cached replays behind `results/arms.md` and `results/baselines.md`. Agents: identical repeats of one", 
                      "single-agent run per cell, policy selected by its own tune score. SD is the sample SD over runs.", "",
                      "Loads: every row of a trace is scored at the load shown. Agents and the Continuum cost weight were tuned on the",
                      "tune window at a load that differs on some traces: " + "; ".join(
                          f"{SHORT[fam]} tuned at {bt.TUNE[fam][2]}x" for fam, x in MAIN if fam in bt.TUNE and bt.TUNE[fam][2] != x) + ".",
                      "OPT replays Belady's rule on block-use times recorded under LRU; later turns arrive when earlier answers end,",
                      "so that record goes stale and agents can exceed it. The p99 limit of the guarded objective is enforced on the",
                      "tune window only.", ""] + A + [""] + B + [""] + C) + "\n"
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
