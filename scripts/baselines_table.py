#!/usr/bin/env python3
"""Experiment 3: hand-written baselines on the same interface the agent edits (simulator, held-out).

  baselines_table.py [--out results/baselines.md] [--jobs 3]     (run from scripts/)

Rows: eviction policies with first come, first served admission; scheduling orders with LRU
eviction; joint policies. Same columns as results/arms.md. The Continuum-style policy is
shown as published (cost weight 1) and with its cost weight chosen on the tune window.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import arms_table as at

ROOT = at.ROOT
TUNE = {"t1": ("unicache-t1.train.w240.jsonl", 12999, 0.5), "t2": ("unicache-t2.train.w420.jsonl", 7999, 1.0),
        "t3": ("unicache-t3.train.w420.jsonl", 12999, 1.365), "t7": ("unicache-t7.train.jsonl", 12999, 0.5),
        "fi": ("fi.train.jsonl", 12999, 3.5), "ch": ("ch.train.jsonl", 12999, 11.0), "bc": ("bc.train.jsonl", 12999, 0.14), "bt": ("bt.train.jsonl", 12999, 0.1), "mt": ("mt.train.jsonl", 12999, 0.22)}
COSTS = (1.0, 0.3, 0.1, 0.03, 0.01)


def continuum(cost):
    return ["--policy", "continuum_style", "--joint", "--params", json.dumps({"cost_weight": cost})]


def rows_for(fam, trace):
    oracle = json.dumps({"trace": str(ROOT / "traces" / trace)})
    return [
        ("Eviction (admission: first come, first served)", [
            ("LRU (vLLM default)", "lru", ["--policy", "lru"]),
            ("FIFO", "fifo", ["--policy", "fifo"]),
            ("LFU", "lfu", ["--policy", "lfu"]),
            ("LeCaR", "lecar", ["--policy", "lecar"]),
            ("Output first", "output_first", ["--policy", "output_first"]),
            ("Task-aware (ours, uses task labels)", "task_aware", ["--policy", "task_aware"]),
            ("UniCache, ported (uses task labels)", "unicache", ["--policy", "unicache_port"]),
            ("UniCache, ported, plus output first", "unicache-of", ["--policy", "unicache_port", "--params", '{"output_first": true}']),
        ]),
        ("Scheduling order (eviction: LRU)", [
            ("Shortest prompt first", "sjf", ["--policy", "lru", "--sched", "sjf"]),
            ("Shortest prompt first, aged 500 tokens/s", "sjf-aged", ["--policy", "lru", "--sched", "sjf", "--sched-params", '{"age_tokens_per_s": 500}']),
            ("Returning sessions first", "session-first", ["--policy", "lru", "--sched", "session_first"]),
            ("Least attained service per session (Autellix-style, no preemption)", "las", ["--policy", "lru", "--sched", "las"]),
            ("Oracle: shortest output first (true output lengths)", "oracle-sjf", ["--policy", "lru", "--sched", "oracle_sjf", "--sched-params", oracle]),
        ]),
        ("Joint", [
            ("Output first + returning sessions first", "of-session-first", ["--policy", "output_first", "--sched", "session_first"]),
            ("Output first + oracle shortest output first", "of-oracle-sjf", ["--policy", "output_first", "--sched", "oracle_sjf", "--sched-params", oracle]),
            ("Continuum-style, as published (cost weight 1)", "continuum-1.0", continuum(1.0)),
        ]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/baselines.md")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    ev = ROOT / "runs/baselines-eval"
    # 1. choose Continuum's cost weight on the tune window (lowest mean latency)
    tune_jobs = [(ev / f"tune-{fam}-continuum-{c}", trace, blocks, x, continuum(c)) for fam, (trace, blocks, x) in TUNE.items() for c in COSTS]
    with ThreadPoolExecutor(args.jobs) as pool:
        tuned = list(pool.map(at.replay, tune_jobs))
    best = {}
    i = 0
    for fam in TUNE:
        scores = {c: tuned[i + j]["e2e"] for j, c in enumerate(COSTS)}
        best[fam] = min(scores, key=scores.get)
        print(fam, "Continuum cost weight on tune:", {c: round(v) for c, v in scores.items()}, "->", best[fam], flush=True)
        i += len(COSTS)
    # 2. held-out
    jobs, meta = [], []
    for fam, (trace, blocks, loads, _) in at.EVAL.items():
        for x in loads:
            # OPT needs LRU's record of when each block is used (same window and load)
            uses = ev / f"{fam}-x{x}-uses.pkl"
            if not (ev / f"{fam}-x{x}-opt" / "measure.json").exists():
                (ev / f"{fam}-x{x}-lru-record" / "measure.json").unlink(missing_ok=True)
                at.replay((ev / f"{fam}-x{x}-lru-record", trace, blocks, x, ["--policy", "lru", "--record", str(uses)]))
            groups = rows_for(fam, trace)
            groups[0][1].append(("OPT (offline oracle, maximizes cache hits)", "opt", ["--policy", "opt", "--params", json.dumps({"uses": str(uses)})]))
            groups[-1][1].append((f"Continuum-style, cost weight chosen on the tune window ({best[fam]})", f"continuum-{best[fam]}", continuum(best[fam])))
            for group, rows in groups:
                for label, key, flags in rows:
                    jobs.append((ev / f"{fam}-x{x}-{key}", trace, blocks, x, flags))
                    meta.append((fam, x, group, label))
    # Two rows can name the same replay (the Continuum cost weight chosen on tune may be 1.0, the published one):
    # run each folder once, or the two replays write the same files at the same time.
    unique = {str(job[0]): job for job in jobs}
    with ThreadPoolExecutor(args.jobs) as pool:
        done = dict(zip(unique, pool.map(at.replay, unique.values())))
    results = [done[str(job[0])] for job in jobs]
    table = {}
    for (fam, x, group, label), m in zip(meta, results):
        table.setdefault((fam, x), []).append((group, label, m))
    lines = ["# Experiment 3: hand-written baselines on the agent's interface", "",
             "Simulator, held-out window, whole replay. Gains are against LRU eviction with first come, first served admission.",
             "Worst class: the largest goodput loss in any prompt-length or turn class. The UniCache and Continuum rows are our",
             "re-implementations from the published algorithms, not the authors' code.", ""]
    for (fam, x), rows in table.items():
        lru = next(m for _, label, m in rows if label.startswith("LRU"))
        lines += [f"## {at.EVAL[fam][3]}, {x}x", "",
                  "| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        last = None
        for group, label, m in rows:
            if m is None:
                lines.append(f"| {label} | failed | | | | | | |")
                continue
            if group != last:
                lines.append(f"| **{group}** | | | | | | | |")
                last = group
            worst = min(m["classes"][c][1] - lru["classes"][c][1] for c in lru["classes"] if c in m["classes"] and lru["classes"][c][0] >= 30)
            lines.append(f"| {label} | {m['goodput']:.1f}% | {m['goodput'] - lru['goodput']:+.1f} pp | {m['e2e']:,.0f} ms ({100 * (m['e2e'] / lru['e2e'] - 1):+.0f}%) | "
                         f"{m['p99'] / 1000:.1f} s | {m['max'] / 1000:.1f} s | {worst:+.1f} pp | {m['hit']:.1f}% |")
        lines.append("")
    args.out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
