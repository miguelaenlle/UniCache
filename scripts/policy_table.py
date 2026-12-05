#!/usr/bin/env python3
"""Goodput of every policy and OPT headroom at the configurations that were run on the GPU.

  policy_table.py [--out results/policy-table.md]

Reads results/gain-sweep.csv (simulator, whole replay). One column per configuration,
one row per policy; then headroom (OPT - LRU) and how much of it each group captures.
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = [("t2", "heldout", 7999, 1.0, "T#2 held-out, 8,000 blocks, 1.0x"),
           ("t2", "tune", 7999, 0.9, "T#2 tune, 8,000 blocks, 0.9x"),
           ("t1", "heldout", 12999, 0.6, "T#1 held-out, 13,000 blocks, 0.6x"),
           ("t1", "tune", 12999, 0.5, "T#1 tune, 13,000 blocks, 0.5x"),
           ("t3", "heldout", 12999, 1.365, "T#3 held-out, 13,000 blocks, 1.365x"),
           ("t3", "tune", 12999, 1.365, "T#3 tune, 13,000 blocks, 1.365x")]
HAND = [("fifo", "FIFO"), ("lecar", "LeCaR"), ("lfu", "LFU"), ("output_first", "Output first"), ("task_aware", "Task-aware (uses task labels)")]
AGENTS = [("agent_single", "Agent single, round a"), ("agent_multi", "Agent multi, round a"),
          ("agent_single_b", "Agent single, round b"), ("agent_multi_b", "Agent multi, round b")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="goodput_pct", choices=["goodput_pct", "hit_ratio_pct", "e2e_mean_ms", "ttft_mean_ms"])
    ap.add_argument("--out", type=Path, default=ROOT / "results/policy-table.md")
    args = ap.parse_args()
    rows = {}
    for r in csv.DictReader(open(ROOT / "results/gain-sweep.csv")):
        rows[(r["family"], r["half"], int(r["blocks"]), float(r["speedup"]), r["policy"])] = float(r[args.metric])
    get = lambda c, p: rows.get((*c[:4], p))
    unit = "%" if args.metric.endswith("pct") else " ms"
    fmt = lambda v: "—" if v is None else (f"{v:.1f}%" if unit == "%" else f"{v:,.0f} ms")
    lines = ["| Policy | " + " | ".join(c[4] for c in CONFIGS) + " |", "|---|" + "---:|" * len(CONFIGS)]
    lines.append("| LRU | " + " | ".join(fmt(get(c, "lru")) for c in CONFIGS) + " |")
    for key, label in HAND + AGENTS:
        lines.append(f"| {label} | " + " | ".join(fmt(get(c, key)) for c in CONFIGS) + " |")
    lines.append("| OPT (offline, maximizes hits) | " + " | ".join(fmt(get(c, "opt")) for c in CONFIGS) + " |")
    if args.metric == "goodput_pct":
        best = lambda c, group: max((get(c, k), label) for k, label in group if get(c, k) is not None)
        d = lambda v: f"{v:+.1f} pp"
        lines.append("| **Headroom: OPT − LRU** | " + " | ".join(d(get(c, "opt") - get(c, "lru")) for c in CONFIGS) + " |")
        lines.append("| Best hand-written − LRU | " + " | ".join(f"{d(best(c, HAND)[0] - get(c, 'lru'))} ({best(c, HAND)[1].split(' (')[0]})" for c in CONFIGS) + " |")
        lines.append("| Best agent − LRU | " + " | ".join(d(best(c, AGENTS)[0] - get(c, "lru")) for c in CONFIGS) + " |")
        free = [h for h in HAND if h[0] != "task_aware"]
        lines.append("| **Best agent − best hand-written** | " + " | ".join(f"**{d(best(c, AGENTS)[0] - best(c, HAND)[0])}**" for c in CONFIGS) + " |")
        lines.append("| Best agent − best hand-written that uses no task labels | " + " | ".join(f"{d(best(c, AGENTS)[0] - best(c, free)[0])} ({best(c, free)[1]})" for c in CONFIGS) + " |")
        lines.append("| Best policy that is not OPT | " + " | ".join(max(best(c, HAND), best(c, AGENTS))[1].split(' (')[0] for c in CONFIGS) + " |")
        lines.append("| Share of headroom, best hand-written | " + " | ".join(f"{100 * (best(c, HAND)[0] - get(c, 'lru')) / (get(c, 'opt') - get(c, 'lru')):.0f}%" for c in CONFIGS) + " |")
        lines.append("| Share of headroom, best agent | " + " | ".join(f"{100 * (best(c, AGENTS)[0] - get(c, 'lru')) / (get(c, 'opt') - get(c, 'lru')):.0f}%" for c in CONFIGS) + " |")
    text = "\n".join(lines) + "\n"
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
