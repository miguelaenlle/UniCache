#!/usr/bin/env python3
"""Render results/gain-sweep.csv (scripts/gain_sweep.py) as results/gain-sweep.md.

One table per (trace family, window, cache size); one row per load. Gains are
goodput points over LRU at the same load. "Best hand-written" is the best of the
policies that are neither LRU, OPT nor an agent's.
"""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "results/gain-sweep.csv")))
cells = defaultdict(dict)
for r in rows:
    cells[(r["family"], r["half"], int(r["blocks"]), float(r["speedup"]))][r["policy"]] = r

out = ["# Simulator sweep: gain over LRU by load, cache size and policy", "",
       "Tuned simulator (timing v4), after the fix that drops requests vLLM rejects. Goodput = share of requests",
       "with first token within 2 s and mean gap between tokens within 50 ms. Gains are goodput points over LRU",
       "at the same load. Agent columns are the round-a agents (written for 13,000 blocks, on the simulator",
       "before the fix). OPT evicts by future use recorded from the LRU run; it maximizes hits, not goodput.",
       "Mean latency = mean time from sending a request to its last token.", ""]
names = {"tune": "tune window", "heldout": "held-out window"}
groups = sorted({k[:3] for k in cells})
for fam, half, blocks in groups:
    out += [f"## T#{fam[1]} {names[half]}, {blocks + 1:,} blocks", "",
            "| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in sorted(k for k in cells if k[:3] == (fam, half, blocks)):
        c = cells[key]
        lru = c["lru"]
        g = lambda p: float(c[p]["goodput_pct"]) - float(lru["goodput_pct"])
        hand = [p for p in c if p not in ("lru", "opt") and not p.startswith("agent_")]
        best = max(hand, key=g) if hand else None
        agents = [p for p in ("agent_single", "agent_multi") if p in c]
        top = max(agents, key=g) if agents else None
        e2e = lambda p: 100 * (float(c[p]["e2e_mean_ms"]) / float(lru["e2e_mean_ms"]) - 1)
        cell = lambda p: f"{g(p):+.1f}" if p in c else "—"
        out.append(f"| {key[3]:g}x | {float(lru['goodput_pct']):.1f}% | "
                   + (f"{g(best):+.1f} ({best})" if best else "—")
                   + f" | {cell('agent_single')} | {cell('agent_multi')} | {cell('opt')} | {float(lru['hit_ratio_pct']):.1f}% | "
                   + (f"{float(c[top]['hit_ratio_pct']) - float(lru['hit_ratio_pct']):+.1f} pp" if top else "—") + " | "
                   + (f"{float(c['opt']['hit_ratio_pct']) - float(lru['hit_ratio_pct']):+.1f} pp" if "opt" in c else "—") + " | "
                   + (f"{e2e(top):+.0f}%" if top else "—") + " | " + (f"{e2e('opt'):+.0f}%" if "opt" in c else "—") + " |")
    out.append("")
(ROOT / "results/gain-sweep.md").write_text("\n".join(out))
print("\n".join(out))
