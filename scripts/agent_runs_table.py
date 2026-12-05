#!/usr/bin/env python3
"""Spread across agent runs: every run's score in each configuration, with n, mean and SD.

  agent_runs_table.py [--out results/agent-runs.md]

Reads results/gain-sweep.csv (simulator, whole replay). SD is the sample SD (n - 1).
The runs are not identical repeats: see the notes the script prints with the table.
"""
import argparse
import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = [("agent_single", "single a"), ("agent_multi", "multi a"), ("agent_single_b", "single b"), ("agent_multi_b", "multi b")]
EXTRA = ("agent_single_lat", "single, latency-scored")
HAND = ["fifo", "lecar", "lfu", "output_first", "task_aware"]
MAIN = [("t2", "heldout", 7999, 1.0, "T#2 held-out, 8,000 blocks, 1.0x"), ("t1", "heldout", 12999, 0.6, "T#1 held-out, 13,000 blocks, 0.6x"),
        ("t3", "heldout", 12999, 1.365, "T#3 held-out, 13,000 blocks, 1.365x"),
        ("t2", "tune", 7999, 0.9, "T#2 tune, 8,000 blocks, 0.9x"), ("t1", "tune", 12999, 0.5, "T#1 tune, 13,000 blocks, 0.5x"),
        ("t3", "tune", 12999, 1.365, "T#3 tune, 13,000 blocks, 1.365x")]
LOADS = [("t2", "heldout", 7999, (0.9, 1.0, 1.075), "T#2 held-out, 8,000 blocks"), ("t1", "heldout", 12999, (0.5, 0.55, 0.6), "T#1 held-out, 13,000 blocks")]


def ms(xs, unit=""):
    if len(xs) < 2:
        return f"{xs[0]:+.1f}{unit}" if xs else "—"
    return f"{st.mean(xs):+.1f} ± {st.stdev(xs):.1f}{unit}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/agent-runs.md")
    args = ap.parse_args()
    rows = {}
    for r in csv.DictReader(open(ROOT / "results/gain-sweep.csv")):
        rows[(r["family"], r["half"], int(r["blocks"]), float(r["speedup"]), r["policy"])] = r
    g = lambda c, p, f="goodput_pct": float(rows[(*c, p)][f]) if (*c, p) in rows else None
    out = ["# Spread across agent runs (simulator, whole replay)", "",
           "Goodput of each agent run's selected policy, then gain over LRU and lead over the best hand-written policy as mean ± sample SD.", "",
           "## Each run", "",
           "| Configuration | LRU | Best hand-written | " + " | ".join(label for _, label in RUNS) + " | n | Mean | SD | Min to max | " + EXTRA[1] + " |",
           "|---|---:|---:|" + "---:|" * (len(RUNS) + 5)]
    summary = ["## Gain over LRU and lead over the best hand-written policy, across runs", "",
               "| Configuration | n | Headroom (OPT − LRU), pp | Goodput gain over LRU, pp | Share of headroom captured | Best hand-written − LRU, pp | Lead over best hand-written, pp | Runs that beat it | Hit ratio gain, pp | Mean latency change |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fam, half, blocks, x, label in MAIN:
        c = (fam, half, blocks, x)
        lru = g(c, "lru")
        hand = max((g(c, h), h) for h in HAND if g(c, h) is not None)
        vals = [g(c, p) for p, _ in RUNS]
        have = [v for v in vals if v is not None]
        extra = g(c, EXTRA[0])
        out.append(f"| {label} | {lru:.1f}% | {hand[0]:.1f}% ({hand[1]}) | " + " | ".join("—" if v is None else f"{v:.1f}%" for v in vals) +
                   f" | {len(have)} | {st.mean(have):.1f}% | {st.stdev(have):.1f} | {min(have):.1f} to {max(have):.1f}% | {'—' if extra is None else f'{extra:.1f}%'} |")
        ps = [p for p, _ in RUNS if g(c, p) is not None]
        hit = [g(c, p, "hit_ratio_pct") - g(c, "lru", "hit_ratio_pct") for p in ps]
        lat = [100 * (g(c, p, "e2e_mean_ms") / g(c, "lru", "e2e_mean_ms") - 1) for p in ps]
        room = g(c, "opt") - lru
        share = [100 * (v - lru) / room for v in have]
        summary.append(f"| {label} | {len(have)} | {room:+.1f} | {ms([v - lru for v in have])} | {st.mean(share):.0f} ± {st.stdev(share):.0f}% | "
                       f"{hand[0] - lru:+.1f} ({100 * (hand[0] - lru) / room:.0f}%) | {ms([v - hand[0] for v in have])} | "
                       f"{sum(v > hand[0] for v in have)} of {len(have)} | {ms(hit)} | {ms(lat, '%')} |")
    loads = ["## Across loads (held-out, runs scored at every load shown)", "",
             "| Trace | Load | LRU goodput | n | Goodput gain over LRU, pp | Lead over best hand-written, pp | Runs that beat it |", "|---|---:|---:|---:|---:|---:|---:|"]
    for fam, half, blocks, xs, label in LOADS:
        for x in xs:
            c = (fam, half, blocks, x)
            lru = g(c, "lru")
            hand = max(g(c, h) for h in HAND if g(c, h) is not None)
            have = [g(c, p) for p, _ in RUNS if g(c, p) is not None]
            loads.append(f"| {label} | {x}x | {lru:.1f}% | {len(have)} | {ms([v - lru for v in have])} | {ms([v - hand for v in have])} | "
                         f"{sum(v > hand for v in have)} of {len(have)} |")
    notes = ["## What the runs are", "",
             "- The four runs per trace are not identical repeats. They differ in harness (one agent, or a multi-agent team) and in round:",
             "  round a was written on the simulator before the oversize-request fix and at other settings (T#1 at 0.45x; T#2 at 13,000",
             "  blocks and 1.075x), round b on the fixed simulator at the settings shown (T#1 0.5x; T#2 8,000 blocks, 1.0x; T#3 1.365x).",
             "  So the SD mixes harness, tune setting and simulator version with plain run-to-run variation. There is one run per",
             "  (harness, round), so pure run-to-run variation is not measured.",
             "- T#3: single a and multi a both selected the same policy (generated-token blocks first), so there are two distinct policies, not three.",
             "- Each run's policy is the submission with the best score on its own tune replay. Held-out was not used to choose anything in this table.",
             "- The latency-scored run is listed for reference and left out of n, mean and SD."]
    text = "\n".join(out + [""] + summary + [""] + loads + [""] + notes) + "\n"
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
