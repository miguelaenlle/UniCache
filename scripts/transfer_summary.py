#!/usr/bin/env python3
"""One-screen summary of results/stage3.md section 1: how close are the simulator's predicted gains?

  transfer_summary.py            reads results/stage3.md, prints a table and writes results/transfer-summary.md

Each row of section 1 that is not a noise row is one (policy vs LRU) comparison inside one GPU job.
Rows marked "(first hook)" for agent_t2_multi_a are left out of the error figures: that run measured
the hook's block-id bug, not the simulator (results/overnight-2026-12-04.md, section 9).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
text = (ROOT / "results/stage3.md").read_text()
sec = text.split("## 1. Does the gain over LRU transfer")[1].split("## 1b.")[0]
sec_b = text.split("## 1b.")[1].split("## 2.")[0]
num = lambda s: float(re.sub(r"[^0-9.+-]", "", s))
rows, noise = [], []
for line in sec.splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) != 10 or c[0] in ("Window", "---"):
        continue
    vals = [num(x) for x in c[4:]]
    (noise if "noise" in c[3] else rows).append((c[0], c[1], c[2], c[3], *vals))
matched = {}
for line in sec_b.splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) == 13 and c[0] not in ("Window", "---"):
        matched[(c[0], c[1], c[2], c[6])] = num(c[7])
out = ["# Do simulator-predicted gains over LRU show up on the GH200?", "",
       "One row per policy and GPU job (policy and LRU on the same node, back to back). Gains are over LRU.",
       "Simulator columns: at the nominal arrival rate, and (goodput only) with the rate matched to the job's own LRU run.", "",
       "| Window | Rate | Node | Policy | Goodput: sim | sim matched | GPU | Hit ratio: sim | GPU | Mean latency: sim | GPU |",
       "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
use = []
for w, r, n, p, gs, gg, hs, hg, es, eg in rows:
    m = matched.get((w, r, n, p))
    out.append(f"| {w.replace('unicache-', '').replace('.w420', '').replace('.w240', '')} | {r} | {n} | {p} | {gs:+.1f} | "
               + (f"{m:+.1f}" if m is not None else "—") + f" | {gg:+.1f} | {hs:+.1f} | {hg:+.1f} | {es:+.1f}% | {eg:+.1f}% |")
    if not ("first hook" in p and "multi" in p):
        use.append((gs, m, gg, hs, hg, es, eg))
n = len(use)
mae = lambda i, j: sum(abs(u[i] - u[j]) for u in use) / n
sign = lambda i, j: sum((u[i] > 0) == (u[j] > 0) for u in use)
out += ["", f"Over the {n} comparisons that measure the simulator (the first-hook run of agent_t2_multi_a is left out):", "",
        "| Metric | Mean absolute error of the predicted gain | Same sign as the GPU | Noise on the GPU (LRU against LRU, same job) |",
        "|---|---:|---:|---:|",
        f"| Goodput, sim at nominal rate | {mae(0, 2):.1f} pp | {sign(0, 2)} of {n} | " + ", ".join(f"{abs(x[5]):.1f}" for x in noise) + " pp |",
        f"| Goodput, sim at matched rate | {mae(1, 2):.1f} pp | {sign(1, 2)} of {n} | |",
        f"| Hit ratio | {mae(3, 4):.1f} pp | {sign(3, 4)} of {n} | " + ", ".join(f"{abs(x[7]):.1f}" for x in noise) + " pp |",
        f"| Mean latency | {mae(5, 6):.1f} points | {sign(5, 6)} of {n} | " + ", ".join(f"{abs(x[9]):.1f}" for x in noise) + " points |"]
(ROOT / "results/transfer-summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
