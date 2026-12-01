"""Requests per window for a stretch of a hash-id trace (one bar per window).

Usage: python plot_requests_per_window.py <trace.jsonl> <window_s> <first day> <out.png>
           [--span "label:first_window:last_window" ...]    (1-based windows; draws a labelled band)
Timestamps in the file are ms from the stretch's start. Counts include every request in the file.
"""
import argparse, collections, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("trace"); p.add_argument("window_s", type=float); p.add_argument("first_day", type=float); p.add_argument("out")
p.add_argument("--span", action="append", default=[])
a = p.parse_args()
counts = collections.Counter()
with open(a.trace) as f:
    for line in f:
        counts[int(json.loads(line)["timestamp"] / 1000 // a.window_s)] += 1
n = max(counts) + 1
y = [counts[i] for i in range(n)]
INK, MUTED, GRID, BAND, BLUE, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#f0efec", "#2a78d6", "#fcfcfb"
fig, ax = plt.subplots(figsize=(11, 4.2), dpi=160, facecolor=SURFACE)
ax.set_facecolor(SURFACE)
top = max(y) * 1.22
for spec in a.span:
    label, lo, hi = spec.rsplit(":", 2)
    lo, hi = int(lo), int(hi)
    ax.axvspan(lo - 0.5, hi + 0.5, color=BAND, zorder=0)
    ax.text((lo + hi) / 2, top * 0.965, label, ha="center", va="top", fontsize=9, color=MUTED)
ax.bar(range(1, n + 1), y, width=0.72, color=BLUE, zorder=2)
big = sorted(range(n), key=lambda i: -y[i])[:5]
for i in big:                                           # label only the bursts
    ax.text(i + 1, y[i] + top * 0.012, f"{y[i]:,}", ha="center", va="bottom", fontsize=8, color=INK)
per_day = 86400 / a.window_s
ticks = [1 + d * per_day for d in range(int(n / per_day) + 1) if 1 + d * per_day <= n]
ax.set_xticks(ticks); ax.set_xticklabels([f"day {a.first_day + i:g}" for i in range(len(ticks))], fontsize=8, color=MUTED)
ax.set_xlim(0.2, n + 0.8); ax.set_ylim(0, top)
ax.set_ylabel("Requests in the window", fontsize=9, color=MUTED)
ax.set_xlabel(f"{a.window_s / 3600:g}-hour window (tick = first window of each trace day)", fontsize=9, color=MUTED)
ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=1); ax.set_axisbelow(True)
ax.tick_params(axis="y", labelsize=8, colors=MUTED, length=0); ax.tick_params(axis="x", length=3, color=GRID)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.set_title(f"Requests per {a.window_s / 3600:g}-hour window, Chutes trace days {a.first_day:g} to {a.first_day + n / per_day:g}",
             fontsize=11, color=INK, loc="left", pad=10)
fig.tight_layout()
fig.savefig(a.out, facecolor=SURFACE)
print(f"wrote {a.out}: {n} windows, {sum(y)} requests; min {min(y)}, median {sorted(y)[n // 2]}, max {max(y)}")
