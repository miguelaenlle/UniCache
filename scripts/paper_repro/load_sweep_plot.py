#!/usr/bin/env python3
"""Figures for the split load sweep, read only from load-sweep.csv and capacity.csv.

    .venv-sim312/bin/python scripts/paper_repro/load_sweep_plot.py [--config a100-3b/seqs32]

Writes PNGs (200 dpi) to result/paper-repro/load-sweep/figures/ (or figures/<config>/
for a config other than the main one).
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "result/paper-repro/load-sweep"
MAIN = "a100-3b/seqs32"
# Colourblind-safe categorical slots (validated set); NONE is a neutral grey.
COLOR = {"LRU": "#2a78d6", "UniCache": "#eb6834", "OPT": "#1baf7a", "NONE": "#9a9993"}
MARKER = {"LRU": "o", "UniCache": "s", "OPT": "^", "NONE": "."}
TRACES, SPLITS = ["T1", "T2", "T3"], ["tune", "eval"]
POLICIES = ["LRU", "UniCache", "OPT"]


def label(config):
    model, eng = config.split("/")
    name = {"a100-3b": "A100-3B", "a100-8b": "A100-8B"}.get(model, model)
    parts = eng.split("-")
    s = f"{name}, cap {parts[0][4:]}"
    if len(parts) > 1:
        s += f", {parts[1][6:]} blocks"
    return s


def load(config):
    rows = [r for r in csv.DictReader(open(OUT / "load-sweep.csv")) if r["config"] == config]
    for r in rows:
        for k in ("load", "qttft_mean_s", "qttft_p50_s", "qttft_p90_s", "qttft_p99_s", "hit_ratio"):
            r[k] = float(r[k])
    cap = [r for r in csv.DictReader(open(OUT / "capacity.csv")) if r["config"] == config]
    return rows, cap


def series(rows, trace, split, pol):
    g = sorted((r for r in rows if r["trace"] == trace and r["split"] == split
                and r["policy"] == pol), key=lambda r: r["load"])
    return g


def present(rows):
    traces = [t for t in TRACES if any(r["trace"] == t for r in rows)]
    splits = [s for s in SPLITS + ["full"] if any(r["split"] == s for r in rows)]
    return traces, splits


def grid(rows, title, plot_cell, ylabel, logy=False):
    traces, splits = present(rows)
    fig, axes = plt.subplots(len(traces), len(splits), figsize=(5.2 * len(splits), 3.3 * len(traces)),
                             squeeze=False, sharex="row")
    for i, t in enumerate(traces):
        for j, s in enumerate(splits):
            ax = axes[i][j]
            plot_cell(ax, t, s)
            ax.set_title(f"T#{t[1:]} {s}", fontsize=10)
            if logy:
                ax.set_yscale("log")
            ax.grid(True, which="major", color="#e4e3df", lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if i == len(traces) - 1:
                ax.set_xlabel("Load (× trace arrival rate)")
            if j == 0:
                ax.set_ylabel(ylabel)
    fig.suptitle(title, fontsize=12)
    return fig, axes


def hollow_entry(rows):
    """Legend entry for hollow (non-converged) OPT markers, only if any exist."""
    if all(r["opt_converged"] == "True" for r in rows if r["policy"] == "OPT"):
        return []
    return [Line2D([], [], marker="^", color=COLOR["OPT"], mfc="white", lw=0,
                   label="OPT not converged")]


def legend(fig, policies, extra=()):
    handles = [Line2D([], [], color=COLOR[p], marker=MARKER[p], lw=2 if p != "NONE" else 1,
                      label="UniCache (SimpleHYBRID)" if p == "UniCache" else
                      "NONE (no caching)" if p == "NONE" else "OPT (refined)" if p == "OPT" else p)
               for p in policies] + list(extra)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))


def opt_points(ax, g, y):
    """Filled markers for converged OPT, hollow for not converged."""
    for r in g:
        conv = r["opt_converged"] == "True"
        ax.plot(r["load"], y(r), MARKER["OPT"], ms=6, color=COLOR["OPT"],
                mfc=COLOR["OPT"] if conv else "white", mew=1.5, zorder=4)


def qttft_fig(rows, config, col, name, fname):
    def cell(ax, t, s):
        for pol in ["NONE"] + POLICIES:
            g = series(rows, t, s, pol)
            if not g:
                continue
            xs, ys = [r["load"] for r in g], [max(r[col], 1e-3) for r in g]
            if pol == "NONE":
                ax.plot(xs, ys, color=COLOR[pol], lw=1, marker=".", zorder=1)
            elif pol == "OPT":
                ax.plot(xs, ys, color=COLOR[pol], lw=2, zorder=3)
                opt_points(ax, g, lambda r: max(r[col], 1e-3))
            else:
                ax.plot(xs, ys, color=COLOR[pol], lw=2, marker=MARKER[pol], ms=5, zorder=2)
        ax.axhline(0.5, color="#52514e", ls="--", lw=1)
    fig, _ = grid(rows, f"{name} QTTFT vs load ({label(config)}; dashed: 0.5 s)", cell,
                  f"{name} QTTFT (s, log)", logy=True)
    legend(fig, POLICIES + ["NONE"], hollow_entry(rows))
    fig.savefig(FIG / fname, dpi=200)
    plt.close(fig)


def ratio_fig(rows, config):
    ratios = []

    def cell(ax, t, s):
        lru = {r["load"]: r["qttft_mean_s"] for r in series(rows, t, s, "LRU")}
        stage2 = sorted(r["load"] for r in series(rows, t, s, "UniCache"))
        queued = [k for k in stage2 if lru.get(k, 0) > 0.5]
        if queued:  # shade from the first queueing load to the end of the dense grid
            ax.axvspan(queued[0] - 0.06, stage2[-1] + 0.06, color="#f0efe9", zorder=0)
        for pol in ["UniCache", "OPT"]:
            g = [r for r in series(rows, t, s, pol) if r["load"] in lru]
            if not g:
                continue
            xs = [r["load"] for r in g]
            ys = [r["qttft_mean_s"] / lru[r["load"]] for r in g]
            ratios.extend(ys)
            ax.plot(xs, ys, color=COLOR[pol], lw=2, marker=None if pol == "OPT" else MARKER[pol], ms=5)
            if pol == "OPT":
                opt_points(ax, g, lambda r: r["qttft_mean_s"] / lru[r["load"]])
        ax.axhline(1.0, color="#52514e", ls="--", lw=1)
    fig, axes = grid(rows, f"Mean QTTFT relative to LRU at the same load ({label(config)})", cell,
                     "Mean QTTFT / LRU")
    lo = min(ratios) - 0.05 if ratios else 0
    for ax in axes.flat:
        ax.set_ylim(lo, 1.05)
    legend(fig, ["UniCache", "OPT"], hollow_entry(rows) + [
        plt.Rectangle((0, 0), 1, 1, color="#f0efe9", label="LRU mean QTTFT > 0.5 s")])
    fig.savefig(FIG / "ratio-vs-load.png", dpi=200)
    plt.close(fig)


def hit_fig(rows, config):
    def cell(ax, t, s):
        for pol in POLICIES:
            g = series(rows, t, s, pol)
            if not g:
                continue
            xs, ys = [r["load"] for r in g], [100 * r["hit_ratio"] for r in g]
            ax.plot(xs, ys, color=COLOR[pol], lw=2, marker=None if pol == "OPT" else MARKER[pol], ms=5)
            if pol == "OPT":
                opt_points(ax, g, lambda r: 100 * r["hit_ratio"])
    fig, _ = grid(rows, f"Token-weighted hit ratio vs load ({label(config)})", cell, "Hit ratio (%)")
    legend(fig, POLICIES, hollow_entry(rows))
    fig.savefig(FIG / "hit-ratio-vs-load.png", dpi=200)
    plt.close(fig)


def capacity_fig(cap, config):
    units = [(t, s) for t in TRACES for s in SPLITS + ["full"]
             if any(r["trace"] == t and r["split"] == s for r in cap)]
    get = lambda t, s, p: next((r for r in cap if r["trace"] == t and r["split"] == s
                                and r["policy"] == p), None)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    width = 0.26
    for k, pol in enumerate(POLICIES):
        for i, (t, s) in enumerate(units):
            r, lru = get(t, s, pol), get(t, s, "LRU")
            if r is None:
                continue
            v = float(r["capacity_at_0p5s"])
            x = i + (k - 1) * width
            hollow = r["capacity_bound"] == "lower_bound"
            ax.bar(x, v, width * 0.92, color="white" if hollow else COLOR[pol],
                   edgecolor=COLOR[pol], lw=1.5, hatch="//" if hollow else None)
            ax.text(x, v, f"{v:.2f}{'+' if hollow else ''}", ha="center", va="bottom", fontsize=7,
                    color="#0b0b0b")
            if pol != "LRU" and lru:
                gain = (v / float(lru["capacity_at_0p5s"]) - 1) * 100
                x2 = i + (k - 1.5) * width
                ax2.bar(x2, gain, width * 0.92, color=COLOR[pol])
                ax2.text(x2, gain, f"{gain:.1f}", ha="center", va="bottom", fontsize=7, color="#0b0b0b")
    names = [f"T#{t[1:]} {s}" for t, s in units]
    ax.set_xticks(range(len(units)), names)
    ax.set_ylabel("Load where mean QTTFT = 0.5 s (×)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
    ax.set_title("Capacity at a 0.5 s mean-QTTFT target", fontsize=10)
    ax2.set_xticks(range(len(units)), names, rotation=30, ha="right")
    ax2.set_ylabel("Capacity gain over LRU (%)")
    ax2.set_title("Same, relative to LRU", fontsize=10)
    for a in (ax, ax2):
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.grid(True, axis="y", color="#e4e3df", lw=0.6)
        a.set_axisbelow(True)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOR[p],
                                     label="UniCache (SimpleHYBRID)" if p == "UniCache" else
                                     "OPT (refined)" if p == "OPT" else p) for p in POLICIES],
              frameon=False, ncol=3, loc="upper left")
    fig.suptitle(f"Capacity ({label(config)}); interpolated on log QTTFT between bracketing loads",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "capacity.png", dpi=200)
    plt.close(fig)


def main():
    global FIG
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=MAIN)
    a = p.parse_args()
    FIG = OUT / "figures" if a.config == MAIN else OUT / "figures" / a.config.replace("/", "-")
    FIG.mkdir(parents=True, exist_ok=True)
    rows, cap = load(a.config)
    qttft_fig(rows, a.config, "qttft_mean_s", "Mean", "qttft-vs-load.png")
    ratio_fig(rows, a.config)
    hit_fig(rows, a.config)
    capacity_fig(cap, a.config)
    qttft_fig(rows, a.config, "qttft_p90_s", "p90", "p90-vs-load.png")
    qttft_fig(rows, a.config, "qttft_p99_s", "p99", "p99-vs-load.png")
    print(f"figures -> {FIG}")


if __name__ == "__main__":
    main()
