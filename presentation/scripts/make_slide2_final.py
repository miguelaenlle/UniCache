#!/usr/bin/env python3
"""Render Slide 2 right-hand figure with plain descriptive trace labels (5.46 x 3.55 in, 300 dpi, Calibri >= 16 pt)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

CALIBRI_DIR = Path("/Applications/Microsoft Outlook.app/Contents/Resources/DFonts")
for fp in CALIBRI_DIR.glob("*.ttf"):
    font_manager.fontManager.addfont(str(fp))

OUT = Path("/Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e/scratch/slide_figs")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Calibri",
    "font.size": 16,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#0F172A",
    "axes.linewidth": 1.4,
    "text.color": "#0F172A",
    "xtick.color": "#0F172A",
})

SLATE_LIGHT = "#CBD5E1"
SLATE_MID   = "#94A3B8"
BLUE        = "#1D4ED8"
EMERALD     = "#047857"
AMBER_DARK  = "#B45309"
PURPLE      = "#6D28D9"
INK         = "#0F172A"


def style_clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.yaxis.set_visible(False)
    ax.tick_params(axis="x", length=0, pad=4)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(5.46, 3.55), dpi=300)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.77, bottom=0.10, wspace=0.18, hspace=0.72)
    fig.suptitle("Goodput (%) Across Workloads — 4 Traces, 4 Winners",
                 fontsize=16.5, fontweight="bold", y=0.97, color=INK)

    panels = [
        ("Shared-Prefix Trace", [("LFU", 44), ("LRU", 55), ("UniCache", 64)], BLUE),
        ("Coding Trace",        [("UniCache", 44), ("LRU", 46), ("LFU", 51)],  EMERALD),
        ("Long-Output Trace",   [("LRU", 34), ("TaskAware", 37), ("Cont.", 45)], AMBER_DARK),
        ("Agentic Trace",       [("LFU", 38), ("UniCache", 40), ("LeCaR", 54)], PURPLE),
    ]

    for ax, (title, items, win_col) in zip(axes.flat, panels):
        style_clean_ax(ax)
        names = [x[0] for x in items]
        vals  = [x[1] for x in items]
        xs = np.array([0.0, 1.05, 2.15])
        colors = [SLATE_LIGHT, SLATE_MID, win_col]
        bars = ax.bar(xs, vals, width=0.62, color=colors, zorder=3)
        ax.set_xlim(-0.55, 2.75)
        ax.set_ylim(0, 92)
        ax.set_xticks(xs)
        ax.set_xticklabels(names, fontsize=16)
        ax.set_title(title, fontsize=16, fontweight="bold", pad=6, color=INK)
        for j, (b, v) in enumerate(zip(bars, vals)):
            col = win_col if j == 2 else "#334155"
            ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v}%",
                    ha="center", va="bottom", fontsize=16,
                    fontweight="bold" if j == 2 else "normal", color=col)

    out_p = OUT / "slide2_flipping.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
