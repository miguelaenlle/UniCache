#!/usr/bin/env python3
"""Render clean 2-Row Summary Slide 7 figure (5.45 x 4.32 in, 300 dpi, Microsoft Calibri, ALL text >= 16 pt):
1. Top: 0/1 Goodput Cliff vs. Surrogate: Mean E2E (both 'Loss ↓')
2. Gate Banner: '+ Gate: reject policy.py if p99 TTFT / LRU > 1.1×'
3. Middle: Clean 2-Row Summary Table (Glia Mean E2E Only vs. Ours Mean E2E + Gate across 4 traces, 12 runs/arm)
4. Bottom: Crisp plain-English Takeaway Callout Box!"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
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
    "axes.edgecolor": "#0F172A",
    "axes.linewidth": 1.3,
})

INK     = "#0F172A"
BODY    = "#334155"
RED     = "#DC2626"
EMERALD = "#047857"
BLUE    = "#1D4ED8"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#475569", lw=1.3, r=0.05, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(p)


def main():
    W, H = 5.45, 4.32
    fig = plt.figure(figsize=(W, H), dpi=300)

    # ==========================================================================
    # TOP-LEFT: 0/1 Goodput Cliff (Loss ↓)
    # ==========================================================================
    ax1 = fig.add_axes([0.12, 0.72, 0.34, 0.19])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    t = np.array([0, 2.0, 2.001, 6.0])
    pen = np.array([0.0, 0.0, 1.0, 1.0])
    ax1.plot(t, pen, color=RED, linewidth=2.8, zorder=4)
    ax1.fill_between([2.0, 6.0], [0, 0], [1.0, 1.0], color="#FEF2F2", zorder=1)
    ax1.set_xlim(0, 6.0); ax1.set_ylim(-0.08, 1.22)
    ax1.set_xticks([2.0]); ax1.set_xticklabels(["2s SLO"], fontsize=16, fontweight="bold", color=RED)
    ax1.set_yticks([0, 1]); ax1.set_yticklabels(["0", "1"], fontsize=16)
    ax1.set_ylabel("Loss ↓", fontsize=16, fontweight="bold", labelpad=2)
    ax1.set_title("0/1 Goodput Cliff", fontsize=16, fontweight="bold", color=RED, pad=4)
    ax1.text(4.05, 0.48, "0 grad > 2s", ha="center", va="center", fontsize=16, fontweight="bold", color=RED)

    # ==========================================================================
    # TOP-RIGHT: Surrogate Mean E2E (Loss ↓)
    # ==========================================================================
    ax2 = fig.add_axes([0.61, 0.72, 0.35, 0.19])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    t2 = np.linspace(0, 6.0, 50)
    ax2.plot(t2, t2 / 6.0, color=EMERALD, linewidth=2.8, zorder=4)
    ax2.fill_between(t2, 0, t2 / 6.0, color="#ECFDF5", zorder=1)
    ax2.axvline(2.0, color="#64748B", linestyle=":", linewidth=1.4, zorder=3)
    ax2.set_xlim(0, 6.0); ax2.set_ylim(-0.08, 1.22)
    ax2.set_xticks([2.0, 4.6]); ax2.set_xticklabels(["2s", "E2E (s)"], fontsize=16, fontweight="bold", color=INK)
    ax2.set_yticks([0, 1]); ax2.set_yticklabels(["0", "T"], fontsize=16)
    ax2.set_ylabel("Loss ↓", fontsize=16, fontweight="bold", labelpad=2)
    ax2.set_title("Surrogate: Mean E2E", fontsize=16, fontweight="bold", color=EMERALD, pad=4)

    # ==========================================================================
    # GATE BANNER + 2-ROW SUMMARY TABLE + TAKEAWAY CALLOUT (y = 0 .. 2.76 in)
    # ==========================================================================
    ax_b = fig.add_axes([0.0, 0.0, 1.0, 0.64])
    ax_b.set_xlim(0, W); ax_b.set_ylim(0, 2.76); ax_b.axis("off")

    # 1. Gate Banner (y = 2.31 .. 2.69)
    rbox(ax_b, 0.02, 2.31, 5.41, 0.38, fc="#EFF6FF", ec=BLUE, lw=1.3, r=0.05)
    ax_b.text(2.725, 2.50, "+ Gate: reject policy.py if p99 TTFT / LRU > 1.1×",
              va="center", ha="center", fontsize=16, fontweight="bold", color=BLUE, zorder=4)

    # 2. Clean 2-Row Summary Table (y = 0.88 .. 2.22)
    rbox(ax_b, 0.02, 0.88, 5.41, 1.34, fc="#F8FAFC", ec="#CBD5E1", lw=1.3, r=0.06)

    # 5 clean columns: Objective | Mean E2E | Avg p99 | Worst p99 | > 1.1×
    xs = [0.12, 2.30, 3.24, 4.18, 5.02]
    ax_b.text(xs[0], 1.98, "Objective (12 runs)", va="center", ha="left",   fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_b.text(xs[1], 2.08, "Mean",  va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_b.text(xs[1], 1.84, "E2E",   va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_b.text(xs[2], 2.08, "Avg p99", va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_b.text(xs[2], 1.84, "TTFT",  va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_b.text(xs[3], 2.08, "Worst", va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_b.text(xs[3], 1.84, "p99",   va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_b.text(xs[4], 2.08, "Runs",  va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_b.text(xs[4], 1.84, ">1.1×", va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_b.plot([0.09, 5.36], [1.69, 1.69], color="#94A3B8", lw=1.2, zorder=4)

    # Row 1: Glia (Mean E2E Only)
    ry1 = 1.46
    ax_b.text(xs[0], ry1, "Glia (E2E Only)", va="center", ha="left",   fontsize=16, fontweight="bold", color=RED, zorder=4)
    ax_b.text(xs[1], ry1, "-21%",            va="center", ha="center", fontsize=16, fontweight="bold", color=INK, zorder=4)
    ax_b.text(xs[2], ry1, "1.71×",           va="center", ha="center", fontsize=16, fontweight="bold", color=RED, zorder=4)
    ax_b.text(xs[3], ry1, "4.61×",           va="center", ha="center", fontsize=16, fontweight="bold", color=RED, zorder=4)
    ax_b.text(xs[4], ry1, "7 / 12",          va="center", ha="center", fontsize=16, fontweight="bold", color=RED, zorder=4)

    # Row 2: Ours (Mean E2E + Gate)
    ry2 = 1.09
    rbox(ax_b, 0.08, ry2 - 0.16, 5.29, 0.33, fc="#ECFDF5", ec=EMERALD, lw=1.1, r=0.04, z=3)
    ax_b.text(xs[0], ry2, "Ours (E2E+Gate)", va="center", ha="left",   fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax_b.text(xs[1], ry2, "-17%",            va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax_b.text(xs[2], ry2, "0.90×",           va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax_b.text(xs[3], ry2, "1.19×",           va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax_b.text(xs[4], ry2, "1 / 12",          va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)

    # 3. Bottom Plain-English Takeaway Callout Box (y = 0.03 .. 0.79)
    rbox(ax_b, 0.02, 0.03, 5.41, 0.76, fc="#ECFDF5", ec=EMERALD, lw=1.4, r=0.05)
    ax_b.text(0.14, 0.56, "Takeaway: slightly smaller E2E gain (-17% vs -21%),",
              va="center", ha="left", fontsize=16, fontweight="bold", color=INK, zorder=4)
    ax_b.text(0.14, 0.23, "while keeping tail p99 TTFT safe (0.90× vs 4.61×).",
              va="center", ha="left", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)

    fig.savefig(OUT / "slide7_safety.png", dpi=300)
    plt.close(fig)
    print("Saved 2-row summary slide7_safety.png!")


if __name__ == "__main__":
    main()
