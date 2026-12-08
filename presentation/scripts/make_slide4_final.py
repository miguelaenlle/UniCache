#!/usr/bin/env python3
"""Render clean Slide 4 System Design diagram showing how we achieve:
1. Interpretability (3-Role Team + ~60-LOC Python Hook + Ablator)
2. Safety (AST Gate + Smooth Mean E2E + Hard 1.1x p99 TTFT Gate)
3. Online Practicality (One-Time GH200 Calibration -> 140x AISim + Live Drift/Shadow Hot-Swap)
Dimensions: 6.05 x 4.32 in, 300 dpi, all text >= 16 pt Calibri."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

CALIBRI_DIR = Path("/Applications/Microsoft Outlook.app/Contents/Resources/DFonts")
for fp in CALIBRI_DIR.glob("*.ttf"):
    font_manager.fontManager.addfont(str(fp))

OUT = Path("/Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e/scratch/slide_figs")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Calibri",
    "font.size": 16,
    "figure.facecolor": "#FFFFFF",
})

INK     = "#0F172A"
BODY    = "#334155"
NAVY    = "#1E3A5F"
BLUE    = "#1D4ED8"
BSOFT   = "#EFF6FF"
EMERALD = "#047857"
GSOFT   = "#ECFDF5"
RED     = "#DC2626"
RSOFT   = "#FEF2F2"
AMBER   = "#B45309"
ASOFT   = "#FFFBEB"
BORDER  = "#CBD5E1"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#475569", lw=1.5, r=0.08, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(p)


def main():
    W, H = 6.05, 4.32
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ==========================================================================
    # LEFT CARD: 1. INTERPRETABILITY — 3-Role Team + Pruned Python Hook
    # x = 0.04 .. 2.52 (w = 2.48), y = 1.44 .. 4.26 (h = 2.82)
    # ==========================================================================
    rbox(ax, 0.04, 1.44, 2.48, 2.82, fc=GSOFT, ec=EMERALD, lw=1.6, r=0.09, z=2)
    ax.text(1.28, 3.98, "1. Interpretability",
            fontsize=16.5, fontweight="bold", color=EMERALD, ha="center", va="center", zorder=4)

    rbox(ax, 0.14, 3.14, 2.28, 0.56, fc="#FFFFFF", ec=EMERALD, lw=1.2, r=0.06, z=3)
    ax.text(1.28, 3.42, "1. Researcher: Hook",
            fontsize=16, fontweight="bold", color=INK, ha="center", va="center", zorder=4)

    rbox(ax, 0.14, 2.38, 2.28, 0.56, fc="#FFFFFF", ec="#EA580C", lw=1.2, r=0.06, z=3)
    ax.text(1.28, 2.66, "2. Auditor: Blind p99",
            fontsize=16, fontweight="bold", color=INK, ha="center", va="center", zorder=4)

    rbox(ax, 0.14, 1.60, 2.28, 0.58, fc="#FFFFFF", ec=BLUE, lw=1.2, r=0.06, z=3)
    ax.text(1.28, 1.89, "3. Ablator: -60% LOC",
            fontsize=16, fontweight="bold", color=BLUE, ha="center", va="center", zorder=4)

    # ==========================================================================
    # CENTER ARROWS (x = 2.52 .. 3.56, width = 1.04, center = 3.04)
    # ==========================================================================
    ax.text(3.04, 3.34, "policy.py",
            fontsize=16, fontweight="bold", color=NAVY, ha="center", va="center", zorder=5)
    ax.annotate("", xy=(3.50, 3.04), xytext=(2.58, 3.04),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=2.0, color=NAVY), zorder=5)
    ax.annotate("", xy=(2.58, 2.60), xytext=(3.50, 2.60),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=2.0, color=BLUE), zorder=5)
    ax.text(3.04, 2.28, "metrics",
            fontsize=16, fontweight="bold", color=BLUE, ha="center", va="center", zorder=5)

    # ==========================================================================
    # TOP-RIGHT CARD: 3a. FAST CALIBRATED SIMULATOR
    # x = 3.56 .. 6.01 (w = 2.45), y = 2.96 .. 4.26 (h = 1.30)
    # ==========================================================================
    rbox(ax, 3.56, 2.96, 2.45, 1.30, fc=BSOFT, ec=BLUE, lw=1.6, r=0.09, z=2)
    ax.text(3.68, 3.98, "3a. Fast Sim (140×)",
            fontsize=16.5, fontweight="bold", color=BLUE, va="center", zorder=4)
    ax.text(3.68, 3.56, "1 GH200 sweep",
            fontsize=16, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(3.68, 3.20, "±1.8 pp of real GPU",
            fontsize=16, color=BODY, va="center", zorder=4)

    # ==========================================================================
    # MID-RIGHT CARD: 2. TAIL-LATENCY SAFETY
    # x = 3.56 .. 6.01 (w = 2.45), y = 1.44 .. 2.82 (h = 1.38)
    # ==========================================================================
    rbox(ax, 3.56, 1.44, 2.45, 1.38, fc=RSOFT, ec=RED, lw=1.6, r=0.09, z=2)
    ax.text(3.68, 2.54, "2. Tail Safety",
            fontsize=16.5, fontweight="bold", color=RED, va="center", zorder=4)
    ax.text(3.68, 2.12, "AST + smooth E2E",
            fontsize=16, fontweight="bold", color=INK, va="center", zorder=4)
    ax.text(3.68, 1.72, "p99 ≤ 1.1× LRU gate",
            fontsize=16, fontweight="bold", color=RED, va="center", zorder=4)

    # ==========================================================================
    # BOTTOM FULL-WIDTH CARD: 3b. LIVE ONLINE DEPLOYMENT LOOP
    # x = 0.04 .. 6.01 (w = 5.97), y = 0.06 .. 1.28 (h = 1.22)
    # ==========================================================================
    rbox(ax, 0.04, 0.06, 5.97, 1.22, fc=ASOFT, ec=AMBER, lw=1.6, r=0.09, z=2)
    ax.text(0.18, 1.00, "3b. Live Online Deployment (Zero Serving Downtime)",
            fontsize=16.5, fontweight="bold", color=AMBER, va="center", zorder=4)

    pills = [
        (0.16, 1.20, "vLLM Logs",    "#FFFFFF", BORDER,  INK),
        (1.60, 1.12, "6h Drift",     "#FFFFFF", AMBER,   INK),
        (2.96, 1.48, "Shadow ≤1.1×", "#FFFFFF", RED,     RED),
        (4.68, 1.20, "Hot-Swap",     GSOFT,     EMERALD, EMERALD),
    ]
    arrows_x = [1.48, 2.84, 4.56]
    for px, pw, txt, pfc, pec, tcol in pills:
        rbox(ax, px, 0.22, pw, 0.50, fc=pfc, ec=pec, lw=1.3, r=0.06, z=3)
        ax.text(px + pw / 2, 0.47, txt, ha="center", va="center",
                fontsize=16, fontweight="bold", color=tcol, zorder=4)
    for ax_x in arrows_x:
        ax.text(ax_x, 0.47, "→", ha="center", va="center",
                fontsize=16.5, fontweight="bold", color=AMBER, zorder=4)

    out_p = OUT / "slide4_arch.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
