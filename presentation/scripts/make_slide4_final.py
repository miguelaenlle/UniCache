#!/usr/bin/env python3
"""Render Slide 4 right-hand System Workflow Diagram (4.58 x 4.32 in, 300 dpi, all text >= 16 pt Calibri)
matching the exact numbered workflow on the left:
1. Calibrate & Split (1 GH200 sweep -> 140x AISim; Tune vs Held-Out)
2. 3-Role Team (30 trials, 1h): (a) Researcher 6x <-> (b) Blind Auditor [x4] -> (c) Ablator (last 6x -> 60 LOC)
3. Guarded Eval (AST + Mean E2E + p99 <= 1.1x LRU)
4. Live Online Loop (6h Drift -> Steps 2-3 -> Shadow Gate -> vLLM Swap)"""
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
SOFT    = "#F8FAFC"
BORDER  = "#CBD5E1"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#475569", lw=1.5, r=0.07, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(p)


def main():
    W, H = 4.58, 4.32
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ==========================================================================
    # ROW 1 (y = 3.44 .. 4.26, h = 0.82): 1. Calibrate & Split
    # ==========================================================================
    rbox(ax, 0.04, 3.44, 4.50, 0.82, fc=BSOFT, ec=BLUE, lw=1.5, r=0.08, z=2)
    ax.text(0.16, 4.00, "1. Offline Setup & Trace Split",
            fontsize=16, fontweight="bold", color=BLUE, va="center", zorder=4)
    ax.text(0.16, 3.64, "GH200 fit → 140× AISim  ·  Tune | Held-Out",
            fontsize=16, fontweight="bold", color=INK, va="center", zorder=4)

    # ==========================================================================
    # ROW 2 LEFT (x = 0.04 .. 2.38, y = 1.24 .. 3.28, w = 2.34, h = 2.04): 2. Team
    # ==========================================================================
    rbox(ax, 0.04, 1.24, 2.34, 2.04, fc=GSOFT, ec=EMERALD, lw=1.6, r=0.08, z=2)
    ax.text(1.21, 3.04, "2. Team (30×, 1h)",
            fontsize=16, fontweight="bold", color=EMERALD, ha="center", va="center", zorder=4)

    # 2a <-> 2b cycle box
    rbox(ax, 0.13, 2.08, 2.16, 0.74, fc="#FFFFFF", ec=EMERALD, lw=1.2, r=0.06, z=3)
    ax.text(1.21, 2.60, "2a. Researcher (6×)",
            fontsize=16, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(1.21, 2.27, "↔ 2b. Auditor (×4)",
            fontsize=16, fontweight="bold", color=AMBER, ha="center", va="center", zorder=4)

    # Down arrow to 2c
    ax.text(1.21, 1.93, "↓", fontsize=16, fontweight="bold", color=EMERALD, ha="center", va="center", zorder=4)

    # 2c Ablator box
    rbox(ax, 0.13, 1.34, 2.16, 0.46, fc="#FFFFFF", ec=BLUE, lw=1.2, r=0.06, z=3)
    ax.text(1.21, 1.57, "2c. Ablator (last 6×)",
            fontsize=16, fontweight="bold", color=BLUE, ha="center", va="center", zorder=4)

    # ==========================================================================
    # CENTER ARROWS (x = 2.38 .. 2.86)
    # ==========================================================================
    ax.annotate("", xy=(2.82, 2.50), xytext=(2.42, 2.50),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", lw=2.0, color=NAVY), zorder=5)
    ax.annotate("", xy=(2.42, 2.06), xytext=(2.82, 2.06),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", lw=2.0, color=RED), zorder=5)

    # ==========================================================================
    # ROW 2 RIGHT (x = 2.86 .. 4.54, y = 1.24 .. 3.28, w = 1.68, h = 2.04): 3. Eval
    # ==========================================================================
    rbox(ax, 2.86, 1.24, 1.68, 2.04, fc=RSOFT, ec=RED, lw=1.6, r=0.08, z=2)
    ax.text(3.70, 3.04, "3. AISim Gate",
            fontsize=16, fontweight="bold", color=RED, ha="center", va="center", zorder=4)
    ax.text(3.70, 2.54, "Tune Replay",
            fontsize=16, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(3.70, 2.12, "Smooth E2E",
            fontsize=16, fontweight="bold", color=EMERALD, ha="center", va="center", zorder=4)
    ax.text(3.70, 1.62, "p99 ≤ 1.1×",
            fontsize=16, fontweight="bold", color=RED, ha="center", va="center", zorder=4)

    # ==========================================================================
    # ROW 3 (y = 0.06 .. 1.08, h = 1.02): 4. Live Online Loop
    # ==========================================================================
    rbox(ax, 0.04, 0.06, 4.50, 1.02, fc=ASOFT, ec=AMBER, lw=1.5, r=0.08, z=2)
    ax.text(0.16, 0.82, "4. Live vLLM Deployment & Online Adaptation",
            fontsize=16, fontweight="bold", color=AMBER, va="center", zorder=4)
    ax.text(0.16, 0.36, "6h Drift → Steps 2–3 → Shadow ≤1.1× → Swap",
            fontsize=16, fontweight="bold", color=INK, va="center", zorder=4)

    out_p = OUT / "slide4_arch.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
