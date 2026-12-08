#!/usr/bin/env python3
"""Render Slide 3 right-hand visual: 3-Requirement Production Triangle (3.40 x 3.44 in, 300 dpi, Calibri >= 16 pt)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Circle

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
MUTED   = "#64748B"
BORDER  = "#CBD5E1"
SOFT    = "#F8FAFC"
BLUE    = "#1D4ED8"
RED     = "#DC2626"
AMBER   = "#B45309"
EMERALD = "#047857"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=1.4, r=0.10, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(p)


def main():
    W, H = 3.32, 3.44
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Outer soft card
    rbox(ax, 0.03, 0.03, W - 0.06, H - 0.06, fc=SOFT, ec=BORDER, lw=1.4, r=0.12, z=1)

    # Card title
    ax.text(W / 2, 3.12, "3 Production Requirements",
            ha="center", va="center", fontsize=17.0, fontweight="bold", color=INK, zorder=4)

    # Triangle vertices
    top_v   = (1.66, 2.34)
    left_v  = (0.70, 0.86)
    right_v = (2.62, 0.86)
    center  = (1.66, 1.42)

    # Dashed triangle edges ("Pick-2" tension)
    xs = [top_v[0], left_v[0], right_v[0], top_v[0]]
    ys = [top_v[1], left_v[1], right_v[1], top_v[1]]
    ax.plot(xs, ys, linestyle=(0, (5, 4)), linewidth=2.0, color="#94A3B8", zorder=2)

    # Spokes connecting all 3 requirements to Center target
    for vx, vy in (top_v, left_v, right_v):
        ax.plot([vx, center[0]], [vy, center[1]], linewidth=2.0, color="#93C5FD", zorder=3)

    # Vertex circles
    for (vx, vy), col in [(top_v, AMBER), (left_v, RED), (right_v, EMERALD)]:
        c_outer = Circle((vx, vy), 0.115, facecolor="#FFFFFF", edgecolor=col, linewidth=2.4, zorder=5)
        c_inner = Circle((vx, vy), 0.065, facecolor=col, edgecolor="none", zorder=6)
        ax.add_patch(c_outer)
        ax.add_patch(c_inner)

    # Vertex labels (all >= 16 pt bold Calibri, non-overlapping)
    ax.text(top_v[0], 2.66, "1. Fast + Accurate",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color=INK, zorder=6)

    ax.text(0.77, 0.44, "2. Tail Safety",
            ha="center", va="center", fontsize=16.0, fontweight="bold", color=INK, zorder=6)

    ax.text(2.38, 0.44, "3. Interpretability",
            ha="center", va="center", fontsize=16.0, fontweight="bold", color=INK, zorder=6)

    # Center badge: Our System
    bw, bh = 1.46, 0.44
    rbox(ax, center[0] - bw / 2, center[1] - bh / 2, bw, bh,
         fc=BLUE, ec=BLUE, lw=1.5, r=0.20, z=7)
    ax.text(center[0], center[1], "Our Target",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color="#FFFFFF", zorder=8)

    out_path = OUT / "slide3_triangle.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
