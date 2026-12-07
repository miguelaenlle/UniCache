#!/usr/bin/env python3
"""Slide 8 (5.50 x 4.32 in, 300 dpi, Calibri + Courier New >= 16 pt):
1. Top: 3-Trace Mean E2E Latency Table (T#1, T#2, T#3)
2. Middle Card: Literal 4 Rust File Tabs ([pool.rs] [backend.rs] [g1.rs] [core.rs]) + Rust code + '+237 LOC' badge
3. Bottom Card: Single Python File Tab ([policy.py — 60 LOC]) + Clean Python code + 'Ablator -60%' badge"""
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
RED     = "#DC2626"
EMERALD = "#047857"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#475569", lw=1.4, r=0.05, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(p)


def main():
    W, H = 5.50, 4.32
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # ==========================================================================
    # TOP: 3-Trace Held-Out Mean E2E Latency vs. LRU (y = 3.04 .. 4.30)
    # ==========================================================================
    rbox(ax, 0.03, 3.04, 5.44, 1.25, fc="#F8FAFC", ec="#CBD5E1", lw=1.3, r=0.05)

    ax.text(0.15, 4.09, "AISim E2E vs. LRU", va="center", ha="left",   fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax.text(2.24, 4.09, "T#1",              va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax.text(2.94, 4.09, "T#2",              va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax.text(3.64, 4.09, "T#3",              va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax.text(4.70, 4.09, "Code Size",        va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax.plot([0.11, 5.39], [3.91, 3.91], color="#94A3B8", lw=1.2, zorder=4)

    ax.text(0.15, 3.68, "Full-Engine", va="center", ha="left",   fontsize=16, fontweight="bold", color=RED, zorder=4)
    ax.text(2.24, 3.68, "-32%",        va="center", ha="center", fontsize=16, fontweight="bold", color=INK, zorder=4)
    ax.text(2.94, 3.68, "-25%",        va="center", ha="center", fontsize=16, fontweight="bold", color=INK, zorder=4)
    ax.text(3.64, 3.68, "-11%",        va="center", ha="center", fontsize=16, fontweight="bold", color=INK, zorder=4)
    ax.text(4.70, 3.68, "237 LOC",     va="center", ha="center", fontsize=16, fontweight="bold", color=RED, zorder=4)

    rbox(ax, 0.08, 3.10, 5.34, 0.38, fc="#ECFDF5", ec=EMERALD, lw=1.1, r=0.04, z=3)
    ax.text(0.15, 3.29, "Ours (Hook)", va="center", ha="left",   fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax.text(2.24, 3.29, "-34%",        va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax.text(2.94, 3.29, "-27%",        va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax.text(3.64, 3.29, "-12%",        va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax.text(4.70, 3.29, "65 LOC",      va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)

    # ==========================================================================
    # MIDDLE CARD: 4 Literal Rust File Tabs + Rust Internals (y = 1.54 .. 2.94)
    # ==========================================================================
    # 4 distinct Rust file header tabs sitting right atop the card!
    rust_tabs = [
        (0.05, 1.18, "pool.rs",    "#FEE2E2", RED),
        (1.28, 1.44, "backend.rs", "#FEF2F2", "#B91C1C"),
        (2.77, 1.24, "g1_mgr.rs",  "#FEF2F2", "#B91C1C"),
        (4.06, 1.12, "core.rs",    "#FEF2F2", "#B91C1C"),
    ]
    for tx, tw, tname, tfc, tec in rust_tabs:
        rbox(ax, tx, 2.56, tw, 0.36, fc=tfc, ec=tec, lw=1.3, r=0.04, z=3)
        ax.text(tx + tw / 2, 2.74, tname, va="center", ha="center",
                fontsize=16, fontweight="bold", color="#7F1D1D", zorder=5)

    rbox(ax, 0.03, 1.54, 5.44, 1.06, fc="#FEF2F2", ec=RED, lw=1.5, r=0.05, z=4)
    code_rust = (
        "unlink_inactive(id);\n"
        "let p = links_mut(id);\n"
        "lease.writes = None;"
    )
    ax.text(0.14, 2.06, code_rust, va="center", fontfamily="Courier New",
            fontsize=16, fontweight="bold", color="#7F1D1D", linespacing=1.13, zorder=5)

    rbox(ax, 3.48, 1.65, 1.90, 0.84, fc="#FFFFFF", ec=RED, lw=1.3, r=0.05, z=5)
    ax.text(4.43, 2.23, "4 Rust files", va="center", ha="center", fontsize=16, fontweight="bold", color=RED, zorder=6)
    ax.text(4.43, 1.89, "Sim-only fork", va="center", ha="center", fontsize=16, fontweight="bold", color=INK, zorder=6)

    # ==========================================================================
    # BOTTOM CARD: 1 Single policy.py File Tab + Clean Hook (y = 0.03 .. 1.43)
    # ==========================================================================
    rbox(ax, 0.05, 1.05, 2.86, 0.36, fc="#D1FAE5", ec=EMERALD, lw=1.4, r=0.04, z=3)
    ax.text(1.48, 1.23, "policy.py (60 LOC, 9-tr)", va="center", ha="center",
            fontsize=16, fontweight="bold", color="#064E3B", zorder=5)

    rbox(ax, 0.03, 0.03, 5.44, 1.06, fc="#ECFDF5", ec=EMERALD, lw=1.6, r=0.05, z=4)
    code_py = (
        "# Evict out; keep sess\n"
        "tier = (1-out)+(turn>1)\n"
        "prio = arr - bonus"
    )
    ax.text(0.14, 0.55, code_py, va="center", fontfamily="Courier New",
            fontsize=16, fontweight="bold", color="#064E3B", linespacing=1.13, zorder=5)

    rbox(ax, 3.48, 0.14, 1.90, 0.84, fc="#FFFFFF", ec=EMERALD, lw=1.3, r=0.05, z=5)
    ax.text(4.43, 0.72, "Ablator: -60%", va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=6)
    ax.text(4.43, 0.38, "vLLM GPU-ready", va="center", ha="center", fontsize=16, fontweight="bold", color=INK, zorder=6)

    fig.savefig(OUT / "slide8_interpretability.png", dpi=300)
    plt.close(fig)
    print("Saved file-tab slide8_interpretability.png!")


if __name__ == "__main__":
    main()
