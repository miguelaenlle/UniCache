#!/usr/bin/env python3
"""Regenerate Result figures (Slides 5, 6, 8, 9, 11) with plain listener-friendly workload names
instead of cryptic dataset IDs (T#1, T#2, T#3, Bailian, FreeInf, Chutes), keeping all numbers identical
and all fonts >= 16 pt Calibri / Courier New at 300 DPI."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch, FancyBboxPatch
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
    "ytick.color": "#0F172A",
})

SLATE_LIGHT = "#CBD5E1"
SLATE_MID   = "#94A3B8"
SLATE_DARK  = "#64748B"
BLUE        = "#1D4ED8"
EMERALD     = "#047857"
AMBER       = "#D97706"
RED         = "#DC2626"
INK         = "#0F172A"
BODY        = "#334155"


def style_clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.yaxis.set_visible(False)
    ax.tick_params(axis="x", length=0, pad=4)


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#475569", lw=1.4, r=0.05, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(p)


def build_overall_effectiveness():
    """slide5_main_eval.png (5.45 x 4.32 in)"""
    fig, axes = plt.subplots(2, 2, figsize=(5.45, 4.32), dpi=300)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.63, bottom=0.08, wspace=0.16, hspace=0.62)
    fig.suptitle("Held-Out Goodput (Rounded %, n=3)", fontsize=16.5, fontweight="bold", y=0.98, color=INK)

    h_row1 = [
        Patch(facecolor=SLATE_LIGHT, label="LRU"),
        Patch(facecolor=SLATE_DARK,  label="Best Static"),
        Patch(facecolor=AMBER,       label="Continuum"),
    ]
    h_row2 = [
        Patch(facecolor=EMERALD, label="Ours (3-Role Team)"),
        Patch(facecolor="#FFFFFF", edgecolor="#64748B", hatch="///", label="Evict Oracle (OPT)"),
    ]
    l1 = fig.legend(handles=h_row1, loc="upper center", bbox_to_anchor=(0.50, 0.92),
                    ncol=3, frameon=False, handlelength=0.85, handletextpad=0.3, columnspacing=0.9,
                    prop={"family": "Calibri", "size": 16, "weight": "bold"})
    fig.add_artist(l1)
    fig.legend(handles=h_row2, loc="upper center", bbox_to_anchor=(0.50, 0.83),
               ncol=2, frameon=False, handlelength=0.85, handletextpad=0.3, columnspacing=0.9,
               prop={"family": "Calibri", "size": 16, "weight": "bold"})

    panels = [
        ("Contended Chat (+3.9 pp)",  [62, 77, 76, 81, 90]),
        ("Coding Trace (+6.0 pp)",    [46, 51, 57, 63, 53]),
        ("Prod. Chat (+3.4 pp)",      [60, 62, 61, 66, 67]),
        ("Long-Output (+2.7 pp)",     [34, 37, 45, 48, 49]),
    ]

    for ax, (title, vals) in zip(axes.flat, panels):
        style_clean_ax(ax)
        xs = np.arange(5)
        cols = [SLATE_LIGHT, SLATE_DARK, AMBER, EMERALD, "#F8FAFC"]
        bars = ax.bar(xs, vals, width=0.66, color=cols, zorder=3)
        bars[4].set_edgecolor("#64748B")
        bars[4].set_linewidth(1.3)
        bars[4].set_hatch("///")

        ax.set_ylim(0, 118)
        ax.set_xticks(xs)
        ax.set_xticklabels(["LRU", "Best", "Cont", "Ours", "Orac"], fontsize=16)
        ax.set_title(title, fontsize=16, fontweight="bold", pad=5, color=INK)
        for j, (b, v) in enumerate(zip(bars, vals)):
            col = EMERALD if j == 3 else ("#475569" if j == 4 else "#334155")
            ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v}",
                    ha="center", va="bottom", fontsize=16,
                    fontweight="bold" if j == 3 else "normal", color=col)

    fig.savefig(OUT / "slide5_main_eval.png", dpi=300)
    plt.close(fig)


def build_interpretability_hook():
    """slide8_interpretability.png (5.50 x 4.32 in)"""
    W, H = 5.50, 4.32
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    rbox(ax, 0.03, 3.04, 5.44, 1.25, fc="#F8FAFC", ec="#CBD5E1", lw=1.3, r=0.05)

    ax.text(0.14, 4.09, "Mean E2E vs. LRU", va="center", ha="left",   fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax.text(2.14, 4.09, "Prefix",           va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax.text(2.88, 4.09, "Chat",             va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax.text(3.64, 4.09, "Decode",           va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax.text(4.74, 4.09, "Code Size",        va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax.plot([0.11, 5.39], [3.91, 3.91], color="#94A3B8", lw=1.2, zorder=4)

    ax.text(0.14, 3.68, "Full-Engine", va="center", ha="left",   fontsize=16, fontweight="bold", color=RED, zorder=4)
    ax.text(2.14, 3.68, "-32%",        va="center", ha="center", fontsize=16, fontweight="bold", color=INK, zorder=4)
    ax.text(2.88, 3.68, "-25%",        va="center", ha="center", fontsize=16, fontweight="bold", color=INK, zorder=4)
    ax.text(3.64, 3.68, "-11%",        va="center", ha="center", fontsize=16, fontweight="bold", color=INK, zorder=4)
    ax.text(4.74, 3.68, "237 LOC",     va="center", ha="center", fontsize=16, fontweight="bold", color=RED, zorder=4)

    rbox(ax, 0.08, 3.10, 5.34, 0.38, fc="#ECFDF5", ec=EMERALD, lw=1.1, r=0.04, z=3)
    ax.text(0.14, 3.29, "Ours (Hook)", va="center", ha="left",   fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax.text(2.14, 3.29, "-34%",        va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax.text(2.88, 3.29, "-27%",        va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax.text(3.64, 3.29, "-12%",        va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)
    ax.text(4.74, 3.29, "65 LOC",      va="center", ha="center", fontsize=16, fontweight="bold", color=EMERALD, zorder=4)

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


def build_joint_scope():
    """slide9_scope.png (5.45 x 4.32 in)"""
    fig, axes = plt.subplots(2, 2, figsize=(5.45, 4.32), dpi=300)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.69, bottom=0.09, wspace=0.16, hspace=0.62)
    fig.suptitle("Goodput Gain vs. LRU (+pp, n=3)", fontsize=16.5, fontweight="bold", y=0.98, color=INK)

    handles = [
        Patch(facecolor=SLATE_MID, label="Eviction-Only"),
        Patch(facecolor=AMBER,     label="Scheduling-Only"),
        Patch(facecolor=EMERALD,   label="Joint (Ours)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.91),
               ncol=3, frameon=False, handlelength=0.9, handletextpad=0.3, columnspacing=0.75,
               prop={"family": "Calibri", "size": 16, "weight": "bold"})

    panels = [
        ("Shared-Prefix Trace",    [8.6, 2.3, 10.9], False),
        ("Contended Chat (*p99)",  [15.5, 18.6, 19.4], True),
        ("Coding Trace",           [8.3, 12.3, 17.9], False),
        ("Agentic Trace",          [0.9, 5.5, 12.3], False),
    ]

    for ax, (title, vals, sched_breaks) in zip(axes.flat, panels):
        style_clean_ax(ax)
        xs = np.arange(3)
        cols = [SLATE_MID, AMBER, EMERALD]
        bars = ax.bar(xs, vals, width=0.58, color=cols, zorder=3)
        if sched_breaks:
            bars[1].set_hatch("//")
            bars[1].set_edgecolor(RED)
        ymax = max(vals) * 1.50
        ax.set_ylim(0, max(ymax, 16))
        ax.set_xticks(xs)
        ax.set_xticklabels(["Evict", "Sched", "Joint"], fontsize=16)
        ax.set_title(title, fontsize=16, fontweight="bold", pad=6, color=INK)
        for j, (b, v) in enumerate(zip(bars, vals)):
            lbl = f"+{v:.1f}" + ("*" if (sched_breaks and j == 1) else "")
            col = EMERALD if j == 2 else (RED if (sched_breaks and j == 1) else "#334155")
            ax.text(b.get_x() + b.get_width()/2, v + ymax * 0.04, lbl,
                    ha="center", va="bottom", fontsize=16,
                    fontweight="bold" if j == 2 else "normal", color=col)

    fig.savefig(OUT / "slide9_scope.png", dpi=300)
    plt.close(fig)


def build_calibrated_sim_gh200():
    """slide6_gh200.png (5.45 x 4.32 in)"""
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(5.45, 4.32), dpi=300, gridspec_kw={"height_ratios": [1.0, 1.48]}
    )
    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.10, hspace=0.72)

    fig.text(0.50, 0.955, "Contended Chat on GH200: Untuned vs. Calibrated",
             ha="center", va="center", fontsize=16, fontweight="bold", color=INK)

    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    ys = np.array([1, 0])
    gpu_gains = [27.1, 32.1]
    ax_top.barh(ys, gpu_gains, height=0.58, color=[AMBER, EMERALD], zorder=3)
    ax_top.set_yticks(ys)
    ax_top.set_yticklabels(["Untuned Sim", "Calibrated"], fontsize=16, fontweight="bold")
    ax_top.tick_params(axis="y", length=0, pad=6)
    ax_top.xaxis.set_visible(False)
    ax_top.set_xlim(0, 82)
    pos_t = ax_top.get_position()
    ax_top.set_position([0.27, pos_t.y0, 0.71, pos_t.height])

    ax_top.text(27.1 + 1.2, 1, "+27 pp GPU (-39% lat)", va="center", ha="left",
                fontsize=16, fontweight="bold", color="#B45309")
    ax_top.text(32.1 + 1.2, 0, "+32 pp GPU (-43% lat)", va="center", ha="left",
                fontsize=16, fontweight="bold", color=EMERALD)

    style_clean_ax(ax_bot)
    fig.text(0.50, 0.505, "Single-Policy Transfer: AISim vs. GH200 (+pp)",
             ha="center", va="center", fontsize=16, fontweight="bold", color=INK)
    handles = [
        Patch(facecolor=BLUE,    label="Calibrated AISim"),
        Patch(facecolor=EMERALD, label="Physical GH200 GPU"),
    ]
    ax_bot.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 1.18),
                  ncol=2, frameon=False, handlelength=0.95, handletextpad=0.35, columnspacing=1.1,
                  prop={"family": "Calibri", "size": 16, "weight": "bold"})

    groups = ["Chat-Tm", "Chat-Ev", "Coding", "Prefix", "Decode*"]
    sim_v  = [28, 18, 12, 12, 17]
    gpu_v  = [32, 19, 14, 12, 2]
    xs = np.arange(len(groups))
    w = 0.36
    b1 = ax_bot.bar(xs - w/2, sim_v, width=w, color=BLUE, zorder=3)
    b2 = ax_bot.bar(xs + w/2, gpu_v, width=w, color=EMERALD, zorder=3)
    ax_bot.set_xlim(-0.55, 4.55)
    ax_bot.set_ylim(0, 44)
    ax_bot.set_xticks(xs)
    ax_bot.set_xticklabels(groups, fontsize=16, fontweight="bold")
    for b, v in zip(b1, sim_v):
        ax_bot.text(b.get_x() + b.get_width()/2, v + 1.5, f"+{v}",
                    ha="center", va="bottom", fontsize=16, fontweight="bold", color=BLUE)
    for b, v in zip(b2, gpu_v):
        ax_bot.text(b.get_x() + b.get_width()/2, v + 1.5, f"+{v}",
                    ha="center", va="bottom", fontsize=16, fontweight="bold", color=EMERALD)

    fig.savefig(OUT / "slide6_gh200.png", dpi=300)
    plt.close(fig)


def build_conclusions_waterfall():
    """slide11_progression.png (5.45 x 4.32 in)"""
    W, H = 5.45, 4.32
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    ax.text(2.72, 4.14, "Progressive Design Ablation", ha="center", va="center",
            fontsize=17, fontweight="bold", color=INK)

    steps = [
        (3.16, "#FEF2F2", RED,     "1. Single-Agent + Untuned Sim (Raw Goodput)",
         "! +23.5 pp sim gap  ·  ! 27× p99 tail blowup", RED),
        (2.14, "#FFFBEB", AMBER,   "2. + Offline GH200 Calibration (140× Speed)",
         "Closes sim gap (-0.7 pp)  ·  ! Still 19–27× p99", "#B45309"),
        (1.12, "#EFF6FF", BLUE,    "3. + Tail-Guarded Latency Surrogate",
         "Safe tail (1.0× p99)  ·  ! 149 LOC & static", BLUE),
        (0.08, "#ECFDF5", EMERALD, "4. + 3-Role Ablator & Live Shadow Gate (Ours)",
         "60 LOC (-60%)  ·  +32 pp GH200  ·  +4.2 pp Grid", EMERALD),
    ]

    for idx, (y, fc, ec, title, sub, scol) in enumerate(steps):
        rbox(ax, 0.06, y, 5.33, 0.80, fc=fc, ec=ec, lw=1.5, r=0.06)
        ax.text(0.18, y + 0.55, title, va="center", fontsize=16, fontweight="bold", color=INK)
        ax.text(0.18, y + 0.22, sub,   va="center", fontsize=16, fontweight="bold", color=scol)
        if idx < 3:
            ax.text(2.72, y - 0.11, "↓", ha="center", va="center",
                    fontsize=16, fontweight="bold", color="#475569")

    fig.savefig(OUT / "slide11_progression.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    build_overall_effectiveness()
    build_interpretability_hook()
    build_joint_scope()
    build_calibrated_sim_gh200()
    build_conclusions_waterfall()
    print("Regenerated clean listener-friendly Result figures!")
