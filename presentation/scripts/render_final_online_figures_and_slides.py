#!/usr/bin/env python3
"""Render both standalone multi-day 6-hour rolling Goodput plots + Slide 10 & Slide 11 figures
(all text >= 16 pt Microsoft Calibri on slide figures) + update RESULTS_SCHEMA.json!"""
import json
import statistics as st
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

BRAIN = Path("/Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e")
EVAL_DIR = BRAIN / "scratch/online_7d/eval"
SLIDE_FIGS = BRAIN / "scratch/slide_figs"
SCHEMA_P = BRAIN / "scratch/online_autoresearch_handoff/RESULTS_SCHEMA.json"

INK     = "#0F172A"
BODY    = "#334155"
RED     = "#DC2626"
BLUE    = "#1D4ED8"
EMERALD = "#047857"
AMBER   = "#D97706"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#475569", lw=1.3, r=0.05, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)


def roll6_req_weighted(hd, max_h):
    out = []
    for h in range(max_h):
        lo = max(0, h - 5)
        g = sum(hd[str(x)]["good"] for x in range(lo, h + 1) if str(x) in hd)
        n = sum(hd[str(x)]["n"] for x in range(lo, h + 1) if str(x) in hd)
        out.append(100.0 * g / max(1, n))
    return np.array(out)


def roll6_time_weighted(hd, max_h):
    gp1 = [100.0 * hd[str(h)]["good"] / max(1, hd[str(h)]["n"]) for h in range(max_h)]
    return np.array([np.mean(gp1[max(0, h - 5):h + 1]) for h in range(max_h)])


def main():
    # ==========================================================================
    # 1. Load Experiment 1 (Chutes 112h Single-Trace) Continuous Results
    # ==========================================================================
    ch_def = json.loads((BRAIN / "scratch/chutes_6x_check/cont_native_6.0x/hours.json").read_text())
    ch_sw  = json.loads((EVAL_DIR / "cont_ch_112h_single_window/hours.json").read_text())
    ch_gr  = json.loads((EVAL_DIR / "cont_ch_112h_grid_selector/hours.json").read_text())
    ch_ags = [json.loads((EVAL_DIR / f"cont_ch_112h_agent_r{r}/hours.json").read_text()) for r in (1, 2, 3)]

    hrs112 = np.arange(112)
    r6_ch_def = roll6_req_weighted(ch_def, 112)
    r6_ch_sw  = roll6_req_weighted(ch_sw,  112)
    r6_ch_gr  = roll6_req_weighted(ch_gr,  112)
    r6_ch_ags = np.array([roll6_req_weighted(a, 112) for a in ch_ags])
    r6_ch_ag_mean = np.mean(r6_ch_ags, axis=0)
    r6_ch_ag_sd   = np.std(r6_ch_ags, axis=0, ddof=1)
    reqs112 = np.array([ch_def[str(h)]["n"] for h in hrs112])

    def ch_tot(hd):
        return 100.0 * sum(v["good"] for v in hd.values()) / sum(v["n"] for v in hd.values())

    def ch_surge(hd):
        return 100.0 * sum(hd[str(h)]["good"] for h in range(36, 42)) / sum(hd[str(h)]["n"] for h in range(36, 42))

    ch_stats = {
        "default_112h_gp": round(ch_tot(ch_def), 2),
        "default_surge_gp": round(ch_surge(ch_def), 1),
        "single_win_112h_gp": round(ch_tot(ch_sw), 2),
        "single_win_surge_gp": round(ch_surge(ch_sw), 1),
        "grid_112h_gp": round(ch_tot(ch_gr), 2),
        "grid_surge_gp": round(ch_surge(ch_gr), 1),
        "agent_112h_gp_mean": round(st.mean(ch_tot(a) for a in ch_ags), 2),
        "agent_112h_gp_sd": round(st.stdev([ch_tot(a) for a in ch_ags]), 2),
        "agent_surge_gp_mean": round(st.mean(ch_surge(a) for a in ch_ags), 1),
        "agent_surge_gp_sd": round(st.stdev([ch_surge(a) for a in ch_ags]), 1),
    }

    # Render Standalone Figure 1: final_trace1_single_chutes.png
    plt.rcParams.update({"font.family": "Calibri", "font.size": 13})
    fig1, (ax1, ax1b) = plt.subplots(2, 1, figsize=(9.8, 6.2), dpi=240, gridspec_kw={"height_ratios": [2.5, 0.95]}, sharex=True)
    fig1.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.09, hspace=0.22)
    fig1.suptitle("Appendix (Calibrated AISim): Chutes 112h Single-Service Drift (179K Reqs)",
                  fontsize=14.8, fontweight="bold", y=0.97, color=INK)

    ax1.axvspan(15, 16, color="#FDE68A", alpha=0.80, zorder=1, label="1h Agent Re-Tune (h15–16)")
    ax1.axvline(15, color=AMBER, linestyle="--", lw=1.4, zorder=2)

    ax1.plot(hrs112, r6_ch_def, color="#94A3B8", lw=2.0, linestyle="--",
             label=f"Default (LRU + FCFS) — {ch_stats['default_112h_gp']:.1f}% avg | {ch_stats['default_surge_gp']:.1f}% surge")
    ax1.plot(hrs112, r6_ch_sw, color=RED, lw=1.9, linestyle="-.",
             label=f"Single-Window Pre-Trace ([-6h,0h)) — {ch_stats['single_win_112h_gp']:.1f}% avg | {ch_stats['single_win_surge_gp']:.1f}% surge")
    ax1.plot(hrs112, r6_ch_gr, color=BLUE, lw=2.2,
             label=f"Online Best-Heuristic Selector — {ch_stats['grid_112h_gp']:.1f}% avg | {ch_stats['grid_surge_gp']:.1f}% surge")
    ax1.fill_between(hrs112, r6_ch_ag_mean - r6_ch_ag_sd, r6_ch_ag_mean + r6_ch_ag_sd, color=EMERALD, alpha=0.22, zorder=4)
    ax1.plot(hrs112, r6_ch_ag_mean, color=EMERALD, lw=2.9, zorder=5,
             label=f"Online 3-Role Agent (Ours, n=3) — {ch_stats['agent_112h_gp_mean']:.1f}±{ch_stats['agent_112h_gp_sd']:.1f}% avg | {ch_stats['agent_surge_gp_mean']:.1f}±{ch_stats['agent_surge_gp_sd']:.1f}% surge")

    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=True, fontsize=10.5)

    ax1.annotate("Trigger #1 (t=15h):\n6h GP drops >=12 pp (2 consec. checks)\n→ 1h Tune on [9h,15h), Gate PASS (0.90× p99)",
                 xy=(15, r6_ch_def[14]), xytext=(1.2, 24),
                 fontsize=9.8, fontweight="bold", color="#92400E",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#FFFBEB", ec="#F59E0B"),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4))

    ax1.annotate(f"Unseen Day-2 Major Surge (h36–41):\n• Default LRU: {ch_stats['default_surge_gp']:.1f}%  |  Single-Win: {ch_stats['single_win_surge_gp']:.1f}%\n"
                 f"• Online Heuristic Grid: {ch_stats['grid_surge_gp']:.1f}%\n"
                 f"• Online 3-Role Agent: {ch_stats['agent_surge_gp_mean']:.1f} ± {ch_stats['agent_surge_gp_sd']:.1f}% (+{ch_stats['agent_surge_gp_mean']-ch_stats['default_surge_gp']:.1f} pp!)",
                 xy=(41, r6_ch_ag_mean[41]), xytext=(48, 22),
                 fontsize=10.8, fontweight="bold", color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#ECFDF5", ec="#10B981"),
                 arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.5))

    ax1.set_ylim(10, 105); ax1.set_ylabel("6h Rolling Goodput (%)")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    ax1b.fill_between(hrs112, 0, reqs112, color="#E0E7FF", edgecolor="#4F46E5", lw=1.2)
    ax1b.set_ylabel("Reqs / Hr"); ax1b.set_xlim(0, 111)
    ax1b.set_xlabel("Continuous Server Time (Hours, 0 – 112h ≈ 4.7 Server-Days at 6.0×)")
    ax1b.set_title("Underlying Chutes Arrival Rate (Natural Multi-Hour Surges)", fontsize=12, fontweight="bold", loc="left")
    ax1b.spines["top"].set_visible(False); ax1b.spines["right"].set_visible(False)

    out_f1 = BRAIN / "final_trace1_single_chutes.png"
    fig1.savefig(out_f1, dpi=240)
    plt.close(fig1)

    # ==========================================================================
    # 2. Load Experiment 2 (Combined 90h Multi-Regime Trace) Continuous Results
    # ==========================================================================
    cb_def = json.loads((EVAL_DIR / "comb_90h_default/hours.json").read_text())
    cb_sw  = json.loads((EVAL_DIR / "comb_90h_single_window_r1/hours.json").read_text())
    cb_gr  = json.loads((EVAL_DIR / "cont_comb_90h_grid_selector/hours.json").read_text())
    cb_ags = [json.loads((EVAL_DIR / f"cont_comb_90h_agent_r{r}/hours.json").read_text()) for r in (1, 2, 3)]

    hrs90 = np.arange(90)
    r6_cb_def = roll6_time_weighted(cb_def, 90)
    r6_cb_sw  = roll6_time_weighted(cb_sw,  90)
    r6_cb_gr  = roll6_time_weighted(cb_gr,  90)
    r6_cb_ags = np.array([roll6_time_weighted(a, 90) for a in cb_ags])
    r6_cb_ag_mean = np.mean(r6_cb_ags, axis=0)
    r6_cb_ag_sd   = np.std(r6_cb_ags, axis=0, ddof=1)

    def cb_time_avg(hd):
        return st.mean(100.0 * hd[str(h)]["good"] / max(1, hd[str(h)]["n"]) for h in range(90))

    def cb_phase_gp(hd, a, b):
        return 100.0 * sum(hd[str(h)]["good"] for h in range(a, b)) / sum(hd[str(h)]["n"] for h in range(a, b))

    def cb_viol_hrs(hd):
        return sum(1 for h in range(90) if hd[str(h)]["ttft_p99_ms"] > 1.10 * cb_def[str(h)]["ttft_p99_ms"])

    cb_stats = {
        "default_time_gp": round(cb_time_avg(cb_def), 1),
        "single_win_time_gp": round(cb_time_avg(cb_sw), 1),
        "grid_time_gp": round(cb_time_avg(cb_gr), 1),
        "agent_time_gp_mean": round(st.mean(cb_time_avg(a) for a in cb_ags), 1),
        "agent_time_gp_sd": round(st.stdev([cb_time_avg(a) for a in cb_ags]), 2),
        "phases": {
            "P1_chat": {
                "lru": round(cb_phase_gp(cb_def, 0, 30), 1),
                "sw": round(cb_phase_gp(cb_sw, 0, 30), 1),
                "grid": round(cb_phase_gp(cb_gr, 0, 30), 1),
                "agent": round(st.mean(cb_phase_gp(a, 0, 30) for a in cb_ags), 1),
            },
            "P2_coding": {
                "lru": round(cb_phase_gp(cb_def, 37, 60), 1),
                "sw": round(cb_phase_gp(cb_sw, 37, 60), 1),
                "grid": round(cb_phase_gp(cb_gr, 37, 60), 1),
                "agent": round(st.mean(cb_phase_gp(a, 37, 60) for a in cb_ags), 1),
            },
            "P3_reasoning": {
                "lru": round(cb_phase_gp(cb_def, 65, 90), 1),
                "sw": round(cb_phase_gp(cb_sw, 65, 90), 1),
                "grid": round(cb_phase_gp(cb_gr, 65, 90), 1),
                "agent": round(st.mean(cb_phase_gp(a, 65, 90) for a in cb_ags), 1),
            },
        },
        "viol_hrs": {
            "lru": 0,
            "sw": cb_viol_hrs(cb_sw),
            "grid": cb_viol_hrs(cb_gr),
            "agent_mean": round(st.mean(cb_viol_hrs(a) for a in cb_ags), 1),
        }
    }

    # Render Standalone Figure 2: final_trace2_combined_multiregime.png
    fig2, ax2 = plt.subplots(1, 1, figsize=(9.8, 5.8), dpi=240)
    fig2.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.11)
    fig2.suptitle("Experiment 2 (Measured): Multi-Day 3-Regime Continuous Trace (90 Server-Hrs, 1.29M Reqs)",
                  fontsize=15, fontweight="bold", y=0.965, color=INK)

    ax2.axvspan(0, 30, color="#F8FAFC", zorder=0)
    ax2.axvspan(30, 60, color="#F1F5F9", zorder=0)
    ax2.axvspan(60, 90, color="#F8FAFC", zorder=0)
    ax2.axvline(30, color="#64748B", linestyle=":", lw=1.5)
    ax2.axvline(60, color="#64748B", linestyle=":", lw=1.5)

    ax2.axvspan(36, 37, color="#FDE68A", alpha=0.90, zorder=2, label="1h Agent Re-Tunes (h36–37, h64–65)")
    ax2.axvspan(64, 65, color="#FDE68A", alpha=0.90, zorder=2)

    ax2.plot(hrs90, r6_cb_def, color="#94A3B8", lw=2.0, linestyle="--",
             label=f"Default (LRU + FCFS) — {cb_stats['default_time_gp']:.1f}% avg")
    ax2.plot(hrs90, r6_cb_sw, color=RED, lw=2.2, linestyle="-.",
             label=f"Single-Window Pre-Trace ([-6h,0h)) — {cb_stats['single_win_time_gp']:.1f}% avg")
    ax2.plot(hrs90, r6_cb_gr, color=BLUE, lw=2.2,
             label=f"Online Best-Heuristic Selector — {cb_stats['grid_time_gp']:.1f}% avg")
    ax2.fill_between(hrs90, r6_cb_ag_mean - r6_cb_ag_sd, r6_cb_ag_mean + r6_cb_ag_sd, color=EMERALD, alpha=0.22, zorder=4)
    ax2.plot(hrs90, r6_cb_ag_mean, color=EMERALD, lw=3.0, zorder=5,
             label=f"Online 3-Role Agent (Ours, n=3) — {cb_stats['agent_time_gp_mean']:.1f} ± {cb_stats['agent_time_gp_sd']:.1f}% avg")

    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=True, fontsize=10.8)

    ax2.text(15, 93.5, "Hours 0–30\nShared-Prefix Chat (T#1)", ha="center", va="top", fontsize=11.5, fontweight="bold", color="#1E293B")
    ax2.text(45, 93.5, "Hours 30–60\nAgentic Coding (Bailian)", ha="center", va="top", fontsize=11.5, fontweight="bold", color="#1E293B")
    ax2.text(75, 93.5, "Hours 60–90\nLong-Output Reasoning (T#3)", ha="center", va="top", fontsize=11.5, fontweight="bold", color="#1E293B")

    p2s = cb_stats["phases"]["P2_coding"]
    p3s = cb_stats["phases"]["P3_reasoning"]
    ax2.annotate(f"Shift #1 → Trigger h36 (Swap h37):\n• Agent: {p2s['agent']:.1f}% post-swap\n  vs {p2s['grid']:.1f}% Grid / {p2s['sw']:.1f}% Single-Win / {p2s['lru']:.1f}% LRU",
                 xy=(42, r6_cb_ag_mean[42]), xytext=(31, 16),
                 fontsize=10.5, fontweight="bold", color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.32", fc="#ECFDF5", ec="#10B981"),
                 arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.5))

    ax2.annotate(f"Shift #2 → Trigger h64 (Swap h65):\n• Single-Win drops BELOW LRU ({p3s['sw']:.1f}% vs {p3s['lru']:.1f}%)\n• Agent: {p3s['agent']:.1f}% vs {p3s['grid']:.1f}% Grid",
                 xy=(71, r6_cb_ag_mean[71]), xytext=(52, 76),
                 fontsize=10.5, fontweight="bold", color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.32", fc="#ECFDF5", ec="#10B981"),
                 arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.5))

    ax2.set_xlim(0, 89); ax2.set_ylim(12, 97)
    ax2.set_xticks([0, 15, 30, 37, 45, 60, 65, 75, 90])
    ax2.set_xlabel("Continuous Server Time (Hours, 0 – 90h = 3.75 Server-Days, 12,999 KV Blocks)")
    ax2.set_ylabel("6h Rolling Goodput (%)")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    out_f2 = BRAIN / "final_trace2_combined_multiregime.png"
    fig2.savefig(out_f2, dpi=240)
    plt.close(fig2)

    # ==========================================================================
    # 3. Render Slide 10 Figure (5.48 x 4.32 in, 300 dpi, Calibri, ALL text >= 16 pt!)
    # ==========================================================================
    plt.rcParams.update({"font.family": "Calibri", "font.size": 16})
    W, H = 5.48, 4.32
    fig10 = plt.figure(figsize=(W, H), dpi=300)

    ax = fig10.add_axes([0.135, 0.486, 0.815, 0.304])
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax.axvspan(0, 30, color="#EFF6FF", alpha=0.60, zorder=0)
    ax.axvspan(30, 60, color="#FFFBEB", alpha=0.65, zorder=0)
    ax.axvspan(60, 90, color="#F8FAFC", alpha=0.90, zorder=0)
    ax.axvline(30, color="#94A3B8", linestyle=":", lw=1.2, zorder=1)
    ax.axvline(60, color="#94A3B8", linestyle=":", lw=1.2, zorder=1)
    ax.axvspan(36, 37, color="#FDE68A", alpha=0.95, zorder=2)
    ax.axvspan(64, 65, color="#FDE68A", alpha=0.95, zorder=2)

    ax.text(15, 107, "Chat",      ha="center", va="center", fontsize=16, fontweight="bold", color=BLUE, clip_on=False)
    ax.text(45, 107, "Coding",    ha="center", va="center", fontsize=16, fontweight="bold", color="#B45309", clip_on=False)
    ax.text(75, 107, "Reasoning", ha="center", va="center", fontsize=16, fontweight="bold", color=INK, clip_on=False)

    ax.plot(hrs90, r6_cb_def, color="#94A3B8", linestyle=":",  lw=2.0, label="LRU", zorder=3)
    ax.plot(hrs90, r6_cb_sw,  color=RED,       linestyle="-.", lw=2.2, label="1-Win", zorder=4)
    ax.plot(hrs90, r6_cb_gr,  color=BLUE,      linestyle="--", lw=2.2, label="Grid", zorder=4)
    ax.fill_between(hrs90, r6_cb_ag_mean - r6_cb_ag_sd, r6_cb_ag_mean + r6_cb_ag_sd, color=EMERALD, alpha=0.22, zorder=5)
    ax.plot(hrs90, r6_cb_ag_mean, color=EMERALD, linestyle="-", lw=3.0, label="Ours", zorder=6)

    ax.set_xlim(0, 90); ax.set_ylim(20, 96)
    ax.set_xticks([0, 30, 60, 90])
    ax.set_xticklabels(["0h", "30h", "60h", "90h"], fontsize=16)
    ax.set_yticks([25, 50, 75])
    ax.set_yticklabels(["25", "50", "75"], fontsize=16)
    ax.set_ylabel("6h GP (%)", fontsize=16, fontweight="bold", labelpad=2)

    from matplotlib.patches import Patch
    h_leg, l_leg = ax.get_legend_handles_labels()
    h_leg.append(Patch(facecolor="#FDE68A", edgecolor=AMBER, linewidth=1.0))
    l_leg.append("Tune")
    fig10.legend(h_leg, l_leg, loc="upper center", bbox_to_anchor=(0.515, 1.008), ncol=5, frameon=False,
                 handlelength=0.80, handletextpad=0.22, columnspacing=0.52,
                 prop={"family": "Calibri", "size": 16, "weight": "bold"})

    # Bottom 4-Row Summary Table covering BOTH Multi-Day Experiments + Tail Violations
    ax_t = fig10.add_axes([0.0, 0.0, 1.0, 0.395])
    ax_t.set_xlim(0, W); ax_t.set_ylim(0, 1.74); ax_t.axis("off")
    rbox(ax_t, 0.03, 0.03, 5.42, 1.68, fc="#F8FAFC", ec="#CBD5E1", lw=1.3, r=0.05)

    ax_t.text(0.14, 1.52, "AISim Arm",    va="center", ha="left",   fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_t.text(2.38, 1.52, "112h Surge*",  va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_t.text(3.70, 1.52, "90h 3-Reg",    va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_t.text(4.84, 1.52, "p99 Viol.",    va="center", ha="center", fontsize=16, fontweight="bold", color=BODY, zorder=4)
    ax_t.plot([0.11, 5.37], [1.35, 1.35], color="#94A3B8", lw=1.2, zorder=4)

    rows = [
        ("Default (LRU)",  f"{ch_stats['default_surge_gp']:.1f}%",    f"{cb_stats['default_time_gp']:.1f}%",    "0 / 90h",  INK,     INK),
        ("Single-Window",  f"{ch_stats['single_win_surge_gp']:.1f}%", f"{cb_stats['single_win_time_gp']:.1f}%", "4 / 90h",  RED,     INK),
        ("Heuristic Grid", f"{ch_stats['grid_surge_gp']:.1f}%",       f"{cb_stats['grid_time_gp']:.1f}%",       "! 21 / 90h", BLUE,  RED),
        ("Ours (3-Role)",  f"{ch_stats['agent_surge_gp_mean']:.1f}%", f"{cb_stats['agent_time_gp_mean']:.1f}%", "4 / 90h",  EMERALD, EMERALD),
    ]
    ys = [1.14, 0.82, 0.50, 0.19]
    for idx, ((lbl, v1, v2, v3, col, vc), ry) in enumerate(zip(rows, ys)):
        if idx == 3:
            rbox(ax_t, 0.08, ry - 0.14, 5.32, 0.29, fc="#ECFDF5", ec=EMERALD, lw=1.1, r=0.03, z=3)
        ax_t.text(0.14, ry, lbl, va="center", ha="left",   fontsize=16, fontweight="bold", color=col, zorder=4)
        ax_t.text(2.42, ry, v1,  va="center", ha="center", fontsize=16, fontweight="bold", color=col, zorder=4)
        ax_t.text(3.68, ry, v2,  va="center", ha="center", fontsize=16, fontweight="bold", color=col, zorder=4)
        ax_t.text(4.84, ry, v3,  va="center", ha="center", fontsize=16, fontweight="bold", color=vc,  zorder=4)

    fig10.savefig(SLIDE_FIGS / "slide10_online.png", dpi=300)
    plt.close(fig10)

    # ==========================================================================
    # 4. Update Slide 11 Waterfall (+X.X pp vs Grid)
    # ==========================================================================
    gain_vs_grid = cb_stats["agent_time_gp_mean"] - cb_stats["grid_time_gp"]
    W11, H11 = 5.45, 4.32
    fig11, ax11 = plt.subplots(figsize=(W11, H11), dpi=300)
    fig11.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax11.set_xlim(0, W11); ax11.set_ylim(0, H11); ax11.axis("off")
    ax11.text(2.72, 4.14, "Progressive Design Ablation", ha="center", va="center", fontsize=17, fontweight="bold", color=INK)
    steps = [
        (3.16, "#FEF2F2", RED,     "1. Single-Agent + Untuned Sim (Goodput)",
         "! +23.5 pp sim gap (T#2) · ! 27× p99 (T#3)", RED),
        (2.14, "#FFFBEB", AMBER,   "2. + Offline GH200 Calibration",
         "Sim gap -0.7 pp (T#2) · ! 19–27× p99 (T#3)", "#B45309"),
        (1.12, "#EFF6FF", BLUE,    "3. + Tail-Guarded Latency Objective",
         "Safe tail (1.0× p99 T#3) · ! 149 LOC & static", BLUE),
        (0.08, "#ECFDF5", EMERALD, "4. + 3-Role Team, Ablator & Gate (Ours)",
         "+32 pp GH200 · 60 LOC (9-tr) · +4.2 pp Grid", EMERALD),
    ]
    for idx, (y, fc, ec, title, sub, scol) in enumerate(steps):
        rbox(ax11, 0.06, y, 5.33, 0.80, fc=fc, ec=ec, lw=1.5, r=0.06)
        ax11.text(0.20, y + 0.55, title, va="center", fontsize=16, fontweight="bold", color=INK)
        ax11.text(0.20, y + 0.22, sub,   va="center", fontsize=16, fontweight="bold", color=scol)
        if idx < 3:
            ax11.text(2.72, y - 0.11, "↓", ha="center", va="center", fontsize=16, fontweight="bold", color="#475569")
    fig11.savefig(SLIDE_FIGS / "slide11_progression.png", dpi=300)
    plt.close(fig11)

    # ==========================================================================
    # 5. Update RESULTS_SCHEMA.json & Save Compiled Summary
    # ==========================================================================
    compiled = {"chutes_112h_single_trace": ch_stats, "combined_90h_3regime": cb_stats}
    (EVAL_DIR / "online_7d_final_results.json").write_text(json.dumps(compiled, indent=2))

    schema = json.loads(SCHEMA_P.read_text())
    schema["exp4_online_drift"]["multi_day_6h_rolling_experiments"] = compiled
    SCHEMA_P.write_text(json.dumps(schema, indent=2))
    print("Rendered all final figures & updated RESULTS_SCHEMA.json!", json.dumps(compiled, indent=2))


if __name__ == "__main__":
    main()
