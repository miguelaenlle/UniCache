#!/usr/bin/env python3
"""Build 12-slide Calibri PPTX deck (10.0 x 5.625 in, all text >= 16 pt) with numbered citations [1-8] and Informal References."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

SCRATCH = Path("/Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e/scratch")
FIGS = SCRATCH / "slide_figs"
OUT_PPTX = Path("/Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e/cs498_ml_systems_slides.pptx")

# Palette
C_BG          = RGBColor(0xFF, 0xFF, 0xFF)
C_INK         = RGBColor(0x0F, 0x17, 0x2A)
C_BODY        = RGBColor(0x33, 0x41, 0x55)
C_MUTED       = RGBColor(0x64, 0x74, 0x8B)
C_BORDER      = RGBColor(0xCB, 0xD5, 0xE1)
C_SOFT        = RGBColor(0xF8, 0xFA, 0xFC)
C_BLUE        = RGBColor(0x1D, 0x4E, 0xD8)
C_BLUE_SOFT   = RGBColor(0xEF, 0xF6, 0xFF)
C_GREEN       = RGBColor(0x04, 0x78, 0x57)
C_GREEN_SOFT  = RGBColor(0xEC, 0xFD, 0xF5)
C_AMBER       = RGBColor(0xB4, 0x53, 0x09)
C_AMBER_SOFT  = RGBColor(0xFF, 0xFB, 0xEB)
C_RED         = RGBColor(0xDC, 0x26, 0x26)
C_RED_SOFT    = RGBColor(0xFE, 0xF2, 0xF2)

FONT_SANS = "Calibri"
FONT_MONO = "Courier New"


def set_slide_bg(slide, color=C_BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title_text, slide_num):
    tb = slide.shapes.add_textbox(Inches(0.36), Inches(0.20), Inches(9.28), Inches(0.54))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title_text
    r.font.name = FONT_SANS
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.color.rgb = C_INK

    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.36), Inches(0.78), Inches(9.28), Inches(0.022)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = C_INK
    line.line.fill.background()

    nb = slide.shapes.add_textbox(Inches(9.06), Inches(5.18), Inches(0.58), Inches(0.34))
    ntf = nb.text_frame
    ntf.margin_left = ntf.margin_right = ntf.margin_top = ntf.margin_bottom = 0
    np = ntf.paragraphs[0]
    np.alignment = PP_ALIGN.RIGHT
    nr = np.add_run()
    nr.text = str(slide_num)
    nr.font.name = FONT_SANS
    nr.font.size = Pt(16)
    nr.font.color.rgb = C_MUTED


def add_left_bullets(slide, bullets, top=0.96, width=3.64, height=4.34, font_pt=16.0, space_after=11):
    tb = slide.shapes.add_textbox(Inches(0.36), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    for idx, (lead, body) in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = 1.13
        p.space_after = Pt(space_after)

        r_bul = p.add_run()
        r_bul.text = "• "
        r_bul.font.name = FONT_SANS
        r_bul.font.size = Pt(font_pt)
        r_bul.font.bold = True
        r_bul.font.color.rgb = C_BLUE

        r_lead = p.add_run()
        r_lead.text = lead + " "
        r_lead.font.name = FONT_SANS
        r_lead.font.size = Pt(font_pt)
        r_lead.font.bold = True
        r_lead.font.color.rgb = C_INK

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_SANS
        r_body.font.size = Pt(font_pt)
        r_body.font.bold = False
        r_body.font.color.rgb = C_BODY


def add_box(slide, x, y, w, h, fill_rgb, border_rgb, lines, align=PP_ALIGN.LEFT, font_pt=16, pad_x=0.10):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_rgb
    shp.line.color.rgb = border_rgb
    shp.line.width = Pt(1.4)

    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(pad_x)
    tf.margin_right = Inches(pad_x)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)

    for i, item in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = 1.13
        segs = item if isinstance(item, list) else [item]
        for seg in segs:
            if len(seg) == 4:
                seg_txt, seg_bold, seg_col, is_mono = seg
            else:
                seg_txt, seg_bold, seg_col = seg
                is_mono = False
            r = p.add_run()
            r.text = seg_txt
            r.font.name = FONT_MONO if is_mono else FONT_SANS
            r.font.size = Pt(font_pt)
            r.font.bold = seg_bold
            r.font.color.rgb = seg_col
    return shp


def style_table(tbl, col_widths, rows_data, highlight_last=True, font_pt=16, left_cols=(0,), pad_x=0.05):
    for c_idx, w in enumerate(col_widths):
        tbl.columns[c_idx].width = Inches(w)

    n_rows = len(rows_data)
    for r_idx, row in enumerate(rows_data):
        is_hdr = (r_idx == 0)
        is_ours = highlight_last and (r_idx == n_rows - 1)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(pad_x)
            cell.margin_right = Inches(pad_x)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)

            fill = cell.fill
            fill.solid()
            if is_hdr:
                fill.fore_color.rgb = C_SOFT
            elif is_ours:
                fill.fore_color.rgb = C_GREEN_SOFT
            else:
                fill.fore_color.rgb = C_BG

            tf = cell.text_frame
            tf.word_wrap = True

            if isinstance(val, tuple):
                txt, col, bold = val
            else:
                txt = str(val)
                col = C_BODY if is_hdr else C_INK
                bold = is_hdr or is_ours or (c_idx == 0)

            lines = txt.split("\n")
            for l_i, line_str in enumerate(lines):
                p = tf.paragraphs[0] if l_i == 0 else tf.add_paragraph()
                p.alignment = PP_ALIGN.LEFT if c_idx in left_cols else PP_ALIGN.CENTER
                p.line_spacing = 1.05
                r = p.add_run()
                r.text = line_str
                r.font.name = FONT_SANS
                r.font.size = Pt(font_pt)
                r.font.bold = bold
                r.font.color.rgb = col


def build():
    prs = Presentation()
    prs.slide_width = Inches(10.0)
    prs.slide_height = Inches(5.625)
    blank = prs.slide_layouts[6]

    # ==========================================================================
    # SLIDE 1: TITLE
    # ==========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1)

    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.10), Inches(0.09), Inches(3.40))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BLUE
    bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.08), Inches(8.65), Inches(1.70))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.line_spacing = 1.12
    r = p.add_run()
    r.text = "Towards Safe, Interpretable, Practical Online Autoresearch for LLM Resource Management"
    r.font.name = FONT_SANS; r.font.size = Pt(29); r.font.bold = True; r.font.color.rgb = C_INK

    sb = s1.shapes.add_textbox(Inches(0.85), Inches(2.90), Inches(8.50), Inches(0.60))
    stf = sb.text_frame; stf.word_wrap = True
    sp = stf.paragraphs[0]; sr = sp.add_run()
    sr.text = "Team 8: Coding Agents for Prefix-Cache Policy Optimization"
    sr.font.name = FONT_SANS; sr.font.size = Pt(19); sr.font.bold = True; sr.font.color.rgb = C_BLUE

    ab = s1.shapes.add_textbox(Inches(0.85), Inches(3.65), Inches(8.55), Inches(0.90))
    atf = ab.text_frame; atf.word_wrap = True
    ap1 = atf.paragraphs[0]; ap1.space_after = Pt(6)
    ar1 = ap1.add_run()
    ar1.text = "Miguel Aenlle, Albert Bogdan, Josef Hiller, Danh Nguyen, Steven Piotrowski"
    ar1.font.name = FONT_SANS; ar1.font.size = Pt(16.5); ar1.font.bold = True; ar1.font.color.rgb = C_INK

    ap2 = atf.add_paragraph()
    ar2 = ap2.add_run()
    ar2.text = "University of Illinois Urbana-Champaign  ·  CS 498 Machine Learning Systems"
    ar2.font.name = FONT_SANS; ar2.font.size = Pt(16); ar2.font.color.rgb = C_MUTED

    # ==========================================================================
    # SLIDE 2: PROBLEM — STATIC POLICIES FLIP ACROSS WORKLOADS
    # ==========================================================================
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2)
    add_header(s2, "Problem: Static Serving Policies Flip Across Workloads", 2)
    add_left_bullets(s2, [
        ("Coupled serving bottlenecks:", "latency depends jointly on which prefix blocks stay cached and which queued requests enter the next batch [1, 2]."),
        ("Static rules flip winners:", "hand-written heuristics encode fixed assumptions that excel on one workload and degrade when traffic shifts [3, 4, 5]."),
        ("Goal:", "use coding agents (online autoresearch) to synthesize workload-adapted policies automatically [6, 7]."),
    ])
    s2.shapes.add_picture(str(FIGS / "slide2_flipping.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 3: PRIOR WORK — 7-COLUMN DISTINCT TAXONOMY TABLE
    # ==========================================================================
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header(s3, "Prior Work Taxonomy: Serving Heuristics & Coding Agents", 3)

    col_w3 = [1.58, 1.26, 1.36, 1.20, 1.42, 1.44, 1.22]
    t3 = s3.shapes.add_table(6, 7, Inches(0.26), Inches(0.92), Inches(9.48), Inches(3.46))
    style_table(t3.table, col_w3, [
        [
            "System / Work",
            "Loop\nStructure",
            "Search\nValidator",
            "Held-Out\nEval",
            "Output\nClarity",
            "Objective\n(Gameable?)",
            "Online\nAdapt.",
        ],
        [
            "LRU, LFU,\nLeCaR [1, 3]",
            ("Manual", C_MUTED, False),
            ("—", C_MUTED, False),
            "Sim / GPU",
            ("Simple Rule", C_GREEN, True),
            ("Fixed Rule", C_MUTED, False),
            ("No", C_MUTED, True),
        ],
        [
            "UniCache [4],\nContinuum [5]",
            ("Manual", C_MUTED, False),
            ("—", C_MUTED, False),
            "Real GPU",
            ("Hand-Tuned", C_AMBER, True),
            ("Fixed Rule", C_MUTED, False),
            ("No", C_MUTED, True),
        ],
        [
            "Glia [6]",
            "Multi-Agent",
            ("Uncalib. Sim", C_RED, True),
            ("Simulator", C_RED, True),
            ("Unpruned", C_AMBER, True),
            ("Yes (Cliff)", C_RED, True),
            ("No", C_RED, True),
        ],
        [
            "VibeServe [7]",
            "Dual-Loop",
            ("Sim / GPU", C_AMBER, True),
            "Sim / GPU",
            ("Engine Fork", C_RED, True),
            ("Yes (Tail)", C_RED, True),
            ("No", C_RED, True),
        ],
        [
            "Ours",
            ("3-Role Team", C_GREEN, True),
            ("Calib. Sim", C_GREEN, True),
            ("GH200 GPU", C_GREEN, True),
            ("Pruned Py", C_GREEN, True),
            ("No (Guarded)", C_GREEN, True),
            ("Yes (Gated)", C_GREEN, True),
        ],
    ], highlight_last=True, font_pt=16, left_cols=(0,), pad_x=0.04)

    add_box(s3, 0.26, 4.48, 9.48, 0.64, C_BLUE_SOFT, C_BLUE, [
        [("Gap we close: ", True, C_BLUE),
         ("unify multi-agent search [6] with hardware-calibrated simulation, a guarded objective, clean vLLM Python hooks [1], and gated live swaps.", False, C_INK)]
    ], align=PP_ALIGN.LEFT, font_pt=16)

    # ==========================================================================
    # SLIDE 4: SYSTEM OVERVIEW (6-BOX + ONLINE LOOP DIAGRAM)
    # ==========================================================================
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4)
    add_header(s4, "System Overview: Safe, Interpretable Autoresearch", 4)
    add_left_bullets(s4, [
        ("Isolated evaluation split:", "agents iterate strictly on Tune while held-out traces [4, 8] and the oracle stay hidden."),
        ("Offline GPU calibration:", "trace-free sweeps fit simulator timing before search for fast, faithful replay."),
        ("Narrow joint interface:", "agents edit a single Python hook for eviction and queue order that runs in vLLM [1]."),
    ], width=3.08, space_after=10)
    s4.shapes.add_picture(str(FIGS / "slide4_arch.png"), Inches(3.56), Inches(0.92), Inches(6.05), Inches(4.32))

    # ==========================================================================
    # SLIDE 5: RESULT 1 — CROSS-WORKLOAD ADAPTATION VS HAND-WRITTEN & CONTINUUM
    # ==========================================================================
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header(s5, "Result 1: Adapts Across Workloads vs. Baselines & Oracle", 5)
    add_left_bullets(s5, [
        ("Beats Best Hand-Written:", "outperforms the strongest static heuristic [3, 4] on every trace [8] as well as session-aware Continuum [5]."),
        ("Approaches Offline Oracle:", "closes most of the gap to an idealized clairvoyant policy that sees future arrivals and reuse."),
        ("Preserves tail fairness:", "improves goodput without starving non-session prompts, unlike static session-priority rules [5]."),
    ])
    s5.shapes.add_picture(str(FIGS / "slide5_main_eval.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 6: RESULT 2 — IMPACT OF CALIBRATION & REAL GH200 TRANSFER
    # ==========================================================================
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header(s6, "Result 2: Simulator Calibration & Real GH200 Transfer", 6)
    add_left_bullets(s6, [
        ("Untuned sim misleads search:", "an overly optimistic simulator hides queue stalls during search, hurting GPU gains and breaking tail limits [6]."),
        ("Offline fit restores fidelity:", "modeling mixed prefill-decode batches and async overhead aligns simulated rankings with real GPUs [1]."),
        ("Zero-change hardware transfer:", "policies discovered in CPU simulation transfer directly to physical GH200 vLLM serving [1]."),
    ])
    s6.shapes.add_picture(str(FIGS / "slide6_gh200.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 7: RESULT 3 — SAFETY VS GLIA (SURROGATE LOSS + 4-TRACE TABLE)
    # ==========================================================================
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header(s7, "Result 3 (Safety): Guarded Surrogate Objective vs. Glia", 7)
    add_left_bullets(s7, [
        ("End goal vs. search loss:", "we want high goodput, yet optimizing a binary deadline directly gives flat zero penalty past the cutoff."),
        ("Mean latency still starves:", "switching to unguarded mean latency in Glia [6] still sacrifices slow prompts to shave down the average."),
        ("Guarded surrogate objective:", "minimizing mean latency under a tail-TTFT gate lifts goodput safely without starving long requests."),
    ])
    s7.shapes.add_picture(str(FIGS / "slide7_safety.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 8: RESULT 4 — INTERPRETABILITY THAT PRESERVES PERFORMANCE
    # ==========================================================================
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header(s8, "Result 4: Interpretability That Preserves Performance", 8)
    add_left_bullets(s8, [
        ("Matches full-engine speed:", "our narrow hook matches or beats full Rust engine rewrites [7] on latency across diverse workloads [4]."),
        ("Avoids brittle engine forks:", "full-engine agents [7] scatter raw pointer and struct edits across core files, trapping policies in sim."),
        ("Clean, commented & pruned:", "our team outputs one readable Python hook where causal ablation removes redundant logic [1]."),
    ])
    s8.shapes.add_picture(str(FIGS / "slide8_interpretability.png"), Inches(4.14), Inches(0.92), Inches(5.50), Inches(4.32))

    # ==========================================================================
    # SLIDE 9: POLICY SCOPE — INTUITIVE LEFT BULLETS + 4-TRACE CHART
    # ==========================================================================
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9)
    add_header(s9, "Policy Scope: Why Eviction & Queue Order Need Each Other", 9)
    add_left_bullets(s9, [
        ("Eviction alone misses queue stalls:", "even with a warm cache [4], long jobs in a FIFO queue still block short requests behind them."),
        ("Scheduling alone misses thrashing:", "reordering the queue fails if shared multi-turn prefixes [2, 5] are evicted before the next turn arrives."),
        ("Joint scope handles either limit:", "exposing both hooks lets the agent coordinate what stays cached with who runs next [1, 5]."),
    ])
    s9.shapes.add_picture(str(FIGS / "slide9_scope.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 10: ONLINE PRACTICALITY — MULTI-DAY ROLLING ADAPTATION VS GRID
    # ==========================================================================
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10)
    add_header(s10, "Online Practicality: Safe Multi-Day Adaptation Under Drift", 10)
    add_left_bullets(s10, [
        ("Beats heuristic grid-search:", "selecting from fixed eviction-scheduler heuristics [3, 4, 5] on lookback logs misses workload-specific joint rules."),
        ("Rolling-window drift trigger:", "hourly checks over rolling multi-hour goodput trigger multi-agent search [6] on sustained production shifts [8]."),
        ("Gated hot-swap safety:", "validating candidates on unseen live traffic blocks risky swaps and recovers when static policies stale."),
    ])
    s10.shapes.add_picture(str(FIGS / "slide10_online.png"), Inches(4.16), Inches(0.92), Inches(5.48), Inches(4.32))

    # ==========================================================================
    # SLIDE 11: CONCLUSIONS & VISUAL PROGRESSIVE ABLATION WATERFALL
    # ==========================================================================
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_header(s11, "Conclusions & Progressive Design Ablation", 11)
    add_left_bullets(s11, [
        ("Safe by construction:", "offline GPU calibration and a tail-guarded latency objective stop reward hacking [6] and transfer to real hardware [1]."),
        ("Interpretable without loss:", "a single commented Python hook with causal ablation matches full-engine rewrites [7] without custom forks."),
        ("Practical online:", "rolling multi-hour drift triggers and a shadow deployment gate adapt safely as production traffic shifts [4, 8]."),
    ])
    s11.shapes.add_picture(str(FIGS / "slide11_progression.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 12: INFORMAL REFERENCES (NUMBERED [1]-[8], ALL >= 16 PT CALIBRI)
    # ==========================================================================
    s12 = prs.slides.add_slide(blank)
    set_slide_bg(s12)
    add_header(s12, "References", 12)

    refs = [
        ("[1] vLLM — ", "Kwon et al., PagedAttention for LLM Serving, SOSP 2023."),
        ("[2] SGLang — ", "Zheng et al., RadixAttention & Structured LLM Programs, NeurIPS 2024."),
        ("[3] LeCaR — ", "Vietri et al., Learning Cache Replacement (LRU vs. LFU), HotStorage 2018."),
        ("[4] UniCache — ", "Ouyang, Qiao & Xing, Workload-Aware Prefix Cache Eviction, SIGMETRICS 2026."),
        ("[5] Continuum — ", "Li et al., Multi-Turn Agent Scheduling with KV Cache TTL, arXiv:2511.02230."),
        ("[6] Glia — ", "Hamadanian et al., Multi-Agent AI for Systems Design, arXiv:2510.27176."),
        ("[7] VibeServe — ", "Kamahori, Li, Peter & Kasikci, Agent-Built LLM Serving, arXiv:2605.06068."),
        ("[8] Traces — ", "Qin et al., Mooncake (FAST 2025), plus Bailian, Chutes & FreeInference logs."),
    ]

    tb_r = s12.shapes.add_textbox(Inches(0.42), Inches(0.92), Inches(9.16), Inches(4.24))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True
    tf_r.margin_left = tf_r.margin_right = tf_r.margin_top = tf_r.margin_bottom = 0

    for idx, (tag, cite) in enumerate(refs):
        p = tf_r.paragraphs[0] if idx == 0 else tf_r.add_paragraph()
        p.line_spacing = 1.12
        p.space_after = Pt(7)

        r1 = p.add_run()
        r1.text = tag
        r1.font.name = FONT_SANS
        r1.font.size = Pt(16)
        r1.font.bold = True
        r1.font.color.rgb = C_BLUE

        r2 = p.add_run()
        r2.text = cite
        r2.font.name = FONT_SANS
        r2.font.size = Pt(16)
        r2.font.bold = False
        r2.font.color.rgb = C_INK

    # ==========================================================================
    # SLIDE 13: APPENDIX — SINGLE-SERVICE PRODUCTION DRIFT (CHUTES 112h)
    # ==========================================================================
    s13 = prs.slides.add_slide(blank)
    set_slide_bg(s13)
    add_header(s13, "Appendix: Single-Service Production Drift (Chutes 112h)", 13)
    s13.shapes.add_picture(
        str(OUT_PPTX.parent / "final_trace1_single_chutes.png"),
        Inches(1.52), Inches(0.88), Inches(6.96), Inches(4.40)
    )

    prs.save(str(OUT_PPTX))
    print("Saved 13-slide Calibri PPTX with citations & appendix to", OUT_PPTX)


if __name__ == "__main__":
    build()
