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


def add_left_bullets(slide, bullets, top=0.96, width=3.64, height=4.34, font_pt=16.0, space_after=11, left=0.36, dot_color=None):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    for idx, (lead, body) in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = 1.15
        p.space_after = Pt(space_after)

        r_bul = p.add_run()
        r_bul.text = "• "
        r_bul.font.name = FONT_SANS
        r_bul.font.size = Pt(font_pt)
        r_bul.font.bold = True
        r_bul.font.color.rgb = dot_color or C_BLUE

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


def set_notes(slide, text):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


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
    # SLIDE 2: MOTIVATION — STATIC POLICIES FLIP ACROSS WORKLOADS
    # ==========================================================================
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2)
    add_header(s2, "Motivation: Static Serving Policies Flip Across Workloads", 2)
    add_left_bullets(s2, [
        ("Coupled decisions:", "admission order and prefix eviction jointly drive serving latency."),
        ("No universal static rule:", "the best policy depends on the workload—and flips after shifts."),
        ("Our goal:", "synthesize workload-adapted policies safely for live production serving."),
    ], top=0.98, width=3.68, height=3.36, font_pt=16.0, space_after=13)
    s2.shapes.add_picture(str(FIGS / "slide2_flipping.png"), Inches(4.18), Inches(0.90), Inches(5.46), Inches(3.55))
    add_box(s2, 0.36, 4.50, 9.28, 0.56, C_SOFT, C_BORDER, [
        [("SLO Goodput: ", True, C_BLUE),
         ("% of requests served with TTFT ≤ 2 s and mean ITL ≤ 50 ms.", False, C_INK)]
    ], align=PP_ALIGN.LEFT, font_pt=16)

    # ==========================================================================
    # SLIDE 3: PRIOR WORK — PARADIGM MATRIX + 3 PRODUCTION REQUIREMENTS (OPTION B)
    # ==========================================================================
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header(s3, "Prior Work: Production Requirements & Tradeoffs", 3)

    h3_l = s3.shapes.add_textbox(Inches(0.36), Inches(0.90), Inches(5.80), Inches(0.32))
    tf3_l = h3_l.text_frame; tf3_l.word_wrap = True
    tf3_l.margin_left = tf3_l.margin_right = tf3_l.margin_top = tf3_l.margin_bottom = 0
    r3_l = tf3_l.paragraphs[0].add_run()
    r3_l.text = "Why Existing Paradigms Fall Short of Production"
    r3_l.font.name = FONT_SANS; r3_l.font.size = Pt(17.5); r3_l.font.bold = True; r3_l.font.color.rgb = C_INK

    rows_s3 = [
        ["Paradigm", "Adaptive", "1. Speed", "2. Safe", "3. Clean"],
        [("Hand-Tuned Rules", C_INK, True),
         ("Static", C_RED, True),
         ("—", C_MUTED, False),
         ("Yes", C_GREEN, True),
         ("Yes", C_GREEN, True)],
        [("Sim-Based Agents", C_INK, True),
         ("Yes", C_GREEN, True),
         ("Sim Gap", C_RED, True),
         ("Games", C_RED, True),
         ("Verbose", C_AMBER, True)],
        [("GPU-Engine Agents", C_INK, True),
         ("Yes", C_GREEN, True),
         ("Slow GPU", C_RED, True),
         ("Tail", C_RED, True),
         ("Fork", C_RED, True)],
        [("Our System", C_BLUE, True),
         ("Live", C_GREEN, True),
         ("Calib. Sim", C_GREEN, True),
         ("Guarded", C_GREEN, True),
         ("Hook", C_GREEN, True)],
    ]
    tbl_s3 = s3.shapes.add_table(5, 5, Inches(0.36), Inches(1.26), Inches(5.80), Inches(2.50)).table
    style_table(tbl_s3, [2.00, 0.84, 1.12, 0.88, 0.96], rows_s3, highlight_last=True, font_pt=16, left_cols=(0,), pad_x=0.04)

    cap3 = s3.shapes.add_textbox(Inches(0.36), Inches(3.84), Inches(5.80), Inches(0.54))
    tf_c3 = cap3.text_frame; tf_c3.word_wrap = True
    tf_c3.margin_left = tf_c3.margin_right = tf_c3.margin_top = tf_c3.margin_bottom = 0
    p_c3 = tf_c3.paragraphs[0]; p_c3.line_spacing = 1.12
    r_c3 = p_c3.add_run()
    r_c3.text = "Multi-agent & GPU loops boost quality, but trade off speed, tail safety, or code clarity."
    r_c3.font.name = FONT_SANS; r_c3.font.size = Pt(16); r_c3.font.color.rgb = C_BODY

    s3.shapes.add_picture(str(FIGS / "slide3_triangle.png"), Inches(6.32), Inches(0.90), Inches(3.32), Inches(3.44))

    add_box(s3, 0.36, 4.50, 9.28, 0.56, C_BLUE_SOFT, C_BLUE, [
        [("Our approach: ", True, C_BLUE),
         ("satisfy all three requirements with bounded tradeoffs for safe live adaptation.", False, C_INK)]
    ], align=PP_ALIGN.LEFT, font_pt=16)

    # ==========================================================================
    # SLIDE 4: SYSTEM DESIGN — SATISFYING ALL THREE REQUIREMENTS ONLINE
    # ==========================================================================
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4)
    add_header(s4, "System Design: Satisfying All Three Requirements Online", 4)
    add_left_bullets(s4, [
        ("1. Fast + accurate:", "GH200 sweeps fit AISim for CPU search at 140× speed."),
        ("2. Tail safety:", "smooth latency + a 1.1× p99 gate stops Goodput gaming."),
        ("3. Interpretability:", "3-role team prunes one ~60-line vLLM Python hook."),
        ("Live online loop:", "drift checks + shadow replay gate safe hot-swaps."),
    ], width=3.10, space_after=9)
    s4.shapes.add_picture(str(FIGS / "slide4_arch.png"), Inches(3.56), Inches(0.92), Inches(6.05), Inches(4.32))

    # ==========================================================================
    # SLIDE 5: HEADLINE RESULT — BEATS STATIC POLICIES ACROSS WORKLOADS
    # ==========================================================================
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header(s5, "Headline Result: Beats Static Policies Across Workloads", 5)
    add_left_bullets(s5, [
        ("Wins under constraints:", "beats the best static rule and Continuum on every trace."),
        ("Joint control gain:", "exceeds the eviction-only oracle on Bailian via queue order."),
        ("Tail-safe gains:", "lifts Goodput without starving non-session or slow prompts."),
    ], space_after=14)
    s5.shapes.add_picture(str(FIGS / "slide5_main_eval.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 6: REQ 1 (FAST + ACCURATE) — CALIBRATION TRANSFERS TO REAL GPUS
    # ==========================================================================
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header(s6, "Req 1 (Fast + Accurate): Calibration Transfers to Real GPUs", 6)
    add_left_bullets(s6, [
        ("Untuned sim misleads:", "hides queue stalls during search and breaks p99 tail limits."),
        ("Bounded sim tradeoff:", "140× faster search within 1.8 pp of physical GH200 (12 runs)."),
        ("Zero-change transfer:", "policies tuned in CPU sim run directly in vLLM on GH200."),
    ], space_after=14)
    s6.shapes.add_picture(str(FIGS / "slide6_gh200.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 7: REQ 2 (TAIL SAFETY) — GUARDED OBJECTIVE STOPS STARVATION
    # ==========================================================================
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header(s7, "Req 2 (Tail Safety): Guarded Objective Stops Starvation", 7)
    add_left_bullets(s7, [
        ("Goodput cliff games:", "binary 2 s deadlines give zero tail signal, starving slow users."),
        ("Mean latency starves:", "unguarded search cuts E2E (-21%) via 4.61× worst p99 spikes."),
        ("Bounded safety cost:", "1.1× p99 gate keeps -17% E2E gain with safe tails (0.90× avg)."),
    ], space_after=13)
    s7.shapes.add_picture(str(FIGS / "slide7_safety.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 8: REQ 3 (INTERPRETABILITY) — CLEAN HOOK MATCHES ENGINE EDITS
    # ==========================================================================
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header(s8, "Req 3 (Interpretability): Clean Hook Matches Engine Edits", 8)
    add_left_bullets(s8, [
        ("Explicit scope limit:", "we trade away kernel edits to keep policies modular."),
        ("No policy speed loss:", "matches full Rust engine edits on E2E latency (1h budget)."),
        ("Pruned & reviewable:", "Ablator cuts code by 60% into one ~60-line vLLM hook."),
    ], space_after=14)
    s8.shapes.add_picture(str(FIGS / "slide8_interpretability.png"), Inches(4.14), Inches(0.92), Inches(5.50), Inches(4.32))

    # ==========================================================================
    # SLIDE 9: REQ 3 (HOOK SCOPE) — WHY EVICTION & QUEUE ORDER ARE JOINT
    # ==========================================================================
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9)
    add_header(s9, "Req 3 (Hook Scope): Why Eviction & Queue Order Are Joint", 9)
    add_left_bullets(s9, [
        ("Why narrow hooks win:", "exposing both coupled control levers avoids engine rewrites."),
        ("Single levers lose:", "eviction alone stalls on FIFO; scheduling alone thrashes cache."),
        ("Joint hook wins:", "coordinates cache retention with batch admission on 7/9 traces."),
    ], space_after=14)
    s9.shapes.add_picture(str(FIGS / "slide9_scope.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 10: ONLINE DEPLOYMENT — SAFE MULTI-DAY ADAPTATION
    # ==========================================================================
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10)
    add_header(s10, "Online Deployment: Safe Adaptation Across Multi-Day Shifts", 10)
    add_left_bullets(s10, [
        ("Unlocked by Reqs 1–3:", "fast calibrated search, tail guards, and clean hooks run live."),
        ("Beats online grids:", "outperforms static rules (+10.5 pp) and an 18-rule grid (+4.2 pp)."),
        ("Zero-risk shadow gate:", "replays candidates on live logs to block unsafe swaps."),
    ], space_after=13)
    s10.shapes.add_picture(str(FIGS / "slide10_online.png"), Inches(4.16), Inches(0.92), Inches(5.48), Inches(4.32))

    # ==========================================================================
    # SLIDE 11: CONCLUSIONS, TRADEOFFS & LIMITATIONS
    # ==========================================================================
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_header(s11, "Conclusions, Tradeoffs & Limitations", 11)
    add_left_bullets(s11, [
        ("Meets all 3 requirements:", "140× calibrated search, p99 safety, and ~60-line vLLM hooks."),
        ("Explicit tradeoffs:", "policy-only scope (no kernel edits) and -17% vs. -21% raw E2E."),
        ("Online scope limits:", "6h trigger + 1h tune lags sub-hour bursts; single-node KV pool."),
    ], space_after=12)
    s11.shapes.add_picture(str(FIGS / "slide11_progression.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 12: INFORMAL REFERENCES (ALL >= 16 PT CALIBRI)
    # ==========================================================================
    s12 = prs.slides.add_slide(blank)
    set_slide_bg(s12)
    add_header(s12, "References", 12)

    refs = [
        ("• vLLM — ", "Kwon et al., PagedAttention for LLM Serving, SOSP 2023."),
        ("• SGLang — ", "Zheng et al., RadixAttention & Structured LLM Programs, NeurIPS 2024."),
        ("• LeCaR — ", "Vietri et al., Learning Cache Replacement (LRU vs. LFU), HotStorage 2018."),
        ("• UniCache — ", "Ouyang, Qiao & Xing, Workload-Aware Prefix Cache Eviction, SIGMETRICS 2026."),
        ("• Continuum — ", "Li et al., Multi-Turn Agent Scheduling with KV Cache TTL, arXiv:2511.02230."),
        ("• Glia — ", "Hamadanian et al., Multi-Agent AI for Systems Design, arXiv:2510.27176."),
        ("• VibeServe — ", "Kamahori, Li, Peter & Kasikci, Agent-Built LLM Serving, arXiv:2605.06068."),
        ("• RSI-InferenceBench — ", "Long-Horizon Self-Improving Inference Benchmark, rsi-inference.com."),
        ("• Traces — ", "Qin et al., Mooncake (FAST 2025), plus Bailian, Chutes & FreeInference logs."),
    ]

    tb_r = s12.shapes.add_textbox(Inches(0.42), Inches(0.90), Inches(9.16), Inches(4.30))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True
    tf_r.margin_left = tf_r.margin_right = tf_r.margin_top = tf_r.margin_bottom = 0

    for idx, (tag, cite) in enumerate(refs):
        p = tf_r.paragraphs[0] if idx == 0 else tf_r.add_paragraph()
        p.line_spacing = 1.10
        p.space_after = Pt(5.5)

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
    add_header(s13, "Appendix: Single-Service Drift — Chutes 112h (Calibrated AISim)", 13)
    s13.shapes.add_picture(
        str(OUT_PPTX.parent / "final_trace1_single_chutes.png"),
        Inches(1.52), Inches(0.88), Inches(6.96), Inches(4.40)
    )

    # ==========================================================================
    # PRESENTER NOTES EMBEDDED IN EVERY SLIDE
    # ==========================================================================
    notes = [
        (s1, """SLIDE 1 — Title (~15s)
• Hi everyone, we're Team 8. Today we're presenting our work on making coding-agent autoresearch safe, interpretable, and practical for live LLM serving—specifically joint KV-cache eviction and request scheduling."""),

        (s2, """SLIDE 2 — Motivation: Static Policies Flip (~45s)
• In LLM serving, latency is governed by two coupled control choices: which prefix KV blocks stay in GPU memory, and which queued requests enter the next batch.
• Look at the 4 traces on the right (evaluated in our GH200-calibrated simulator):
  - Shared-prefix chat (T#1): UniCache wins (64%).
  - Agentic coding (Bailian): LFU wins (51%), while UniCache drops to 44%.
  - Long-output decode (T#3): Session-aware Continuum wins (45%).
  - Multi-turn agents (FreeInference): LeCaR wins (54%).
• Four workloads, four different winners. Fixed heuristics are clean and safe, but static—whenever traffic shifts, performance degrades.
• Segue: ML systems engineers need automated adaptation, so let's look at why existing paradigms aren't yet production-ready."""),

        (s3, """SLIDE 3 — Prior Work: Production Requirements & Tradeoffs (~55s)
• Prior work is very effective at what it targets, and falls into three broad paradigms (left table):
  1. Hand-crafted & session-aware rules (like LRU, LeCaR, UniCache, Continuum): safe and interpretable, but static—they can't adapt when workloads shift.
  2. Simulator-based agent systems (like Glia): multi-agent search boosts quality and adapts, but untuned simulators create large sim-to-real gaps, raw metrics get gamed, and generated code is often verbose.
  3. Real-GPU / full-engine agent loops (like VibeServe and RSI-InferenceBench): achieve strong speedups by running on 1-to-1 GPUs or editing core engine internals, but sacrifice iteration speed (impractical online), code reviewability (engine forks), and tail safety.
• Right triangle: To deploy autoresearch in live production, an engineer needs ALL THREE requirements at once:
  1. Fast + Accurate Verification (fast enough for live online loops, accurate on real GPUs),
  2. Tail-Latency Safety (no gaming Goodput by starving slow paying users),
  3. Interpretability (small, reviewable policy code rather than sprawling engine forks).
• No free lunch—our thesis: we satisfy all 3 requirements simultaneously, accepting small, bounded tradeoffs in unconstrained peak speedup and scope to unlock safe live online adaptation that beats static heuristics."""),

        (s4, """SLIDE 4 — System Design: Satisfying All Three Requirements Online (~60s)
• Our key architectural insight is separating vLLM's fixed data plane (CUDA kernels & PagedAttention) from one expressive, coupled control-plane hook (evict + order_queue):
  1. Fast + Accurate Verification (Box 2): Because our hook never mutates GPU kernels, one offline profiling sweep on physical GH200 (Qwen3-32B-FP8, vLLM 0.33, 13K KV blocks, 32 max seqs) calibrates AISim's data plane once—replaying 140x faster on CPU (-0.7 pp vs +23.5 pp error). Tradeoff: one-time sweep + ~1.8 pp residual.
  2. Tail Safety (Box 4): Candidates pass an AST safety gate and optimize smooth mean E2E latency with a hard 1.10x p99 TTFT barrier vs. LRU. Tradeoff: gives up ~4 pp of raw average speedup to eliminate tail starvation.
  3. Interpretability (Box 3): A 3-role Claude Opus team (<=30 sims, <=1h, ~$6/run)—Researcher proposes, blind Auditor checks tail metrics, and Causal Ablator strips non-contributing lines—producing one ~60-line policy.py shared unmodified by AISim and vLLM (Box 5). Tradeoff: control-plane policy only (no kernel edits).
  4. Live Online Loop (Bottom bar): Together, 1-3 make live deployment practical—sustained drift over a 6h window triggers a 1h background search, and shadow replay on unseen live logs gates hot-swaps. Tradeoff: hour-scale reaction, not sub-hour flash spikes."""),

        (s5, """SLIDE 5 — Headline Result: Beats Static Policies Across Workloads (~45s)
• Before dissecting each requirement, here is the headline check: even with our p99 safety gate and 60-line modular hook, do we still beat hand-crafted heuristics?
• Yes—across unseen Held-Out splits (n=3 averages in Calibrated AISim), our 3-role team beats every static heuristic and session-aware Continuum (+2.7 to +6.0 pp over the strongest baseline per trace).
• On Bailian (top right), Ours (62.5%, shown as 63%) even exceeds the clairvoyant Eviction-Only Oracle OPT (53.3%) by +9.2 pp by coordinating queue order with cache retention."""),

        (s6, """SLIDE 6 — Req 1 (Fast + Accurate): Calibration Transfers to Real GPUs (~50s)
• Now let's test Requirement 1: can CPU simulation replace 1-to-1 GPUs in the search loop?
• Top chart (T#2 on physical GH200): Tuning in the untuned simulator hides queue stalls—policies average 1.65x p99 TTFT (up to 3.03x) and underperform calibrated search by 5 pp on real GH200 (+27 pp vs +32 pp).
• Across 12 transfer runs, one-time calibration tracks real GH200 Goodput within 1.8 pp MAE at 140x speed—that 1.8 pp residual is our bounded price for not burning a dedicated GPU per trial.
• Bottom chart (single policies replayed back-to-back on GH200 vs. AISim): T#2 Team (+28 sim vs +32 GPU), T#2 Evict (+18 vs +19), Bailian (+12 vs +14), and T#1 (+12 vs +12) transfer zero-change.
• Boundary case (*T#3): Latency reduction transfers (-14% sim vs -13% GPU), while Goodput is +17 pp sim vs +2 pp GPU because GH200 LRU sits at 23s TTFT—far past the binary 2s cutoff."""),

        (s7, """SLIDE 7 — Req 2 (Tail Safety): Guarded Objective & Its Bounded Cost (~50s)
• Requirement 2: how do we stop reward hacking, and what does safety cost ("no free lunch")?
• Top-left: Raw 0/1 Goodput has a hard cliff at 2s TTFT—zero gradient past 2s, causing 19x-27x p99 blowups when optimized directly on T#3.
• Middle table (12 runs across 4 traces): Optimizing unguarded Mean E2E latency (Glia-style) lowers mean latency by -21%, but starves slow requests in 7/12 runs (1.71x avg p99, 4.61x worst).
• Look at our explicit tradeoff (Ours, E2E + 1.1x Gate): we give up 4 pp of unconstrained mean latency reduction (-17% vs -21%) in exchange for cutting p99 from 1.71x avg (4.61x worst) down to 0.90x avg (1.19x worst, 11/12 runs within 1.1x)."""),

        (s8, """SLIDE 8 — Req 3 (Interpretability): Clean Hook vs. Full-Engine Edits (~45s)
• Requirement 3: what do we trade off by restricting agents to one Python file instead of full-engine edits (VibeServe-style)?
• Scope boundary: we deliberately give up low-level CUDA/kernel optimization and focus strictly on serving policy.
• Within policy optimization (same Claude Opus model, 30 trials, 1h budget, guarded objective on T#1-T#3, n=3), giving the agent 68 Rust engine files (52K LOC) provides ZERO speed advantage over our single Python hook (-34%/-27%/-12% vs -32%/-25%/-11%) because full-engine search wastes trials on compile/invariant errors.
• Below: Instead of 237 added LOC across 4 Rust files (trapped in a sim fork), our Causal Ablator prunes policy.py by 60% (~149 -> 60-65 LOC) that plugs straight into real vLLM."""),

        (s9, """SLIDE 9 — Req 3 (Hook Scope): Why Eviction & Queue Order Must Be Joint (~40s)
• Follow-up on Requirement 3: why didn't that narrow 60-line hook lose policy performance? Because it jointly exposes BOTH coupled control levers—eviction AND queue ordering:
  - Eviction alone keeps prefixes warm, but short requests still stall behind long FIFO jobs.
  - Scheduling alone reorders the queue, but evicts shared prefixes (breaking the 1.1x p99 limit on T#2 at 1.14x).
  - Exposing both together wins on Bailian (+17.9 pp), FreeInf (+12.3 pp), and 7/9 traces overall—capturing the policy bottleneck without opening up the whole engine."""),

        (s10, """SLIDE 10 — Online Deployment: Safe Multi-Day Adaptation (~55s)
• Put Requirements 1, 2, and 3 together—fast calibrated search, tail safety, and a clean hot-swappable hook—and live multi-day adaptation becomes practical.
• Top plot: 90-hour (1.29M-request) continuous 3-regime stream (T#1 Chat -> Bailian Code -> T#3 Reasoning).
  - Pre-tuned Single-Window (red) goes stale and collapses below default LRU in Phase 3 (33.3% vs 41.0%).
  - Online 18-Heuristic Grid (blue) adapts hourly (58.0% avg) but suffers 21/90 hours of p99 violations.
  - Ours (green, n=3): 6h drift trigger fires two 1h background re-tunes (h36, h64); shadow replay on recent unseen live logs blocks risky >1.10x candidates, reaching 62.2% Goodput (+4.2 pp over Grid, +10.5 pp over LRU) with only 4/90 transition violation hours.
• Bottom table col 2 (Chutes 112h single-service trace, plot in Slide 13): an early re-tune lifts unseen Day-2 surge Goodput to 40.6% (+11.1 pp over Grid, +13.3 pp over LRU)."""),

        (s11, """SLIDE 11 — Conclusions, Tradeoffs & Limitations (~45s)
• Wrapping up: the progressive ablation on the right follows our exact 3 requirements:
  1. + Offline GH200 calibration closes the +23.5 pp sim gap to -0.7 pp (at 140x CPU speed).
  2. + Tail-guarded latency surrogate stops 27x / 4.6x p99 blowups (trading -17% vs -21% raw mean latency).
  3. + 3-role team, Causal Ablator & online shadow gate deliver 60-line vLLM hooks (+32 pp on physical GH200) and safe multi-day gains (+4.2 pp 90h, +11.1 pp surge).
• Honest "no free lunch" boundaries: control-plane policy only (no kernel edits), one-time hardware calibration per GPU/model, single-node KV scope, and hour-scale drift reaction (6h window + 1h search lags sub-hour flash bursts).
• Happy to take questions!"""),

        (s12, """SLIDE 12 — References
• Key prior systems & trace benchmarks referenced throughout the talk."""),

        (s13, """SLIDE 13 — Appendix: Chutes 112h Single-Service Production Trace (Q&A Backup)
• Backup details if asked about single-service natural drift vs. multi-regime shifts:
  - 112 continuous server-hours (4.7 days at 6.0x load, 179K requests) from Chutes production chat.
  - At t=15h, 6h rolling Goodput drops >=12 pp for 2 consecutive hourly checks, triggering ONE 1h background 3-role re-tune on [9h, 15h). Candidate passes shadow gate (0.90x p99) and deploys at h16.
  - 20 hours later (h36-41), an unseen Day-2 traffic surge hits: Default LRU drops to 27.3%, Single-Window pre-trace is 27.0%, Online 18-heuristic Grid Selector reaches 29.5%, while our Online 3-Role Agent holds 40.6 +/- 0.9% (+13.3 pp over LRU, +11.1 pp over Grid), lifting 112h overall Goodput to 84.65 +/- 0.08%."""),
    ]
    for sl, txt in notes:
        set_notes(sl, txt)

    prs.save(str(OUT_PPTX))
    print("Saved 13-slide Calibri PPTX with citations & appendix to", OUT_PPTX)


if __name__ == "__main__":
    build()
