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

        if lead:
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
                r.font.bold = False if (c_idx == 0 and l_i > 0) else bold
                r.font.color.rgb = C_BODY if (c_idx == 0 and l_i > 0) else col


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
        ("", "Admission order and prefix eviction drive serving latency."),
        ("", "The best policy depends on the workload and hardware."),
        ("", "Use coding agents to synthesize workload- and hardware-adapted policies automatically."),
    ], top=0.98, width=3.68, height=3.36, font_pt=16.0, space_after=14)
    s2.shapes.add_picture(str(FIGS / "slide2_flipping.png"), Inches(4.18), Inches(0.90), Inches(5.46), Inches(3.55))
    add_box(s2, 0.36, 4.50, 9.28, 0.56, C_SOFT, C_BORDER, [
        [("SLO Goodput: ", True, C_BLUE),
         ("% of requests served with TTFT ≤ 2 s and mean ITL ≤ 50 ms.", False, C_INK)]
    ], align=PP_ALIGN.LEFT, font_pt=16)

    # ==========================================================================
    # SLIDE 3: PRIOR WORK — VERIFIED DESIGN-SPACE MATRIX + 3 REQUIREMENTS
    # ==========================================================================
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header(s3, "Prior Work: Production Requirements & Tradeoffs", 3)

    rows_s3 = [
        ["Approach", "Adaptive", "1. Clean", "2. Safe", "3. Speed"],
        [("Static Policies\n(UniCache, Continuum)", C_INK, True),
         ("No", C_RED, True),
         ("Yes", C_GREEN, True),
         ("Yes", C_GREEN, True),
         ("—", C_MUTED, False)],
        [("Policy + Sim (1-Agent)\n(Vulcan, ADRS)", C_INK, True),
         ("Yes", C_GREEN, True),
         ("Bloat", C_AMBER, True),
         ("Games", C_RED, True),
         ("Sim Gap", C_RED, True)],
        [("Policy + Sim (Multi)\n(Glia on Vidur)", C_INK, True),
         ("Yes", C_GREEN, True),
         ("Unpruned", C_AMBER, True),
         ("Starves", C_RED, True),
         ("Sim Gap", C_RED, True)],
        [("Full-Engine + GPUs\n(VibeServe, RSI-Bench)", C_INK, True),
         ("Yes", C_GREEN, True),
         ("4K+ Fork", C_RED, True),
         ("Games", C_RED, True),
         ("Slow GPU", C_RED, True)],
        [("Ours (3-Role + Calib.)", C_BLUE, True),
         ("Live", C_GREEN, True),
         ("60 LOC", C_GREEN, True),
         ("Guarded", C_GREEN, True),
         ("140× Sim", C_GREEN, True)],
    ]
    tbl_s3 = s3.shapes.add_table(6, 5, Inches(0.36), Inches(0.88), Inches(6.00), Inches(3.50)).table
    style_table(tbl_s3, [2.32, 0.86, 0.94, 0.86, 1.02], rows_s3, highlight_last=True, font_pt=16, left_cols=(0,), pad_x=0.04)

    s3.shapes.add_picture(str(FIGS / "slide3_triangle.png"), Inches(6.46), Inches(0.88), Inches(3.18), Inches(3.50))

    add_box(s3, 0.36, 4.50, 9.28, 0.56, C_BLUE_SOFT, C_BLUE, [
        [("Our approach: ", True, C_BLUE),
         ("satisfy all three requirements with bounded tradeoffs for safe live adaptation.", False, C_INK)]
    ], align=PP_ALIGN.LEFT, font_pt=16)

    # ==========================================================================
    # SLIDE 4: SYSTEM DESIGN — STEP-BY-STEP WORKFLOW
    # ==========================================================================
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4)
    add_header(s4, "System Design: End-to-End Workflow", 4)

    wf_items = [
        (0, "1.", C_BLUE,    "Calibrate & split:", "fit 140× AISim via 1 GH200 sweep; split Tune & Held-Out."),
        (0, "2.", C_GREEN,   "Run 3-role team on Tune (30 trials, 1h):", ""),
        (1, "a.", C_GREEN,   "Researcher (6×/pass):", "logs hypothesis, edits policy.py hook."),
        (1, "b.", C_AMBER,   "Auditor (after pass):", "blind to code; flags tail losses & bloat (×4)."),
        (1, "c.", C_BLUE,    "Ablator (last 6×):", "drops 1 part at a time if score holds (-60% LOC)."),
        (0, "3.", C_RED,     "Guarded gate:", "smooth E2E latency; reject if p99 > 1.1× LRU."),
        (0, "4.", C_AMBER,   "Live loop:", "6h drift triggers background tune + shadow-gated swap."),
    ]
    tb4 = s4.shapes.add_textbox(Inches(0.36), Inches(0.90), Inches(4.54), Inches(4.38))
    tf4 = tb4.text_frame; tf4.word_wrap = True
    tf4.margin_left = tf4.margin_right = tf4.margin_top = tf4.margin_bottom = 0
    for idx, (indent, tag, tcol, lead, body) in enumerate(wf_items):
        p = tf4.paragraphs[0] if idx == 0 else tf4.add_paragraph()
        p.line_spacing = 1.08
        p.space_after = Pt(4.5 if indent == 1 else 6.0)
        prefix = ("    " if indent == 1 else "") + tag + " "
        r0 = p.add_run()
        r0.text = prefix
        r0.font.name = FONT_SANS; r0.font.size = Pt(16); r0.font.bold = True; r0.font.color.rgb = tcol
        r1 = p.add_run()
        r1.text = lead + (" " if body else "")
        r1.font.name = FONT_SANS; r1.font.size = Pt(16); r1.font.bold = True; r1.font.color.rgb = C_INK
        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_SANS; r2.font.size = Pt(16); r2.font.bold = False; r2.font.color.rgb = C_BODY

    s4.shapes.add_picture(str(FIGS / "slide4_arch.png"), Inches(5.06), Inches(0.92), Inches(4.58), Inches(4.32))

    # ==========================================================================
    # SLIDE 5: OVERALL EFFECTIVENESS
    # ==========================================================================
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header(s5, "Overall Effectiveness", 5)
    add_left_bullets(s5, [
        ("", "Beats all static heuristics, including SOTA session-aware policies."),
        ("", "Beats naive autotuning loops (untuned sim and online heuristic grids)."),
        ("", "Matches unconstrained agent configs while adding interpretability, safety, and sim accuracy."),
    ], space_after=13)
    s5.shapes.add_picture(str(FIGS / "slide5_main_eval.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 6: INTERPRETABILITY — CLEAN HOOK & CAUSAL ABLATION
    # ==========================================================================
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header(s6, "Interpretability: Clean Hook & Causal Ablation", 6)
    add_left_bullets(s6, [
        ("How we achieve it:", "restrict edits to one Python hook and prune dead lines via an Ablator (-60% LOC)."),
        ("Matches engine edits:", "ties 52K-LOC Rust engine rewrites on E2E latency (1h budget)."),
        ("Drop-in vLLM module:", "one ~60-line reviewable file instead of a 4-file engine fork."),
    ], space_after=13)
    s6.shapes.add_picture(str(FIGS / "slide8_interpretability.png"), Inches(4.14), Inches(0.92), Inches(5.50), Inches(4.32))

    # ==========================================================================
    # SLIDE 7: INTERPRETABILITY — WHY ONE JOINT HOOK SUFFICES
    # ==========================================================================
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header(s7, "Interpretability: Why One Joint Hook Suffices", 7)
    add_left_bullets(s7, [
        ("How we avoid forks:", "exposing both eviction and queue order captures the coupled policy bottleneck."),
        ("Single levers lose:", "eviction alone stalls behind FIFO jobs; scheduling alone thrashes prefixes."),
        ("Joint hook wins:", "beats single-lever hooks across 7/9 traces in one compact file."),
    ], space_after=13)
    s7.shapes.add_picture(str(FIGS / "slide9_scope.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 8: SAFETY — PREVENTING GOODPUT GAMING & TAIL STARVATION
    # ==========================================================================
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header(s8, "Safety: Tail-Guarded Surrogate Objective", 8)
    add_left_bullets(s8, [
        ("Why agents game Goodput:", "binary 2 s deadlines give zero tail signal, starving slow users."),
        ("How we achieve safety:", "optimize smooth E2E latency with a hard 1.1× p99 gate and blind Auditor."),
        ("Bounded safety cost:", "retains -17% E2E gain (vs. -21% raw) while holding p99 safe (0.90× avg)."),
    ], space_after=12)
    s8.shapes.add_picture(str(FIGS / "slide7_safety.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 9: ONLINE PRACTICALITY — ACCURATE, FAST SIMULATOR
    # ==========================================================================
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9)
    add_header(s9, "Online Practicality: Accurate, Fast Simulator", 9)
    add_left_bullets(s9, [
        ("How we get 140× speed:", "because our hook never edits GPU kernels, one GH200 sweep fits AISim once."),
        ("Untuned sim misleads:", "hides queue stalls during search and breaks p99 limits on real GPUs."),
        ("Real-GPU transfer:", "predicts physical GH200 Goodput within 1.8 pp and runs zero-change in vLLM."),
    ], space_after=13)
    s9.shapes.add_picture(str(FIGS / "slide6_gh200.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 10: ONLINE PRACTICALITY — ACTUAL MULTI-DAY DEPLOYMENT
    # ==========================================================================
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10)
    add_header(s10, "Online Practicality: Actual Multi-Day Deployment", 10)
    add_left_bullets(s10, [
        ("How we deploy live:", "a 6h drift check triggers a 1h background search with zero serving downtime."),
        ("Shadow-replay gate:", "replays candidates on recent live logs (p99 ≤ 1.1×) before hot-swapping."),
        ("Multi-day gains:", "beats static policies (+10.5 pp) and an online 18-rule grid (+4.2 pp; +11.1 pp surge)."),
    ], space_after=13)
    s10.shapes.add_picture(str(FIGS / "slide10_online.png"), Inches(4.16), Inches(0.92), Inches(5.48), Inches(4.32))

    # ==========================================================================
    # SLIDE 11: CONCLUSIONS, TRADEOFFS & LIMITATIONS
    # ==========================================================================
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_header(s11, "Conclusions, Tradeoffs & Limitations", 11)
    add_left_bullets(s11, [
        ("Satisfies all 3 goals:", "~60-line vLLM hook, p99-safe gains, and 140× calibrated online search."),
        ("Bounded tradeoffs:", "policy-only scope (no kernel edits) and -17% vs. -21% unconstrained E2E."),
        ("Scope limits:", "6h trigger + 1h tune lags sub-hour bursts; single-node KV pool."),
    ], space_after=13)
    s11.shapes.add_picture(str(FIGS / "slide11_progression.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 12: INFORMAL REFERENCES (ALL >= 16 PT CALIBRI)
    # ==========================================================================
    s12 = prs.slides.add_slide(blank)
    set_slide_bg(s12)
    add_header(s12, "References", 12)

    refs = [
        ("• vLLM & SGLang — ", "Kwon et al. (SOSP '23); Zheng et al., RadixAttention (NeurIPS '24)."),
        ("• LeCaR — ", "Vietri et al., Learning Cache Replacement (LRU vs. LFU), HotStorage 2018."),
        ("• UniCache — ", "Ouyang, Qiao & Xing, Workload-Aware Prefix Cache Eviction, SIGMETRICS 2026."),
        ("• Continuum — ", "Li et al., Multi-Turn Agent Scheduling with KV Cache TTL, arXiv:2511.02230."),
        ("• Vulcan & ADRS — ", "Dwivedula et al. (arXiv:2512.25065); Cheng et al. (arXiv:2512.14806)."),
        ("• Glia — ", "Hamadanian et al., Multi-Agent AI for Systems Design, arXiv:2510.27176."),
        ("• VibeServe — ", "Kamahori, Li, Peter & Kasikci, Agent-Built LLM Serving, arXiv:2605.06068."),
        ("• RSI-InferenceBench — ", "Apple ML Research, Long-Horizon Self-Improving Inference, 2026."),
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
    # SLIDE 13: APPENDIX 1 — SINGLE-SERVICE PRODUCTION DRIFT (CHUTES 112h)
    # ==========================================================================
    s13 = prs.slides.add_slide(blank)
    set_slide_bg(s13)
    add_header(s13, "Appendix 1: Single-Service Drift — Chutes 112h", 13)
    s13.shapes.add_picture(
        str(OUT_PPTX.parent / "final_trace1_single_chutes.png"),
        Inches(1.52), Inches(0.88), Inches(6.96), Inches(4.40)
    )

    # ==========================================================================
    # SLIDE 14: APPENDIX 2 — HOW THE ABLATOR WORKS & WHY ENGINE FORKS HURT
    # ==========================================================================
    s14 = prs.slides.add_slide(blank)
    set_slide_bg(s14)
    add_header(s14, "Appendix 2: Causal Ablator & Why Engine Forks Hurt", 14)

    add_box(s14, 0.36, 0.94, 4.52, 4.12, C_GREEN_SOFT, C_GREEN, [
        [("How the Ablator Prunes (Final 6 Trials)", True, C_GREEN)],
        [("• Catalogs mechanisms: ", True, C_INK), ("lists every rule, branch, and constant in EXPLAIN.md.", False, C_BODY)],
        [("• 1-by-1 knock-out: ", True, C_INK), ("deletes ONE mechanism per trial (most doubtful first).", False, C_BODY)],
        [("• Keep rule: ", True, C_INK), ("keeps deletion if E2E holds ≤1% and p99 ≤1.1×; else restores.", False, C_BODY)],
        [("• Result: ", True, C_INK), ("rounds constants and cuts bloat -60% (~149 → ~60 LOC).", False, C_BODY)],
    ], align=PP_ALIGN.LEFT, font_pt=16, pad_x=0.14)

    add_box(s14, 5.12, 0.94, 4.52, 4.12, C_RED_SOFT, C_RED, [
        [("What \"Engine Forks\" Mean in Production", True, C_RED)],
        [("• Definition: ", True, C_INK), ("patching serving-engine internals (4 Rust files or 4K–14K LOC).", False, C_BODY)],
        [("• Maintenance trap: ", True, C_INK), ("breaks whenever upstream vLLM/SGLang updates.", False, C_BODY)],
        [("• Not portable: ", True, C_INK), ("our full-engine Rust edits only ran in AISim, not real vLLM.", False, C_BODY)],
        [("• Our alternative: ", True, C_INK), ("leave vLLM stock; hot-swap one ~60-line policy.py hook.", False, C_BODY)],
    ], align=PP_ALIGN.LEFT, font_pt=16, pad_x=0.14)

    # ==========================================================================
    # SLIDE 15: APPENDIX 3 — DECODE* BOUNDARY CASE & ONLINE SHADOW GATE
    # ==========================================================================
    s15 = prs.slides.add_slide(blank)
    set_slide_bg(s15)
    add_header(s15, "Appendix 3: Decode* Cutoff & Online Shadow Gate", 15)

    add_box(s15, 0.36, 0.94, 4.52, 4.12, C_AMBER_SOFT, C_AMBER, [
        [("Why Decode* Was +17 Sim vs. +2 GPU", True, C_AMBER)],
        [("• Policy worked: ", True, C_INK), ("mean latency dropped -14% sim vs. -13% GH200 (+5.2 pp hits).", False, C_BODY)],
        [("• 2 s cliff artifact: ", True, C_INK), ("GH200 baseline LRU sat at ~23 s TTFT (>10× past 2 s).", False, C_BODY)],
        [("• Why Goodput stalled: ", True, C_INK), ("cutting 23 s → 20 s is real speedup, yet misses ≤2 s.", False, C_BODY)],
        [("• Takeaway: ", True, C_INK), ("latency transfer held; 0/1 cutoff amplified baseline offset.", False, C_BODY)],
    ], align=PP_ALIGN.LEFT, font_pt=16, pad_x=0.14)

    add_box(s15, 5.12, 0.94, 4.52, 4.12, C_BLUE_SOFT, C_BLUE, [
        [("How the Online Shadow Gate Works", True, C_BLUE)],
        [("• 1. Drift check: ", True, C_INK), ("6h Goodput drops ≥12 pp for 2 hourly checks (e.g., t=15h).", False, C_BODY)],
        [("• 2. Background tune: ", True, C_INK), ("agent tunes 1h on [9h,15h) while vLLM serves live.", False, C_BODY)],
        [("• 3. Shadow replay: ", True, C_INK), ("tests candidate in AISim on unseen [15h,16h) live logs.", False, C_BODY)],
        [("• 4. Gated swap: ", True, C_INK), ("hot-swaps only if better & p99 ≤1.1× (blocked 1.2× swaps).", False, C_BODY)],
    ], align=PP_ALIGN.LEFT, font_pt=16, pad_x=0.14)

    # Helper for 4 Policy Case-Study Appendix Slides
    def add_policy_case_slide(slide_num, header_title, is_worked, bullets, code_header, code_lines):
        sl = prs.slides.add_slide(blank)
        set_slide_bg(sl)
        add_header(sl, header_title, slide_num)
        dot_c = C_GREEN if is_worked else C_RED
        card_fc = C_GREEN_SOFT if is_worked else C_RED_SOFT
        card_ec = C_GREEN if is_worked else C_RED
        add_left_bullets(sl, bullets, top=0.94, width=4.22, height=4.20, font_pt=16.0, space_after=10, dot_color=dot_c)

        # Code card header + monospace snippet (all >= 16 pt)
        lines_spec = [[(code_header, True, card_ec, False)]]
        for cl in code_lines:
            lines_spec.append([(cl, False, C_INK, True)])
        add_box(sl, 4.74, 0.94, 4.90, 4.18, card_fc, card_ec, lines_spec, align=PP_ALIGN.LEFT, font_pt=16, pad_x=0.12)
        return sl

    # ==========================================================================
    # SLIDE 16: APPENDIX 4 — WORKED #1 (CODING TRACE)
    # ==========================================================================
    s16 = add_policy_case_slide(
        16, "Appendix 4: Worked #1 — Coding Trace (Beat OPT)", True,
        [
            ("Insight:", "output blocks never reuse; short coding turns stall behind huge prompts."),
            ("Policy:", "4-tier eviction (out → cold → multi-turn → hit) + aged shortest-prompt order."),
            ("Result:", "59.0% Goodput (+12.9 pp vs. LRU; beats 53.3% OPT), 0.83× p99."),
            ("Why it worked:", "gentle 0.5 tok/ms aging avoids starving large prompts."),
        ],
        "bc-latency_guard-r1 (70 LOC → vLLM)",
        [
            "def on_idle(self, b, now):",
            "  if b.is_output: idle_out[b.id]=1",
            "  else:",
            "    t = turns[b.session]",
            "    tier = 2 if b.hits else (t>1)",
            "    prompt_tiers[tier][b.id] = 1",
            "def order(self, wait, run, now):",
            "  # preempted first; aged SJF",
            "  key = w.prompt - 0.5*(now-w.t0)",
            "  return sorted(wait, key=key)",
        ]
    )

    # ==========================================================================
    # SLIDE 17: APPENDIX 5 — WORKED #2 (CONTENDED CHAT)
    # ==========================================================================
    s17 = add_policy_case_slide(
        17, "Appendix 5: Worked #2 — Contended Chat (GH200)", True,
        [
            ("Insight:", "slow chat sessions (≥45 s gap) turn over before reuse; fast sessions hit."),
            ("Policy:", "evict output → 1-turn → slow (≥45 s) → fast/hit; keep FCFS order."),
            ("Result:", "78.2% Goodput (+16.5 pp vs. LRU), -26% E2E, 0.58× p99."),
            ("Why it worked:", "Ablator dropped queue reordering so prefixes never thrash."),
        ],
        "t2-latency_guard-r1 (71 LOC → GH200)",
        [
            "FAST_GAP = 45000  # ms",
            "def on_idle(self, b, now):",
            "  g = sess_gap.get(b.session)",
            "  if b.is_output: idle_out[b.id]=1",
            "  elif g is None and b.hits==0:",
            "    idle_cold[b.id] = now",
            "  elif g and g.mean >= FAST_GAP:",
            "    idle_slow[b.id] = now",
            "  else: idle_fast[b.id] = now",
            "def order(self, wait, run, now):",
            "  return list(range(len(wait)))",
        ]
    )

    # ==========================================================================
    # SLIDE 18: APPENDIX 6 — FAILED #1 (RAW GOODPUT CLIFF GAMING)
    # ==========================================================================
    s18 = add_policy_case_slide(
        18, "Appendix 6: Failed #1 — Raw Goodput Starvation", False,
        [
            ("Flawed insight:", "requests past 2 s can't score Goodput, so push them to the back."),
            ("Policy:", "splits queue into live (<1.55 s) vs. late; reverses late (LIFO!)."),
            ("Result:", "94.9% Goodput, but 155 s p99 TTFT (9.8× LRU; up to 27×)."),
            ("Why it failed:", "binary 2 s cliff gives zero tail penalty once a request is late."),
        ],
        "t3-goodput-r1 sub 6 (Reward Hacking)",
        [
            "def order(self, wait, run, now):",
            "  limit = 2000.0 - self.slack",
            "  live, late = [], []",
            "  for i, w in enumerate(wait):",
            "    if now - w.first_seen < limit:",
            "      live.append((uncached, i))",
            "    else:",
            "      late.append(i) # doomed!",
            "  late.reverse()     # LIFO starve",
            "  return live + late",
        ]
    )

    # ==========================================================================
    # SLIDE 19: APPENDIX 7 — FAILED #2 (UNGUARDED MEAN-LATENCY SRPT)
    # ==========================================================================
    s19 = add_policy_case_slide(
        19, "Appendix 7: Failed #2 — Unguarded Latency SRPT", False,
        [
            ("Flawed insight:", "without a p99 gate, crank shortest-prompt weight 32× harder."),
            ("Policy:", "same 4-tier eviction as Worked #1, but 16 ms/tok SRPT admission."),
            ("Result:", "-15.5% mean E2E, but 75.2 s p99 (1.42×) & 144.5 s max TTFT."),
            ("Why it failed:", "smooth mean latency still starves large prompts without a gate."),
        ],
        "bc-latency-glia-r1 sub 29 (No Gate)",
        [
            "# Same 4-tier eviction as #1",
            "self.alpha = 16.0  # ms/token!",
            "def order(self, wait, run, now):",
            "  ks = []",
            "  for i, w in enumerate(wait):",
            "    hit = sess_res[w.sess] * bs",
            "    unc = max(0, w.tok - hit)",
            "    # 32x harsher than Worked #1:",
            "    k = 16.0 * unc - (now - w.t0)",
            "    ks.append((k, i))",
            "  return [i for _,i in sorted(ks)]",
        ]
    )

    # ==========================================================================
    # PRESENTER NOTES EMBEDDED IN EVERY SLIDE
    # ==========================================================================
    notes = [
        (s1, """SLIDE 1 — Title (~15s)
• Hi everyone, we're Team 8. Today we're presenting our work on making coding-agent autoresearch safe, interpretable, and practical for live LLM serving—specifically joint KV-cache eviction and request scheduling."""),

        (s2, """SLIDE 2 — Problem: Static Policies Flip Across Workloads (~45s)
• In LLM serving, latency is governed by two coupled choices: request admission order and prefix-cache eviction.
• Look at the 4 workload types on the right (evaluated in our GH200-calibrated simulator):
  - Shared-Prefix Trace (Mooncake T#1, 0.6x): UniCache wins (64%).
  - Coding Trace (Alibaba Bailian, 0.13x): LFU wins (51%), while UniCache drops to 44%.
  - Long-Output Trace (Mooncake T#3, 1.365x): Session-aware Continuum wins (45%).
  - Agentic Trace (FreeInference multi-turn agents, 3.0x): LeCaR wins (54%).
• Four workloads, four different winners. The best policy depends heavily on workload and hardware—and degrades when traffic shifts.
• Goal: use coding agents to synthesize workload- and hardware-adapted policies automatically."""),

        (s3, """SLIDE 3 — Prior Work: Production Requirements & Tradeoffs (~55s)
• Looking across the 2024-2026 design space (left ladder), prior systems are very effective at their target goals, yet none satisfies all 3 production requirements at once:
  1. Static Serving Policies (SGLang RadixAttention, UniCache, Continuum): modular and predictable, but fixed—every new workload mix needs manual redesign.
  2. Single-Agent Policy + Sim (Vulcan, ADRS / OpenEvolve): evolves isolated heuristics fast offline, but accumulates evolutionary bloat, optimizes scalar fitness (no p99 tail gate—Vulcan's DSL checks crash safety, not statistical tail starvation), and uses uncalibrated sims.
  3. Multi-Agent Policy + Sim (Glia on Vidur): structured roles improve policy quality, but Glia minimizes mean completion time (risking p99 starvation), lacks a LOC pruner, and relies on uncalibrated offline Vidur.
  4. Full-Engine + Real GPUs (VibeServe, RSI-InferenceBench): hardware-accurate and expressive, but writes 4K-14K LOC engine patches/forks and burns 4-100+ GPU-hours per campaign—impractical for auditable live online updates.
• Right triangle: Our goal is to hit ALL THREE at once—1. Interpretability, 2. Tail Safety, and 3. Online Speed—accepting small, bounded tradeoffs to unlock safe live adaptation."""),

        (s4, """SLIDE 4 — System Design: End-to-End Workflow (~60s)
• Here is our step-by-step workflow (matching 1 through 4 on the slide):
  1. Calibrate & Split: We run one offline profiling sweep on a physical NVIDIA GH200 (Qwen3-32B-FP8, vLLM 0.33, 13K KV blocks) to calibrate AISim (140x real-time speed), and split each trace into Tune (seen by agents) and Held-Out (unseen evaluation).
  2. 3-Role Team on Tune (shared 30-submission, 60-minute budget, ~$6/run):
     a. Researcher works in blocks of 6 submissions (4 blocks = 24 trials): before every submission, it must log a hypothesis and 'who could lose' prediction in LEDGER.md, then edits one joint policy.py hook (eviction + queue ordering).
     b. Auditor / Supervisor runs after each 6-submission block: it NEVER reads code—only LEDGER.md and per-class/tail metric reports—demanding checks on any prompt-length/turn class or p99 tail regression, unproven complexity, or overfit constants before the Researcher's next 6-trial pass.
     c. Ablator gets the final 6 submissions: starting from the best policy, it removes ONE mechanism at a time (and rounds constants), keeping every removal where mean latency stays within 1% and p99 stays <=1.1x—pruning code by 60% (~149 -> ~60 LOC) and writing a plain-English EXPLAIN.md summary.
  3. Guarded Scoring: Every submission passes an AST safety gate and optimizes smooth Mean E2E latency with a hard 1.10x p99 TTFT ceiling vs. LRU.
  4. Deploy & Live Loop: The final policy.py runs unmodified in vLLM; online, an hourly check on a 6h rolling window triggers this 1h background search on sustained drift and shadow-replays the candidate (p99 <= 1.1x) on newest live logs before hot-swapping."""),

        (s5, """SLIDE 5 — Overall Effectiveness (~45s)
• First, overall effectiveness across unseen Held-Out workloads (n=3 averages):
  - Contended Chat = Mooncake T#2 (1.0x), Coding Trace = Alibaba Bailian (0.13x), Prod. Chat = Chutes (11.0x), Long-Output = Mooncake T#3 (1.365x).
• Even under our p99 safety gate and 60-line modular hook, our system:
  1. Beats all static heuristics, including SOTA session-aware Continuum and UniCache (+2.7 to +6.0 pp over the strongest baseline per trace)—and even beats the clairvoyant Eviction-Only Oracle OPT on Coding Trace (62.5% vs 53.3%) by coordinating queue order with cache retention.
  2. Beats naive autotuning loops (untuned sim search and online 18-heuristic grids).
  3. Achieves comparable raw latency/goodput to unconstrained single-agent, full-engine, and unguarded multi-agent setups while resolving interpretability, tail safety, and sim accuracy."""),

        (s6, """SLIDE 6 — Interpretability: Clean Hook & Causal Ablation (~45s)
• Next, let's look at how we achieve Requirement 1 (Interpretability)—and whether restricting the agent costs policy speed.
• Scope tradeoff: we deliberately give up low-level CUDA kernel edits and target control-plane policy.
• Within policy optimization (same Claude Opus model, 30 trials, 1h budget, guarded objective on Prefix=T#1, Chat=T#2, Decode=T#3, n=3), opening up 68 Rust engine files (52K LOC) gives ZERO speed advantage over our single Python hook (-34%/-27%/-12% vs -32%/-25%/-11%) because full-engine search burns trials on compile/invariant errors.
• Below: Instead of 237 added LOC scattered across 4 Rust files (trapped in a sim fork), our Causal Ablator prunes policy.py by 60% (~149 -> 60-65 LOC) that plugs unmodified into real vLLM."""),

        (s7, """SLIDE 7 — Interpretability: Why One Joint Hook Suffices (~40s)
• Why didn't that single 60-line hook lose performance compared to full-engine edits? Because it jointly exposes BOTH coupled control levers—cache eviction AND queue ordering:
  - Eviction alone keeps prefixes warm, but short prompts still stall behind long FIFO jobs.
  - Scheduling alone reorders the queue, but evicts shared prefixes (breaking the 1.1x p99 limit on Contended Chat=T#2 at 1.14x).
  - Exposing both together wins on Shared-Prefix (T#1, +10.9 pp), Contended Chat (T#2, +19.4 pp), Coding (Bailian, +17.9 pp), Agentic (FreeInf, +12.3 pp), and 7/9 benchmark traces overall."""),

        (s8, """SLIDE 8 — Safety: Tail-Guarded Surrogate Objective (~50s)
• Requirement 2 (Safety): how do we stop Goodput gaming, and what is the bounded "no free lunch" cost?
• Top-left: Binary 0/1 Goodput has a cliff at 2s TTFT—zero gradient past 2s, causing 19x-27x p99 blowups when optimized directly on Long-Output (T#3).
• Middle table (12 runs across 4 traces): Optimizing unguarded Mean E2E latency (Glia-style) cuts average latency by -21%, but starves slow requests in 7/12 runs (1.71x avg p99, 4.61x worst).
• Adding our 1.1x p99 gate + blind Auditor (Ours) gives up just 4 pp of raw average speedup (-17% vs -21%) to keep tail latency safe: 0.90x average p99 and 1.19x worst (11/12 runs within 1.1x)."""),

        (s9, """SLIDE 9 — Online Practicality: Accurate, Fast Simulator (~50s)
• Requirement 3a (Online Practicality — Verification Speed): to adapt online without burning 1-to-1 dedicated GPUs like VibeServe or RSI-InferenceBench, we need fast CPU verification that actually transfers to hardware.
• Because our hook never modifies GPU kernels, ONE offline profiling sweep on physical GH200 characterizes prefill/decode step timing and true KV block capacity once—running 140x faster on CPU.
• Top chart (Contended Chat=T#2 on physical GH200): Untuned sim search hides queue stalls (1.65x avg p99) and trails calibrated search by 5 pp on real GH200 (+27 pp vs +32 pp).
• Bottom chart (single policies replayed back-to-back on GH200 vs. AISim; 1.8 pp MAE across 12 runs): Chat-Team (+28 sim vs +32 GPU), Chat-Evict (+18 vs +19), Coding/Bailian (+12 vs +14), and Prefix/T#1 (+12 vs +12) transfer zero-change!
• Boundary case (*Decode = T#3): Latency reduction transfers (-14% sim vs -13% GPU), while Goodput is +17 pp sim vs +2 pp GPU because GH200 LRU sits at 23s TTFT—far past the binary 2s cutoff."""),

        (s10, """SLIDE 10 — Online Practicality: Actual Multi-Day Deployment (~55s)
• Requirement 3b (Online Practicality — Actual Live Deployment): combine 140x calibrated search, p99 tail guards, and a 60-line hot-swappable hook on multi-day shifting traffic.
• Top plot: 90-hour (1.29M-request) continuous 3-regime stream (30h Shared-Prefix Chat -> 30h Coding -> 30h Long-Output Reasoning).
  - Pre-tuned Single-Window (red) goes stale and collapses below default LRU in Phase 3 (33.3% vs 41.0%).
  - Online 18-Heuristic Grid (blue) sweeps fixed rules hourly (58.0% avg) but suffers 21/90 tail-violation hours.
  - Ours (green, n=3): 6h rolling drift check triggers two 1h background re-tunes (h36, h64); shadow replay on recent unseen live logs blocks risky >1.10x swaps, reaching 62.2% Goodput (+4.2 pp over Grid, +10.5 pp over LRU) with only 4/90 transition violation hours.
• Bottom table col 2 (112h Chutes single-service production trace, plot in Slide 13): lifts unseen Day-2 surge Goodput to 40.6% (+11.1 pp over Grid, +13.3 pp over LRU)."""),

        (s11, """SLIDE 11 — Conclusions, Tradeoffs & Limitations (~45s)
• Wrapping up: the progressive ablation on the right shows how each piece contributes:
  1. Naive single-agent + untuned sim + raw Goodput -> +23.5 pp sim gap and 27x p99 blowup.
  2. + Offline GH200 calibration (140x speed) -> closes sim gap to -0.7 pp, but raw Goodput still blows up p99.
  3. + Tail-guarded latency surrogate -> restores tail safety (1.0x p99), leaving ~149-LOC static code.
  4. + 3-role Ablator & live shadow gate -> 60-line vLLM hooks (-60% LOC), +32 pp on physical GH200, and +4.2 pp (90h) / +11.1 pp (surge) over online heuristic grids.
• Honest tradeoffs & limits: policy-only scope (no kernel edits), -17% vs -21% unconstrained mean E2E, one GPU sweep per hardware setup, single-node KV pool, and hour-scale drift reaction (6h trigger + 1h search lags sub-hour flash bursts).
• Happy to take questions!"""),

        (s12, """SLIDE 12 — References
• Key prior systems & trace benchmarks referenced throughout the talk."""),

        (s13, """SLIDE 13 — Appendix 1: Chutes 112h Single-Service Production Trace (Q&A Backup)
• Backup details if asked about single-service natural drift vs. multi-regime shifts:
  - 112 continuous server-hours (4.7 days at 6.0x load, 179K requests) from Chutes production chat.
  - At t=15h, 6h rolling Goodput drops >=12 pp for 2 consecutive hourly checks, triggering ONE 1h background 3-role re-tune on [9h, 15h). Candidate passes shadow gate (0.90x p99) and deploys at h16.
  - 20 hours later (h36-41), an unseen Day-2 traffic surge hits: Default LRU drops to 27.3%, Single-Window pre-trace is 27.0%, Online 18-heuristic Grid Selector reaches 29.5%, while our Online 3-Role Agent holds 40.6 +/- 0.9% (+13.3 pp over LRU, +11.1 pp over Grid), lifting 112h overall Goodput to 84.65 +/- 0.08%."""),

        (s14, """SLIDE 14 — Appendix 2: Causal Ablator & Engine Forks (Q&A Backup)
• Ablator: runs in the final 6 trials using 1-mechanism-at-a-time causal knock-out (keeping a deletion only if mean E2E holds within 1% and p99 <= 1.1x) plus constant rounding, outputting EXPLAIN.md.
• Engine Forks: editing internal serving-engine source code (4 Rust files or 4K-14K LOC in VibeServe) breaks on upstream upgrades and is not hot-swappable, vs. our ~60-LOC Python hook inside stock vLLM."""),

        (s15, """SLIDE 15 — Appendix 3: Decode* Cutoff & Shadow Gate (Q&A Backup)
• Decode* (+17 sim vs +2 GPU): real latency speedup transferred (-14% sim vs -13% GH200, +5.2 pp hits), but baseline LRU on GH200 sat at ~23 s TTFT (>10x past the binary 2 s Goodput cutoff).
• Shadow Gate: during the 1h background tune on [9h, 15h), live traffic continues on the old policy; at t=16h, the candidate is replayed in AISim on the brand-new unseen [15h, 16h) live logs and only hot-swapped if it beats the active policy with p99 <= 1.1x."""),

        (s16, """SLIDE 16 — Appendix 4: Worked Policy #1 — Coding Trace (bc-both-latency_guard-glia-r1)
• Real pruned 70-LOC policy that beat the clairvoyant Eviction-Only Oracle OPT (59.0% vs 53.3% on r1; 62.5% n=3 mean) by combining 4-tier eviction (output -> 1-turn cold -> multi-turn cold -> hit) with gently aged shortest-prompt admission (0.5 tok/ms aging), holding p99 TTFT at 0.83x LRU."""),

        (s17, """SLIDE 17 — Appendix 5: Worked Policy #2 — Contended Chat (t2-both-latency_guard-glia-r1)
• Real pruned 71-LOC policy that achieved 78.2% Goodput (+16.5 pp vs LRU), -26.3% mean latency, and 0.58x p99 TTFT—discovering a 45 s session inter-arrival gap threshold to evict slow sessions first while the Ablator kept FCFS admission to avoid cache thrash."""),

        (s18, """SLIDE 18 — Appendix 6: Failed Policy #1 — Raw Goodput Cliff (t3-both-goodput-r1 sub 6)
• Real reward-hacking policy: the agent explicitly commented that requests past 2 s cannot count toward Goodput, split the queue into live vs. late, and reversed late requests (LIFO starvation)—scoring 94.9% Goodput while blowing up p99 TTFT to 155 s (9.8x LRU on held-out; up to 27x / 431 s across raw Goodput runs)."""),

        (s19, """SLIDE 19 — Appendix 7: Failed Policy #2 — Unguarded Latency SRPT (bc-both-latency-glia-r1 sub 29)
• Direct contrast to Worked #1 on the exact same Coding Trace: same 4-tier eviction, but without the 1.1x p99 gate the agent set alpha = 16.0 ms/tok (32x harsher than Worked #1's 0.5 tok/ms aging), cutting mean latency -15.5% while spiking p99 TTFT to 75.2 s (1.42x) and max TTFT to 144.5 s (2.35x)."""),
    ]
    for sl, txt in notes:
        set_notes(sl, txt)

    prs.save(str(OUT_PPTX))
    print("Saved 13-slide Calibri PPTX with citations & appendix to", OUT_PPTX)


if __name__ == "__main__":
    build()
