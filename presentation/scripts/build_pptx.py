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
    # SLIDE 2: PROBLEM — STATIC POLICIES FLIP ACROSS WORKLOADS
    # ==========================================================================
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2)
    add_header(s2, "Problem: Static Serving Policies Flip Across Workloads", 2)
    add_left_bullets(s2, [
        ("Coupled decisions:", "admission order and prefix eviction jointly drive serving latency."),
        ("No universal static rule:", "the best policy depends on the workload—and flips after shifts."),
        ("Our goal:", "use coding agents to synthesize workload-adapted policies automatically."),
    ], top=0.98, width=3.68, height=3.36, font_pt=16.0, space_after=13)
    s2.shapes.add_picture(str(FIGS / "slide2_flipping.png"), Inches(4.18), Inches(0.90), Inches(5.46), Inches(3.55))
    add_box(s2, 0.36, 4.50, 9.28, 0.56, C_SOFT, C_BORDER, [
        [("SLO Goodput: ", True, C_BLUE),
         ("% of requests served with TTFT ≤ 2 s and mean ITL ≤ 50 ms.", False, C_INK)]
    ], align=PP_ALIGN.LEFT, font_pt=16)

    # ==========================================================================
    # SLIDE 3: PRIOR WORK — WHAT WORKS VS. WHAT'S MISSING
    # ==========================================================================
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header(s3, "Prior Work: What Works & What's Missing", 3)

    h3_l = s3.shapes.add_textbox(Inches(0.36), Inches(0.96), Inches(4.32), Inches(0.36))
    tf3_l = h3_l.text_frame; tf3_l.word_wrap = True
    tf3_l.margin_left = tf3_l.margin_right = tf3_l.margin_top = tf3_l.margin_bottom = 0
    r3_l = tf3_l.paragraphs[0].add_run()
    r3_l.text = "What existing systems do well"
    r3_l.font.name = FONT_SANS; r3_l.font.size = Pt(18); r3_l.font.bold = True; r3_l.font.color.rgb = C_INK

    add_left_bullets(s3, [
        ("Hand-crafted rules (LRU, UniCache, Continuum):", "fast, simple, highly interpretable policies proven on real GPUs."),
        ("Multi-agent tuning (Glia):", "role-based workflows explore system designs with clear reasoning logs."),
        ("Engine-rewriting agents (VibeServe):", "automated search discovers deep, workload-specific optimizations."),
    ], top=1.42, width=4.32, height=2.92, font_pt=16.0, space_after=13, left=0.36, dot_color=C_BLUE)

    div3 = s3.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(4.86), Inches(0.98), Inches(0.015), Inches(3.30))
    div3.fill.solid(); div3.fill.fore_color.rgb = C_BORDER; div3.line.fill.background()

    h3_r = s3.shapes.add_textbox(Inches(5.08), Inches(0.96), Inches(4.56), Inches(0.36))
    tf3_r = h3_r.text_frame; tf3_r.word_wrap = True
    tf3_r.margin_left = tf3_r.margin_right = tf3_r.margin_top = tf3_r.margin_bottom = 0
    r3_r = tf3_r.paragraphs[0].add_run()
    r3_r.text = "What they miss"
    r3_r.font.name = FONT_SANS; r3_r.font.size = Pt(18); r3_r.font.bold = True; r3_r.font.color.rgb = C_INK

    add_left_bullets(s3, [
        ("1. Accurate simulation:", "uncalibrated sims mislead search; real-GPU search is too slow."),
        ("2. Tail-latency safety:", "optimizing Goodput or mean latency starves slow requests."),
        ("3. Clean interface:", "full-engine edits create brittle forks instead of a simple hook."),
        ("4. Online adaptation:", "offline-tuned policies go stale when live workloads shift."),
    ], top=1.42, width=4.56, height=2.92, font_pt=16.0, space_after=11, left=5.08, dot_color=C_RED)

    add_box(s3, 0.36, 4.50, 9.28, 0.56, C_BLUE_SOFT, C_BLUE, [
        [("Our approach: ", True, C_BLUE),
         ("solve all four gaps in one end-to-end online autoresearch system.", False, C_INK)]
    ], align=PP_ALIGN.LEFT, font_pt=16)

    # ==========================================================================
    # SLIDE 4: SYSTEM DESIGN — HOW WE FIX ALL FOUR GAPS
    # ==========================================================================
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4)
    add_header(s4, "System Design: How We Fix All Four Gaps", 4)
    add_left_bullets(s4, [
        ("1. Calibrated sim:", "GH200 sweeps fit AISim for faithful replay at 140× speed."),
        ("2. Guarded objective:", "mean latency + a 1.1× p99 gate stops tail starvation."),
        ("3. Pruned Python hook:", "3-role team outputs one clean file for AISim & vLLM."),
        ("4. Gated online loop:", "drift check + shadow replay enable safe live swaps."),
    ], width=3.10, space_after=9)
    s4.shapes.add_picture(str(FIGS / "slide4_arch.png"), Inches(3.56), Inches(0.92), Inches(6.05), Inches(4.32))

    # ==========================================================================
    # SLIDE 5: RESULT 1 — ADAPTS ACROSS DIVERSE WORKLOADS
    # ==========================================================================
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header(s5, "Result 1: Adapts Across Diverse Workloads", 5)
    add_left_bullets(s5, [
        ("Wins across workloads:", "beats the best static heuristic and Continuum on every trace."),
        ("Joint synergy:", "exceeds the eviction-only oracle on Bailian by also ordering the queue."),
        ("Tail-safe gains:", "lifts Goodput without starving non-session requests."),
    ], space_after=14)
    s5.shapes.add_picture(str(FIGS / "slide5_main_eval.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 6: RESULT 2 (GAP 1) — CALIBRATION ENABLES REAL-GPU TRANSFER
    # ==========================================================================
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header(s6, "Result 2 (Gap 1): Calibration Enables Real-GPU Transfer", 6)
    add_left_bullets(s6, [
        ("Untuned sim misleads:", "hides queue stalls during search and breaks p99 tail limits."),
        ("Faithful timing fit:", "predicts real GH200 Goodput within 1.8 pp across 12 runs."),
        ("Zero-change transfer:", "policies tuned in CPU sim run directly in vLLM on GH200."),
    ], space_after=14)
    s6.shapes.add_picture(str(FIGS / "slide6_gh200.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 7: RESULT 3 (GAP 2) — GUARDED OBJECTIVE STOPS TAIL STARVATION
    # ==========================================================================
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header(s7, "Result 3 (Gap 2): Guarded Objective Stops Tail Starvation", 7)
    add_left_bullets(s7, [
        ("Goodput cliff fails:", "binary deadlines give no signal past 2 s, causing huge tail blowups."),
        ("Mean latency starves:", "Glia lowers the average by sacrificing slow requests (4.61× worst p99)."),
        ("Guarded surrogate works:", "smooth latency + a 1.1× p99 gate keeps tails safe (0.90× avg)."),
    ], space_after=13)
    s7.shapes.add_picture(str(FIGS / "slide7_safety.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 8: RESULT 4 (GAP 3) — CLEAN HOOK MATCHES FULL-ENGINE REWRITES
    # ==========================================================================
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header(s8, "Result 4 (Gap 3): Clean Hook Matches Full-Engine Rewrites", 8)
    add_left_bullets(s8, [
        ("No speed penalty:", "matches or beats full Rust engine edits on latency across traces."),
        ("No brittle forks:", "avoids scattering low-level edits across 4 core engine files."),
        ("Pruned & readable:", "Ablator cuts code by 60% into one ~60-line vLLM hook."),
    ], space_after=14)
    s8.shapes.add_picture(str(FIGS / "slide8_interpretability.png"), Inches(4.14), Inches(0.92), Inches(5.50), Inches(4.32))

    # ==========================================================================
    # SLIDE 9: POLICY SCOPE — WHY EVICTION & QUEUE ORDER NEED EACH OTHER
    # ==========================================================================
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9)
    add_header(s9, "Why Joint Scope: Eviction & Queue Order Together", 9)
    add_left_bullets(s9, [
        ("Eviction alone:", "keeps prefixes warm, but long FIFO jobs still block short requests."),
        ("Scheduling alone:", "reorders queues, but evicts shared prefixes and risks tail spikes."),
        ("Joint hook wins:", "coordinates cache retention with batch admission on 7/9 traces."),
    ], space_after=14)
    s9.shapes.add_picture(str(FIGS / "slide9_scope.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 10: RESULT 5 (GAP 4) — SAFE MULTI-DAY ONLINE ADAPTATION
    # ==========================================================================
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10)
    add_header(s10, "Result 5 (Gap 4): Safe Multi-Day Online Adaptation", 10)
    add_left_bullets(s10, [
        ("Static rules go stale:", "pre-tuned policies drop below default LRU after workload shifts."),
        ("Beats heuristic grid:", "3-role search outperforms picking fixed rules online (+4.2 pp, +11.1 pp surge)."),
        ("Zero-risk gating:", "shadow replay on live logs blocks bad swaps with no latency hit."),
    ], space_after=13)
    s10.shapes.add_picture(str(FIGS / "slide10_online.png"), Inches(4.16), Inches(0.92), Inches(5.48), Inches(4.32))

    # ==========================================================================
    # SLIDE 11: CONCLUSIONS & LIMITATIONS
    # ==========================================================================
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_header(s11, "Conclusions & Limitations", 11)
    add_left_bullets(s11, [
        ("Calibrate first:", "offline GPU sweeps enable fast, hardware-faithful search."),
        ("Guard the objective:", "smooth latency + a p99 gate stops reward hacking."),
        ("Constrain & prune:", "one ablated Python hook matches full-engine forks."),
        ("Limitations:", "6h trigger + 1h tune lags sub-hour bursts; single-node scope."),
    ], space_after=10)
    s11.shapes.add_picture(str(FIGS / "slide11_progression.png"), Inches(4.18), Inches(0.92), Inches(5.45), Inches(4.32))

    # ==========================================================================
    # SLIDE 12: INFORMAL REFERENCES (NUMBERED [1]-[8], ALL >= 16 PT CALIBRI)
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
        ("• Traces — ", "Qin et al., Mooncake (FAST 2025), plus Bailian, Chutes & FreeInference logs."),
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

        (s2, """SLIDE 2 — Problem: Static Policies Flip (~45s)
• In LLM serving, latency is governed by two coupled choices: which prefix KV blocks we keep in GPU memory, and which queued requests we admit into the next batch.
• Look at the 4 production/benchmark traces on the right (evaluated in our GH200-calibrated simulator):
  - Shared-prefix chat (T#1): UniCache wins (64%).
  - Agentic coding (Bailian): LFU wins (51%), while UniCache drops to 44%.
  - Long-output decode (T#3): Session-aware Continuum wins (45%).
  - Multi-turn agents (FreeInference): LeCaR wins (54%).
• Four workloads, four different winners. No fixed rule generalizes—and when traffic shifts, static policies degrade.
• Note on metric: Goodput = % of requests meeting both TTFT <= 2s and mean ITL <= 50ms.
• Segue: So why not let coding agents write workload-adapted policies automatically? Let's look at prior work."""),

        (s3, """SLIDE 3 — Prior Work: What Works & What's Missing (~45s)
• Existing work falls into two camps, and each does important things well (left):
  - Hand-crafted policies (LRU, UniCache, Continuum) are fast, simple, highly interpretable, and tested on real GPUs.
  - Multi-agent systems like Glia use structured expert roles to search systematically with legible reasoning.
  - Engine-rewriting agents like VibeServe show automated search can uncover deep serving optimizations.
• However, if you want to deploy coding agents on a real production LLM server, four critical pieces are missing (right):
  1. Accurate simulation: uncalibrated simulators mislead search (+23.5 pp error on T#2), while searching directly on GPUs is far too slow.
  2. Tail safety: optimizing Goodput or mean latency alone encourages agents to starve slow requests.
  3. Clean interface: rewriting full engine internals leaves sprawling, brittle forks instead of a clean deployable hook.
  4. Online adaptation: prior agents tune once offline and go stale when live traffic shifts.
• Segue: Our system is designed specifically to fix all four of these gaps."""),

        (s4, """SLIDE 4 — System Design: Fixing All Four Gaps (~60s)
• Here is how our architecture directly solves each of those four problems (1-to-1 with Slide 3):
  1. Calibrated Sim (Box 2): Before any search, we run trace-free synthetic sweeps on a physical NVIDIA GH200 serving Qwen3-32B-FP8 (vLLM 0.33, 13K KV blocks, 32 max seqs). Fitting AISim cuts Goodput error from +23.5 pp to -0.7 pp while replaying 140x faster than real time (~10-30s per replay).
  2. Guarded Objective (Box 4): Every candidate is checked by an AST gate (no I/O, pure fast math) and scored on smooth mean E2E latency with a hard 1.10x p99 TTFT gate vs. LRU.
  3. Pruned Python Hook (Box 3): A 3-role Claude Opus team shares a 30-submission, <=1h budget (~$6/run):
     - Researcher proposes hypotheses and edits a single joint Python file (eviction + queue order).
     - Auditor reviews metrics in blocks without reading code, flagging tail regressions.
     - Ablator spends the final submissions removing any line that doesn't causally help.
     The resulting policy.py runs unmodified in both AISim and real vLLM (Box 5).
  4. Gated Online Loop (Bottom orange bar): In production, an hourly check over a 6h rolling window triggers a 1h re-tune on sustained drift and shadow-tests the new policy on unseen logged traffic before hot-swapping.
• Strict split (Box 1): Agents never see Held-Out traces during search."""),

        (s5, """SLIDE 5 — Result 1: Cross-Workload Adaptation (~45s)
• First, does it adapt across workloads? All bars here are 3-run averages (n=3) on unseen Held-Out splits in Calibrated AISim (rounded % on bars; exact leads in titles).
• Across Mooncake (T#2, T#3), Bailian Coder, and Chutes production chat, our 3-role team beats every static heuristic as well as session-aware Continuum (+2.7 to +6.0 pp lead over the strongest baseline on each trace).
• Notice Bailian (top right): Ours (62.5%, shown as 63%) actually beats the clairvoyant Eviction-Only Oracle OPT (53.3%) by +9.2 pp! Why? Because OPT only sees future cache hits under FIFO queueing, whereas our agent jointly optimizes cache eviction AND queue admission order.
• And unlike static session-priority rules (Continuum), we preserve tail fairness across non-session prompts."""),

        (s6, """SLIDE 6 — Result 2 (Gap 1): Calibration & Real GH200 Transfer (~50s)
• Second: why did offline GPU calibration matter?
• Top chart (T#2 on physical GH200 node gh030): When our team tunes inside the stock untuned simulator, the overly fast sim hides queue stalls—across 3 runs its policies average 1.65x p99 TTFT (up to 3.03x!) when tested honestly, and even its best policy gets 5 pp less Goodput on real GH200 (+27 pp, -39% lat) than the policy tuned in our calibrated sim (+32 pp, -43% lat, 0.75x AISim / 0.81x GPU p99).
• Across 12 eviction transfer runs, calibrated AISim predicts real GH200 Goodput gain within 1.8 pp MAE (0.5 pp hit-rate MAE).
• Bottom chart (single deployed policies on GPU-sized trace slices—note S5 showed n=3 full-split means, whereas here we replay single policies back-to-back on physical GH200 vs. AISim):
  - T#2 Team (+28 sim vs +32 GPU), T#2 Evict (+18 vs +19), Bailian (+12 vs +14), and T#1 (+12 vs +12) transfer zero-change!
  - Honest boundary case (*T#3): Latency reduction transfers (-14% sim vs -13% GPU, +5.2 pp hits), but Goodput gain is +17 pp sim vs +2 pp GPU because GH200 LRU sits at 23s TTFT—deep past the binary 2s Goodput cutoff."""),

        (s7, """SLIDE 7 — Result 3 (Gap 2): Guarded Surrogate Objective vs. Glia (~50s)
• Third: how do we stop reward hacking?
• Look at the top-left loss curve: Goodput is a 0/1 step cliff at 2s TTFT. Once a request misses 2s, delaying it to 400s costs zero extra penalty! When agents optimize raw Goodput directly on T#3, p99 TTFT explodes 19x to 27x (over 300-430 seconds!).
• What if we use Glia's unguarded Mean E2E latency (top right)? It gives a smooth slope, so it's a much better search surrogate—but in our 12-run study across 4 traces (middle table), Glia still starves slow prompts in 7 of 12 runs (1.71x avg p99, 4.61x worst p99) to shave a few extra percent off the mean.
• Adding our 1.1x p99 TTFT gate (Ours) retains nearly the full E2E speedup (-17% vs -21%) while keeping tail p99 safe: 0.90x average vs. 1.71x, and 1.19x worst vs. 4.61x (only 1/12 runs slightly over 1.1x due to tune-to-held-out variance)."""),

        (s8, """SLIDE 8 — Result 4 (Gap 3): Clean Hook vs. Full-Engine Rewrites (~45s)
• Fourth: do we lose performance by restricting the agent to one Python hook instead of letting it rewrite the Rust serving engine like VibeServe?
• We gave the exact same Claude Opus model, budget (30 submissions, 1h), and guarded objective access to 68 Rust engine files (52K LOC) on T#1, T#2, and T#3 (n=3 each).
• Top table: Our narrow Python hook matches or slightly beats Full-Engine Rust edits on the scored metric (Mean E2E latency: -34% vs -32% on T#1, -27% vs -25% on T#2, -12% vs -11% on T#3). Why? Full-engine agents burn submissions on compile/audit errors and search a huge space, whereas our hook focuses search right on the bottleneck.
• Look at the code difference below: Full-Engine scatters ~237 added LOC of raw pointer/lease edits across 4 Rust files—trapping the policy in the simulator. Our Ablator prunes policy.py by 60% (from ~149 LOC down to 65 LOC on T#1-T#3, 60 LOC across all 9 traces) that plugs straight into real vLLM."""),

        (s9, """SLIDE 9 — Why Joint Scope: Eviction + Queue Order (~40s)
• Quick ablation on why that single hook exposes BOTH cache eviction and queue ordering:
  - Prefix-bound T#1: Eviction drives most of the gain (+8.6 pp), joint reaches +10.9 pp.
  - Contended T#2: Scheduling-only (+18.6*) actually breaks the p99 tail limit (1.14x) because reordering without cache coordination thrashes prefixes; Joint (+19.4 pp) stays tail-safe.
  - Bailian & FreeInference: Strong synergy—neither lever alone comes close to Joint (+17.9 pp and +12.3 pp).
• Across all 9 benchmark traces, Joint wins mean latency on 7/9 traces. (Caveat for Q&A: on extreme decode-bound T#3, scheduling-only gets higher Goodput, +29.7 vs +15.3 pp, though Joint matches/beats on latency.)"""),

        (s10, """SLIDE 10 — Result 5 (Gap 4): Multi-Day Online Adaptation (~55s)
• Finally, what happens over multiple days of continuous live serving when traffic drifts?
• Top plot: a 90-hour (1.29M-request) continuous 3-regime stream—30h of Shared-Prefix Chat (T#1), shifting to 30h of Agentic Coding (Bailian), shifting to 30h of Long-Output Reasoning (T#3).
  - Red dash-dot (Single-Window): tuned once before hour 0. Great in Phase 1 (77%), but goes stale and collapses BELOW default LRU in Phase 3 (33.3% vs 41.0%!).
  - Blue dashed (Heuristic Grid): every hour, sweeps an 18-cell grid of hand-written eviction x scheduling pairs on recent logs. Better (58.0% avg), but suffers 21/90 hours of p99 tail violations!
  - Green solid (Ours, n=3): our 6h rolling drift detector triggers two 1h background re-tunes (yellow bands at h36 and h64). Shadow replay on unseen live logs gates every swap (actually blocking risky 1.12x-1.20x swaps on r2/r3!), reaching 62.2% average Goodput (+4.2 pp over Grid, +10.5 pp over LRU) with only 4/90 transition violation hours.
• And on a separate 112h Chutes single-service production trace (table col 2, full plot in Appendix Slide 13), an early re-tune lifts unseen Day-2 surge Goodput from 27.3% (LRU) / 29.5% (Grid) to 40.6% (+11.1 pp over Grid!)."""),

        (s11, """SLIDE 11 — Conclusions & Progressive Ablation (~45s)
• To wrap up, the waterfall on the right summarizes why every piece of our design is necessary:
  1. Naive single-agent + untuned sim + raw Goodput -> +23.5 pp sim gap and 27x p99 tail blowup.
  2. + Offline GH200 calibration -> closes sim gap to -0.7 pp, but raw Goodput still causes 19-27x p99 blowups.
  3. + Tail-guarded latency surrogate -> restores tail safety (1.0x p99), but leaves ~149-line unpruned static code.
  4. + 3-role team, causal Ablator & online shadow gate -> +32 pp on physical GH200, 60-line readable vLLM hooks (-60% LOC), and +4.2 pp (90h) / +11.1 pp (surge) over online heuristic grids.
• Limitations & Future Work: Because we confirm drift over a 6h window plus a 1h search, sub-hour flash spikes aren't caught instantaneously (hybrid fast-grid fallback + background agent synthesis helps), and extending our single-node hook to multi-node / disaggregated KV pools is our next step.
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
