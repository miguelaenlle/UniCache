#!/usr/bin/env python3
"""Audit PPTX geometry, font sizes (>=16pt), glyph coverage, wrapping, and render 11 slide PNGs."""
from pathlib import Path
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from PIL import Image, ImageDraw, ImageFont
import io

PPTX_PATH = Path("/Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e/cs498_ml_systems_slides.pptx")
OUT_DIR = Path("/Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e/scratch/pptx_rendered")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 160  # 1600 x 900 px preview

FONT_PATHS = {
    ("Calibri", False): "/Applications/Microsoft Outlook.app/Contents/Resources/DFonts/Calibri.ttf",
    ("Calibri", True): "/Applications/Microsoft Outlook.app/Contents/Resources/DFonts/Calibrib.ttf",
    ("Arial", False): "/System/Library/Fonts/Supplemental/Arial.ttf",
    ("Arial", True): "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ("Courier New", False): "/System/Library/Fonts/Supplemental/Courier New.ttf",
    ("Courier New", True): "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
}


def get_font(name, bold, pt):
    px = int(round(pt * DPI / 72.0))
    p = FONT_PATHS.get((name or "Arial", bool(bold)), FONT_PATHS[("Arial", False)])
    return ImageFont.truetype(p, px)


def rgb_tuple(color_format, default=(15, 23, 42)):
    try:
        if color_format and color_format.rgb:
            rgb = color_format.rgb
            return (rgb[0], rgb[1], rgb[2])
    except Exception:
        pass
    return default


def wrap_runs(draw, runs_info, max_w_px):
    """Word-wrap a paragraph made of styled runs into visual lines."""
    tokens = []
    for txt, font, col in runs_info:
        # Split keeping spaces attached
        parts = txt.split(" ")
        for i, part in enumerate(parts):
            word = part + (" " if i < len(parts) - 1 else "")
            if word:
                tokens.append((word, font, col))
    lines = []
    cur = []
    cur_w = 0
    for word, font, col in tokens:
        w = draw.textlength(word, font=font)
        if cur and cur_w + w > max_w_px + 2:
            lines.append(cur)
            cur = [(word, font, col)]
            cur_w = w
        else:
            cur.append((word, font, col))
            cur_w += w
    if cur:
        lines.append(cur)
    return lines


def draw_text_frame(draw, tf, box_px, slide_idx, label, issues):
    x0, y0, x1, y1 = box_px
    ml = int((tf.margin_left or 0) / 914400 * DPI)
    mr = int((tf.margin_right or 0) / 914400 * DPI)
    mt = int((tf.margin_top or 0) / 914400 * DPI)
    mb = int((tf.margin_bottom or 0) / 914400 * DPI)
    avail_w = max(10, (x1 - x0) - ml - mr)
    avail_h = max(10, (y1 - y0) - mt - mb)

    rendered_paras = []
    total_h = 0
    for p in tf.paragraphs:
        runs_info = []
        max_pt = 16.0
        for r in p.runs:
            pt = r.font.size.pt if r.font.size else 16.0
            if pt < 16.0 - 1e-3:
                issues.append(f"Slide {slide_idx} [{label}]: font size {pt}pt < 16pt ('{r.text}')")
            max_pt = max(max_pt, pt)
            fname = r.font.name or "Arial"
            fbold = bool(r.font.bold)
            col = rgb_tuple(r.font.color)
            runs_info.append((r.text, get_font(fname, fbold, pt), col))
        if not runs_info:
            continue
        lines = wrap_runs(draw, runs_info, avail_w)
        line_mult = p.line_spacing if isinstance(p.line_spacing, float) else 1.18
        lh = int(round((max_pt * DPI / 72.0) * line_mult))
        sa = int(round((p.space_after.pt if p.space_after else 0) * DPI / 72.0))
        rendered_paras.append((lines, lh, sa, p.alignment))
        total_h += len(lines) * lh + sa

    # Remove trailing space_after
    if rendered_paras:
        total_h -= rendered_paras[-1][2]

    if total_h > avail_h + 8:
        issues.append(f"Slide {slide_idx} [{label}]: vertical text overflow ({total_h}px > {avail_h}px)")

    from pptx.enum.text import MSO_ANCHOR
    if tf.vertical_anchor == MSO_ANCHOR.MIDDLE:
        cy = y0 + mt + max(0, (avail_h - total_h) // 2)
    else:
        cy = y0 + mt

    for lines, lh, sa, align in rendered_paras:
        for ln in lines:
            lw = sum(draw.textlength(w.rstrip() if idx == len(ln)-1 else w, font=f) for idx, (w, f, _) in enumerate(ln))
            if align == PP_ALIGN.CENTER:
                cx = x0 + ml + (avail_w - lw) / 2
            elif align == PP_ALIGN.RIGHT:
                cx = x0 + ml + avail_w - lw
            else:
                cx = x0 + ml
            for idx, (w, f, col) in enumerate(ln):
                txt_draw = w.rstrip() if (idx == len(ln)-1 and align in (PP_ALIGN.CENTER, PP_ALIGN.RIGHT)) else w
                draw.text((cx, cy), txt_draw, font=f, fill=col)
                cx += draw.textlength(txt_draw, font=f)
            cy += lh
        cy += sa


def main():
    prs = Presentation(str(PPTX_PATH))
    w_in = prs.slide_width / 914400
    h_in = prs.slide_height / 914400
    print(f"Slide dimensions: {w_in:.3f} x {h_in:.3f} in (Total slides: {len(prs.slides)})")
    issues = []
    if abs(w_in - 10.0) > 1e-3 or abs(h_in - 5.625) > 1e-3:
        issues.append(f"Wrong slide dimensions: {w_in} x {h_in}")

    W_PX = int(round(w_in * DPI))
    H_PX = int(round(h_in * DPI))

    for s_idx, slide in enumerate(prs.slides, start=1):
        img = Image.new("RGB", (W_PX, H_PX), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        for shp in slide.shapes:
            x0 = int(round(shp.left / 914400 * DPI))
            y0 = int(round(shp.top / 914400 * DPI))
            x1 = x0 + int(round(shp.width / 914400 * DPI))
            y1 = y0 + int(round(shp.height / 914400 * DPI))

            if x0 < -2 or y0 < -2 or x1 > W_PX + 2 or y1 > H_PX + 2:
                issues.append(f"Slide {s_idx}: shape '{shp.name}' out of slide bounds ({x0},{y0})-({x1},{y1})")

            if shp.shape_type == MSO_SHAPE_TYPE.PICTURE:
                pic = Image.open(io.BytesIO(shp.image.blob)).convert("RGB")
                pic = pic.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
                img.paste(pic, (x0, y0))
            elif shp.has_table:
                tbl = shp.table
                n_rows = len(tbl.rows)
                row_h = (y1 - y0) / n_rows
                col_ws = [int(round(c.width / 914400 * DPI)) for c in tbl.columns]
                ry = y0
                for r_i in range(n_rows):
                    cx = x0
                    rh = int(round(row_h))
                    for c_i, cw in enumerate(col_ws):
                        cell = tbl.cell(r_i, c_i)
                        fcol = rgb_tuple(cell.fill.fore_color, (255, 255, 255))
                        draw.rectangle([cx, ry, cx + cw, ry + rh], fill=fcol, outline=(203, 213, 225), width=1)
                        if r_i == 0:
                            draw.line([cx, ry + rh, cx + cw, ry + rh], fill=(15, 23, 42), width=2)
                        draw_text_frame(draw, cell.text_frame, (cx, ry, cx + cw, ry + rh),
                                        s_idx, f"table r{r_i}c{c_i}", issues)
                        cx += cw
                    ry += rh
            else:
                # AutoShape or TextBox
                has_fill = False
                try:
                    if shp.fill.type == 1:  # solid
                        fcol = rgb_tuple(shp.fill.fore_color, (255, 255, 255))
                        has_fill = True
                except Exception:
                    pass
                bcol = None
                try:
                    if shp.line and shp.line.fill.type == 1:
                        bcol = rgb_tuple(shp.line.color, None)
                except Exception:
                    pass
                if has_fill or bcol:
                    if (y1 - y0) <= 6:
                        draw.rectangle([x0, y0, x1, y1], fill=fcol if has_fill else bcol)
                    else:
                        draw.rounded_rectangle([x0, y0, x1, y1], radius=8,
                                               fill=fcol if has_fill else None,
                                               outline=bcol, width=2 if bcol else 0)
                if shp.has_text_frame:
                    draw_text_frame(draw, shp.text_frame, (x0, y0, x1, y1), s_idx, shp.name, issues)

        out_p = OUT_DIR / f"slide_{s_idx:02d}.png"
        img.save(out_p)

    # Also test Unicode glyph support in Calibri.ttf
    from fontTools.ttLib import TTFont
    ttf = TTFont(FONT_PATHS[("Calibri", False)])
    cmap = ttf.getBestCmap()
    for ch in "•→↓↑≤×·—Σ":
        if ord(ch) not in cmap:
            issues.append(f"Calibri.ttf missing Unicode glyph U+{ord(ch):04X} ({ch})!")

    if issues:
        print("ISSUES FOUND:")
        for it in issues:
            print("  -", it)
    else:
        print("ALL GEOMETRY, >=16PT FONT, OVERFLOW, AND GLYPH CHECKS PASSED!")


if __name__ == "__main__":
    main()
