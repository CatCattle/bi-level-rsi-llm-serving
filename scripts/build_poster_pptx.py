"""Build an Outstanding-Paper-level, 15-second-readable A2 CUHK-SZ CSC6203 Poster
uniting BOTH independent real-hardware testbeds (1,438 runs across Ascend 910C, A100, and T4).

Preserves all 6 official CUHK-SZ brand chrome elements while adopting a modern
NeurIPS/OSDI Best-Poster floating card architecture with zero cryptic abbreviations.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PPTX = Path(
    "/Users/catcattle/.gemini/antigravity/brain/24dc47a2-f616-4a25-8159-2034951ffbff/"
    ".user_uploaded/media_1797407061188_864a5efa.pptx"
)
OUT_PPTX = ROOT / "F9_Final_Poster.pptx"

FIG_PIPELINE = ROOT / "results" / "unified_figures" / "fig0_unified_pipeline.png"
FIG_MAIN = ROOT / "results" / "poster_assets" / "poster_unified_main.png"
FIG_POLARITY = ROOT / "results" / "poster_assets" / "poster_unified_polarity.png"
FIG_MARGIN = ROOT / "results" / "poster_assets" / "poster_unified_margin.png"

REPO_URL = "https://github.com/CatCattle/bi-level-rsi-llm-serving"

FONT_SANS = "Helvetica Neue"

# Harmonized Best-Poster Editorial Palette
C_CANVAS = RGBColor(0xF1, 0xF5, 0xF9)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_INK = RGBColor(0x0F, 0x17, 0x2A)
C_BODY = RGBColor(0x33, 0x41, 0x55)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_RULE = RGBColor(0xE2, 0xE8, 0xF0)

C_PURPLE = RGBColor(0x70, 0x30, 0xA0)
C_NAVY = RGBColor(0x1E, 0x3A, 0x8A)
C_COBALT = RGBColor(0x1D, 0x4E, 0xD8)
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)
C_TERRA = RGBColor(0xC2, 0x41, 0x0C)
C_CRIMSON = RGBColor(0xB9, 0x1C, 0x1C)
C_TODO = RGBColor(0xDC, 0x26, 0x26)

C_COBALT_TINT = RGBColor(0xEF, 0xF6, 0xFF)
C_TEAL_TINT = RGBColor(0xF0, 0xFD, 0xFA)
C_PURPLE_TINT = RGBColor(0xFA, 0xF5, 0xFF)
C_TERRA_TINT = RGBColor(0xFF, 0xF7, 0xED)
C_ROSE_TINT = RGBColor(0xFE, 0xF2, 0xF2)
C_SLATE_TINT = RGBColor(0xF8, 0xFA, 0xFC)


def add_soft_shadow(shape) -> None:
    spPr = shape._element.spPr
    effectLst = OxmlElement("a:effectLst")
    outerShdw = OxmlElement("a:outerShdw")
    outerShdw.set("blurRad", "76200")
    outerShdw.set("dist", "25400")
    outerShdw.set("dir", "5400000")
    outerShdw.set("rotWithShape", "0")
    srgbClr = OxmlElement("a:srgbClr")
    srgbClr.set("val", "0F172A")
    alpha = OxmlElement("a:alpha")
    alpha.set("val", "9000")
    srgbClr.append(alpha)
    outerShdw.append(srgbClr)
    effectLst.append(outerShdw)
    spPr.append(effectLst)


def set_cell_border(cell, color_hex: str = "E2E8F0", width_emu: str = "5000") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        old = tcPr.find(qn(f"a:{edge}"))
        if old is not None:
            tcPr.remove(old)
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", width_emu)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        sf = OxmlElement("a:solidFill")
        clr = OxmlElement("a:srgbClr")
        clr.set("val", color_hex)
        sf.append(clr)
        ln.append(sf)
        tcPr.append(ln)


def add_formatted_runs(p, text: str, font_pt: float, base_color: RGBColor, accent_color: RGBColor) -> None:
    tokens = re.split(r"(\*\*.*?\*\*|@@.*?@@)", text)
    for tok in tokens:
        if not tok:
            continue
        r = p.add_run()
        r.font.name = FONT_SANS
        r.font.size = Pt(font_pt)
        if tok.startswith("**") and tok.endswith("**"):
            r.text = tok[2:-2]
            r.font.bold = True
            r.font.color.rgb = C_INK
        elif tok.startswith("@@") and tok.endswith("@@"):
            r.text = tok[2:-2]
            r.font.bold = True
            r.font.color.rgb = accent_color
        else:
            r.text = tok
            r.font.color.rgb = base_color


def add_modern_card(slide, x: float, y: float, w: float, h: float, num: str, title: str, accent: RGBColor) -> float:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.024
    card.fill.solid()
    card.fill.fore_color.rgb = C_WHITE
    card.line.color.rgb = C_RULE
    card.line.width = Pt(0.85)
    add_soft_shadow(card)

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + 0.22), Inches(y + 0.16), Inches(0.50), Inches(0.36))
    pill.adjustments[0] = 0.28
    pill.fill.solid()
    pill.fill.fore_color.rgb = accent
    pill.line.fill.background()
    tfp = pill.text_frame
    tfp.vertical_anchor = MSO_ANCHOR.MIDDLE
    tfp.margin_left = tfp.margin_right = tfp.margin_top = tfp.margin_bottom = Inches(0.01)
    pp = tfp.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    rp = pp.add_run()
    rp.text = num
    rp.font.name = FONT_SANS
    rp.font.size = Pt(13.5)
    rp.font.bold = True
    rp.font.color.rgb = C_WHITE

    tb = slide.shapes.add_textbox(Inches(x + 0.82), Inches(y + 0.13), Inches(w - 1.02), Inches(0.44))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT_SANS
    r.font.size = Pt(18.0)
    r.font.bold = True
    r.font.color.rgb = C_INK

    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.22), Inches(y + 0.62), Inches(w - 0.44), Inches(0.016))
    rule.fill.solid()
    rule.fill.fore_color.rgb = C_RULE
    rule.line.fill.background()

    return y + 0.72


def add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: List[Tuple[str, str]],
    accent: RGBColor,
    font_pt: float = 13.0,
    space_after_pt: float = 6.0,
    line_spacing: float = 1.18,
) -> None:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after_pt)

        rb = p.add_run()
        rb.text = "▪  "
        rb.font.name = FONT_SANS
        rb.font.size = Pt(font_pt)
        rb.font.bold = True
        rb.font.color.rgb = accent

        if lead:
            rl = p.add_run()
            rl.text = lead + " "
            rl.font.name = FONT_SANS
            rl.font.size = Pt(font_pt)
            rl.font.bold = True
            rl.font.color.rgb = C_INK

        add_formatted_runs(p, body, font_pt, C_BODY, accent)


def add_top_accent_kpi(
    slide, x: float, y: float, w: float, h: float, value: str, line1: str, line2: str, tint: RGBColor, accent: RGBColor
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.08
    card.fill.solid()
    card.fill.fore_color.rgb = tint
    card.line.color.rgb = C_RULE
    card.line.width = Pt(0.75)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.14), Inches(y + 0.05), Inches(w - 0.28), Inches(0.055))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.05), Inches(y + 0.14), Inches(w - 0.10), Inches(h - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.space_after = Pt(4)
    r1 = p1.add_run()
    r1.text = value
    r1.font.name = FONT_SANS
    r1.font.size = Pt(16.0 if len(value) >= 12 else 18.2)
    r1.font.bold = True
    r1.font.color.rgb = accent

    for ln, is_muted in [(line1, False), (line2, True)]:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.line_spacing = 1.12
        r2 = p2.add_run()
        r2.text = ln
        r2.font.name = FONT_SANS
        r2.font.size = Pt(10.0 if not is_muted else 9.3)
        r2.font.bold = not is_muted
        r2.font.color.rgb = C_INK if not is_muted else C_MUTED


def add_picture_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float) -> Tuple[float, float]:
    from PIL import Image

    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    cx = x + (max_w - w) / 2.0
    cy = y + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))
    return w, h


def build_poster() -> None:
    prs = Presentation(str(TEMPLATE_PPTX))
    slide = prs.slides[0]

    # Preserve ONLY official CUHK-SZ brand chrome
    keep_names = {
        "Google Shape;91;p13",
        "Google Shape;92;p13",
        "Google Shape;93;p13",
        "Google Shape;96;p13",
        "Google Shape;97;p13",
        "Google Shape;121;p13",
    }
    for sh in list(slide.shapes):
        if sh.name not in keep_names:
            sp = sh._element
            sp.getparent().remove(sp)
        elif sh.name == "Google Shape;91;p13" and sh.has_text_frame:
            sh.text_frame.paragraphs[0].runs[0].text = "MDS5110  Natural Language Processing"
        elif sh.name == "Google Shape;92;p13" and sh.has_text_frame:
            sh.text_frame.paragraphs[0].runs[0].text = "NLP Course of CUHK-SZ"

    canvas = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(2.97), Inches(16.54), Inches(20.07))
    canvas.fill.solid()
    canvas.fill.fore_color.rgb = C_CANVAS
    canvas.line.fill.background()
    slide.shapes._spTree.remove(canvas._element)
    slide.shapes._spTree.insert(2, canvas._element)

    # =====================================================================
    # MASTHEAD (y = 0.68 .. 2.86)
    # =====================================================================
    tb_title = slide.shapes.add_textbox(Inches(0.55), Inches(0.68), Inches(15.44), Inches(1.16))
    tf = tb_title.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for idx, line in enumerate([
        "Bi-Level Recursive Self-Improvement for Low-Budget",
        "LLM Serving Configuration Auto-Tuning Across Hardware",
    ]):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 1.12
        r = p.add_run()
        r.text = line
        r.font.name = FONT_SANS
        r.font.size = Pt(27.5)
        r.font.bold = True
        r.font.color.rgb = C_INK

    tb_meta = slide.shapes.add_textbox(Inches(0.60), Inches(1.90), Inches(15.34), Inches(0.90))
    tfm = tb_meta.text_frame
    tfm.word_wrap = True
    meta_lines = [
        [("Authors: ", C_INK, True, None), ("Haoyu Lin, Tengxin Li", C_BODY, False, None), ("   ·   ", C_MUTED, False, None), ("Student IDs: ", C_INK, True, None), ("226040381, 226040371", C_BODY, False, None)],
        [("Email: ", C_INK, True, None), ("226040381@link.cuhk.edu.cn", C_BODY, False, None), ("   ·   ", C_MUTED, False, None), ("Code & Data: ", C_INK, True, None), (REPO_URL, C_NAVY, True, REPO_URL)],
    ]
    for idx, segs in enumerate(meta_lines):
        pm = tfm.paragraphs[0] if idx == 0 else tfm.add_paragraph()
        pm.alignment = PP_ALIGN.CENTER
        pm.space_after = Pt(4)
        for txt, col, bld, href in segs:
            r = pm.add_run()
            r.text = txt
            r.font.name = FONT_SANS
            r.font.size = Pt(14.0 if href else 14.8)
            r.font.bold = bld
            r.font.color.rgb = col
            if href:
                r.hyperlink.address = href

    # =====================================================================
    # TWO-COLUMN BALANCED CARD GRID (y = 3.16 .. 22.84)
    # =====================================================================
    LX, LW = 0.28, 7.86
    RX, RW = 8.40, 7.86

    # --- CARD 01: Problem, Task & Key Idea (y = 3.16 .. 8.38, h = 5.22) ---
    c1_y = add_modern_card(slide, LX, 3.16, LW, 5.22, "01", "Task, Problem & Key Idea", C_PURPLE)
    add_bullets(
        slide,
        LX + 0.24,
        c1_y + 0.02,
        LW - 0.48,
        2.68,
        [
            (
                "The Task:",
                "Given an LLM and live traffic load, find the fastest vLLM startup config out of **5,000+ choices** within just **12 real hardware trials** without crashing or missing tail-latency limits.",
            ),
            (
                "Why Existing Tuners Fail:",
                "Black-box Optuna TPE wastes @@up to 86% of trials on crashes@@, static rules break when hardware or traffic shifts, and throughput-only tuning fails under bursty overload.",
            ),
            (
                "Our Key Idea:",
                "Instead of relying on text prompts alone, our optimizer **writes and improves its own Python filtering & ranking code** across workloads, with AST sandboxing and **latency-margin feedback** tested on T4.",
            ),
        ],
        accent=C_PURPLE,
        font_pt=13.2,
        space_after_pt=6.0,
    )

    kpi_y = c1_y + 2.78
    kpi_h = 1.48
    kpi_gap = 0.14
    kpi_w = (LW - 0.48 - 3 * kpi_gap) / 4.0
    kpis = [
        ("1,438 Runs", "3 Hardware Stacks", "Ascend 910C · A100 · T4", C_PURPLE_TINT, C_PURPLE),
        ("100% Dev Pass", "All Unseen Search Runs", "vs. 0–33% Optuna TPE", C_COBALT_TINT, C_COBALT),
        ("+52.7 tok/s", "Pure Code Gain", "Zero Search-Time LLM", C_TEAL_TINT, C_TEAL),
        ("2.33× Gain", "Blind 90s SLO Fix", "Margin-Aware RSI (T4)", C_TERRA_TINT, C_TERRA),
    ]
    for idx, (val, l1, l2, tint, acc) in enumerate(kpis):
        add_top_accent_kpi(slide, LX + 0.24 + idx * (kpi_w + kpi_gap), kpi_y, kpi_w, kpi_h, val, l1, l2, tint, acc)

    # --- CARD 02: How Bi-Level RSI Works (y = 8.60 .. 15.66, h = 7.06) ---
    c2_y = add_modern_card(slide, LX, 8.60, LW, 7.06, "02", "How Bi-Level RSI Works", C_TEAL)
    add_picture_fit(slide, FIG_PIPELINE, LX + 0.20, c2_y + 0.04, LW - 0.40, 3.36)
    add_bullets(
        slide,
        LX + 0.24,
        c2_y + 3.50,
        LW - 0.48,
        2.68,
        [
            (
                "Zero-LLM Fast Inner Filter:",
                "Frozen Python code rejects unsafe configs and ranks all 5,000+ choices on CPU in **under 20 ms**, enabling **zero search-time LLM calls** or fast LLM-guided search.",
            ),
            (
                "Sandboxed Outer Evolution:",
                "After 4 basic training workloads, a Meta-LLM refines experience rules and rewrites Python code, promoting updates **only after replay checks pass** (plus AST subprocess isolation on T4).",
            ),
            (
                "Search-Time Margin Feedback (T4):",
                "Penalizing tiny latency headroom during search steers the optimizer away from fragile boundary-hugging configs before deployment.",
            ),
        ],
        accent=C_TEAL,
        font_pt=13.2,
        space_after_pt=6.5,
    )

    # --- CARD 03: Dual-Testbed Scope & Headline Comparison (y = 15.88 .. 22.84, h = 6.96) ---
    c3_y = add_modern_card(slide, LX, 15.88, LW, 6.96, "03", "Dual-Testbed Baselines & Headline Results", C_NAVY)
    add_bullets(
        slide,
        LX + 0.24,
        c3_y + 0.02,
        LW - 0.48,
        1.48,
        [
            (
                "Two Independent Testbeds (1,438 Runs):",
                "Evolved on 4 training workloads, then **frozen** and tested strictly within each stack: **Testbed A** (Ascend 910C 7B/14B + A100 7B, 960 runs) & **Testbed B** (Tesla T4 3B + Speculative, 478 runs).",
            ),
        ],
        accent=C_NAVY,
        font_pt=12.8,
        space_after_pt=4.0,
    )

    rows_data: List[List[str]] = [
        ["Method (12-Trial Budget)", "910C Mixed", "910C Decode", "T4 Decode", "T4 Crashes"],
        ["Default Config (1 trial)", "0 / 1 fail", "0 / 1 fail", "1 / 1 pass", "0.0%"],
        ["Optuna TPE (Black-Box)", "1 / 3  (5.3 cr)", "2 / 3 · 613 tok/s", "0 / 3  (0% feas)", "86.1%"],
        ["TPE + Safety Guard", "1 / 3  (2.7 cr)", "2 / 3 · 613 tok/s", "2 / 3 (14% feas)", "41.7%"],
        ["Rules Only (No Code)", "3 / 3  (7.0 Q)", "3 / 3 · 904 tok/s", "3 / 3 (W5: 92%)", "0.0% (W5)"],
        ["Ours: Evolved Code (0 LLM)", "3 / 3  (0 cr)", "3 / 3 · 904 tok/s", "3 / 3 (100% feas)", "0.0%"],
        ["Ours: Bi-Level / Margin RSI", "3 / 3  (3.3 Q)", "3 / 3 · 911 tok/s", "3 / 3 · 490 tok/s", "0.0%"],
    ]
    tbl_w = LW - 0.48
    tbl_shape = slide.shapes.add_table(len(rows_data), 5, Inches(LX + 0.24), Inches(c3_y + 1.18), Inches(tbl_w), Inches(4.42))
    tbl = tbl_shape.table
    col_widths = [2.42, 1.32, 1.48, 1.48, 1.00]
    tot_w = sum(col_widths)
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw * tbl_w / tot_w)

    for ri, row in enumerate(rows_data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = C_NAVY
            elif ri in (5, 6):
                cell.fill.fore_color.rgb = C_COBALT_TINT
            elif ri % 2 == 0:
                cell.fill.fore_color.rgb = C_SLATE_TINT
            else:
                cell.fill.fore_color.rgb = C_WHITE
            set_cell_border(cell, "E2E8F0", "4500")

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_SANS
            r.font.size = Pt(11.4 if ri > 0 else 11.2)
            is_ours = ri in (5, 6)
            is_bad = (ri == 2 and ci in (3, 4))
            r.font.bold = (ri == 0) or (is_ours and ci in (0, 1, 2, 3, 4)) or is_bad
            if ri == 0:
                r.font.color.rgb = C_WHITE
            elif is_bad:
                r.font.color.rgb = C_CRIMSON
            elif is_ours and ci in (1, 3, 4):
                r.font.color.rgb = C_TEAL
            elif is_ours:
                r.font.color.rgb = C_NAVY
            else:
                r.font.color.rgb = C_INK

    tb_fn = slide.shapes.add_textbox(Inches(LX + 0.24), Inches(c3_y + 5.70), Inches(LW - 0.48), Inches(0.46))
    tff = tb_fn.text_frame
    tff.word_wrap = True
    p_fn = tff.paragraphs[0]
    p_fn.line_spacing = 1.12
    r_fn = p_fn.add_run()
    r_fn.text = "Comparisons are strictly within each testbed (never cross-testbed raw speed). Row 6 shows Full M8/M100 on 910C and Margin-RSI on T4 Decode (0% crashes); Evolved Code hits 0.0 crashes on 910C under offline static-guard replay."
    r_fn.font.name = FONT_SANS
    r_fn.font.size = Pt(9.6)
    r_fn.font.italic = True
    r_fn.font.color.rgb = C_MUTED

    # --- CARD 04: Main Results (y = 3.16 .. 10.64, h = 7.48) ---
    c4_y = add_modern_card(slide, RX, 3.16, RW, 7.48, "04", "Main Results: Code Gains, Safety & 7B→14B Transfer", C_COBALT)
    add_picture_fit(slide, FIG_MAIN, RX + 0.18, c4_y + 0.02, RW - 0.36, 3.55)
    add_bullets(
        slide,
        RX + 0.24,
        c4_y + 3.68,
        RW - 0.48,
        2.96,
        [
            (
                "Replicated Across Hardware Stacks:",
                "Cut Ascend search trials by @@52%@@ vs. Rules Only (3.3 vs. 7.0), while hitting @@100% feasible zero-LLM exploration@@ and **95%–100% crash recall (0 false rejects)** on Tesla T4.",
            ),
            (
                "Pure Code-Rewrite Payoff:",
                "Upgrading frozen Python code alone added @@+52.7 tok/s@@ on unseen Ascend decode traffic and eliminated all T4 speculative SLO misses (67% → 100% feasible).",
            ),
            (
                "Zero-Shot 7B → 14B Model Transfer:",
                "7B-evolved code transferred directly to Ascend **14B** at @@345 tok/s with 0 crashes@@, matching Optuna TPE (345 tok/s) while eliminating its **4 crashes per run**.",
            ),
        ],
        accent=C_COBALT,
        font_pt=13.2,
        space_after_pt=6.5,
    )

    # --- CARD 05: Key Discovery — Dual Polarity Reversal (y = 10.86 .. 16.92, h = 6.06) ---
    c5_y = add_modern_card(slide, RX, 10.86, RW, 6.06, "05", "Key Discovery: Hardware & Traffic Bottlenecks Reverse", C_TERRA)
    add_picture_fit(slide, FIG_POLARITY, RX + 0.18, c5_y + 0.02, RW - 0.36, 3.40)
    add_bullets(
        slide,
        RX + 0.24,
        c5_y + 3.52,
        RW - 0.48,
        1.78,
        [
            (
                "Ascend 910C vs. A100 Stack Flip:",
                "Lowering memory cap sped up @@105 of 105@@ Ascend pairs (high memory crashed **56%–85%**). On A100, high memory had **0/13 OOMs** while eager mode failed @@all 35 trials@@—blind transfer falsely rejected **17% OK configs**.",
            ),
            (
                "Traffic Overlap Flips Speculation:",
                "On T4, identical 5-gram decoding swings from pure overhead at 0% copy (0.4% accept) to a @@3.49× token-latency speedup@@ at 100% copy (71.3% accept).",
            ),
        ],
        accent=C_TERRA,
        font_pt=12.8,
        space_after_pt=5.5,
    )

    # --- CARD 06: Closing the Tail-Latency Cliff & Key Limitation (y = 17.14 .. 22.84, h = 5.70) ---
    c6_y = add_modern_card(slide, RX, 17.14, RW, 5.70, "06", "Closing the Tail-Latency Cliff & Key Limitation", C_CRIMSON)

    add_picture_fit(slide, FIG_MARGIN, RX + 0.16, c6_y + 0.06, 3.86, 3.96)

    col_x = RX + 4.12
    col_w = RW - 4.34

    # Teal Callout Box: Causal Diagnosis & 2.33x Fix
    fix_bg = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(col_x), Inches(c6_y + 0.08), Inches(col_w), Inches(1.94))
    fix_bg.adjustments[0] = 0.05
    fix_bg.fill.solid()
    fix_bg.fill.fore_color.rgb = C_TEAL_TINT
    fix_bg.line.fill.background()

    fix_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(col_x), Inches(c6_y + 0.08), Inches(0.08), Inches(1.94))
    fix_bar.fill.solid()
    fix_bar.fill.fore_color.rgb = C_TEAL
    fix_bar.line.fill.background()

    tffx = slide.shapes.add_textbox(Inches(col_x + 0.16), Inches(c6_y + 0.13), Inches(col_w - 0.24), Inches(1.84)).text_frame
    tffx.word_wrap = True
    tffx.margin_left = tffx.margin_right = tffx.margin_top = tffx.margin_bottom = Inches(0.02)
    pf0 = tffx.paragraphs[0]
    pf0.space_after = Pt(4)
    rf0 = pf0.add_run()
    rf0.text = "Closing the Cliff: Margin-Aware RSI"
    rf0.font.name = FONT_SANS
    rf0.font.size = Pt(12.2)
    rf0.font.bold = True
    rf0.font.color.rgb = C_TEAL
    pf1 = tffx.add_paragraph()
    pf1.line_spacing = 1.18
    add_formatted_runs(
        pf1,
        "A 5-group factorial test showed 0/15 joint passes under 14.9%-accept speculation. **Search-Time Margin-Aware RSI** switched speculation off, lifting blind 90s compliance @@2.33× (33.3% → 77.8%)@@ with **100% token-delay pass** (Post-Hoc gained **0%**).",
        11.2,
        C_BODY,
        C_TEAL,
    )

    # Crimson Callout Box: Key Limitation
    lim_bg = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(col_x), Inches(c6_y + 2.14), Inches(col_w), Inches(1.92))
    lim_bg.adjustments[0] = 0.05
    lim_bg.fill.solid()
    lim_bg.fill.fore_color.rgb = C_ROSE_TINT
    lim_bg.line.fill.background()

    lim_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(col_x), Inches(c6_y + 2.14), Inches(0.08), Inches(1.92))
    lim_bar.fill.solid()
    lim_bar.fill.fore_color.rgb = C_CRIMSON
    lim_bar.line.fill.background()

    tfl = slide.shapes.add_textbox(Inches(col_x + 0.16), Inches(c6_y + 2.19), Inches(col_w - 0.24), Inches(1.82)).text_frame
    tfl.word_wrap = True
    tfl.margin_left = tfl.margin_right = tfl.margin_top = tfl.margin_bottom = Inches(0.02)
    pl0 = tfl.paragraphs[0]
    pl0.space_after = Pt(4)
    rl0 = pl0.add_run()
    rl0.text = "Key Limitation & Open Boundaries"
    rl0.font.name = FONT_SANS
    rl0.font.size = Pt(12.2)
    rl0.font.bold = True
    rl0.font.color.rgb = C_CRIMSON
    pl1 = tfl.add_paragraph()
    pl1.line_spacing = 1.18
    add_formatted_runs(
        pl1,
        "Margin-RSI trades **5.1% blind speed** and cannot overcome @@T4 +16% bandwidth saturation@@ (on Ascend +10% overload, 0/24 primary RSI runs met joint SLOs), while fine ranking inside narrow feasible bands stays weak. Next: port Margin-RSI to 910C/14B.",
        11.2,
        C_BODY,
        C_CRIMSON,
    )

    # Reproducibility Strip
    rep = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(RX + 0.20), Inches(c6_y + 4.24), Inches(RW - 0.40), Inches(0.58))
    rep.adjustments[0] = 0.22
    rep.fill.solid()
    rep.fill.fore_color.rgb = C_SLATE_TINT
    rep.line.color.rgb = C_RULE
    rep.line.width = Pt(0.75)
    tfr = rep.text_frame
    tfr.word_wrap = True
    tfr.vertical_anchor = MSO_ANCHOR.MIDDLE
    tfr.margin_left = tfr.margin_right = Inches(0.14)
    tfr.margin_top = tfr.margin_bottom = Inches(0.02)

    pr = tfr.paragraphs[0]
    pr.alignment = PP_ALIGN.CENTER
    pr.space_after = Pt(2)
    r_pre = pr.add_run()
    r_pre.text = "Reproducibility  ·  "
    r_pre.font.name = FONT_SANS
    r_pre.font.size = Pt(10.8)
    r_pre.font.bold = True
    r_pre.font.color.rgb = C_NAVY
    r_mid = pr.add_run()
    r_mid.text = "1,438 Real Runs (910C · A100 · T4)  ·  Frozen Code  ·  AST Sandbox & 15 Unit Tests"
    r_mid.font.name = FONT_SANS
    r_mid.font.size = Pt(10.6)
    r_mid.font.color.rgb = C_BODY

    pr2 = tfr.add_paragraph()
    pr2.alignment = PP_ALIGN.CENTER
    r_url = pr2.add_run()
    r_url.text = REPO_URL
    r_url.font.name = FONT_SANS
    r_url.font.size = Pt(10.8)
    r_url.font.bold = True
    r_url.font.color.rgb = C_NAVY
    r_url.hyperlink.address = REPO_URL

    prs.save(str(OUT_PPTX))
    print(f"Saved unified Outstanding-Paper A2 Poster: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    build_poster()
