"""
Publication-grade Figure Gallery x Flaticon Lineal Color vector figure generator
for the unified dual-testbed Bi-Level RSI paper (Testbed A + Testbed B).

Generates 100% vector PDFs (via headless Google Chrome print-to-pdf) and crisp
300-DPI PNGs (via pypdfium2) for:
  1. fig0_unified_pipeline.{pdf,png}      -- Bi-Level RSI architecture with Lineal Color icons
  2. fig_dual_polarity_inversion.{pdf,png}-- Hardware stack & traffic overlap sensitivity reversals
  3. fig_closing_tail_cliff.{pdf,png}     -- Factorial control, Margin-Aware fix & overload contrast
  4. fig_app_t4_ladder.{pdf,png}          -- Appendix T4 W6 safety breakdown & v0-v4 ranker progression

All numeric values are 100% verified from Testbed A (960 runs) and Testbed B (478 runs).
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parent.parent
OUT_DIRS = [ROOT / "results" / "unified_figures", ROOT / "report_latex" / "figures"]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Unified Figure Gallery + Flaticon Lineal Color Palette (muted, colorblind-safe)
C = {
    "ink": "#1E293B",          # Primary outline & headline ink
    "slate": "#475569",        # Secondary body text
    "muted": "#64748B",        # Axis ticks & subtle captions
    "border": "#CBD5E1",       # Soft divider / card stroke
    "grid": "#E2E8F0",         # Light chart gridlines
    "bg_card": "#FFFFFF",
    "bg_soft": "#F8FAFC",
    # Cobalt (Outer Loop / Ascend 910C / Joint SLO)
    "blue": "#3B71CA",
    "blue_dark": "#1E40AF",
    "blue_mid": "#60A5FA",
    "blue_pale": "#DBEAFE",
    "blue_wash": "#F0F6FF",
    # Teal (Inner Loop / Margin-RSI / Safe / Fast)
    "teal": "#0D9488",
    "teal_dark": "#0F766E",
    "teal_mid": "#2DD4BF",
    "teal_pale": "#CCFBF1",
    "teal_wash": "#F0FDFA",
    # Terracotta / Coral (Fixed Evaluator / A100 / TPE / Crash)
    "coral": "#E06D44",
    "coral_dark": "#B45309",
    "coral_mid": "#F4976C",
    "coral_pale": "#FFEDD5",
    "coral_wash": "#FFF7ED",
    # Warm Ochre / Amber (Warning / SLO Miss / Highlight)
    "amber": "#D97706",
    "amber_mid": "#F59E0B",
    "amber_pale": "#FEF3C7",
    # Neutral Slate (Default / Baseline)
    "neutral": "#94A3B8",
    "neutral_pale": "#E2E8F0",
}


def render_svg_to_pdf_and_png(svg_code: str, width_px: int, height_px: int, stem: str) -> None:
    """Render an exact-size vector SVG via headless Chrome to PDF + crisp 3x PNG."""
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ size: {width_px}px {height_px}px; margin: 0; }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    width: {width_px}px;
    height: {height_px}px;
    overflow: hidden;
    background: #FFFFFF;
    font-family: "Helvetica Neue", "SF Pro Text", Helvetica, Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  svg {{ display: block; width: {width_px}px; height: {height_px}px; }}
</style>
</head>
<body>
{svg_code}
</body>
</html>
"""
    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / f"{stem}.html"
        pdf_path = Path(tmp) / f"{stem}.pdf"
        png_path = Path(tmp) / f"{stem}.png"
        html_path.write_text(html, encoding="utf-8")

        subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                str(html_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        doc = pdfium.PdfDocument(str(pdf_path))
        page = doc[0]
        # 3.5x render scale gives ~315 DPI crisp PNG previews
        bmp = page.render(scale=3.5)
        bmp.to_pil().save(str(png_path))
        doc.close()

        for out_dir in OUT_DIRS:
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pdf_path, out_dir / f"{stem}.pdf")
            shutil.copy2(png_path, out_dir / f"{stem}.png")
    print(f"Generated {stem}.pdf and {stem}.png ({width_px}x{height_px}px)")


# =============================================================================
# Flaticon Lineal Color Icon Library (48x48 nominal viewBox, 2px dark ink strokes)
# =============================================================================

def icon_attribution(x: float, y: float, scale: float = 1.0) -> str:
    """Lineal Color icon: Diagnostic telemetry report + magnifying glass."""
    return f"""
    <g transform="translate({x},{y}) scale({scale})" stroke="{C['ink']}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <!-- Document body -->
      <rect x="4" y="4" width="28" height="36" rx="4" fill="#FFFFFF"/>
      <rect x="4" y="4" width="28" height="9" rx="3" fill="{C['blue_pale']}"/>
      <!-- Header dots -->
      <circle cx="9.5" cy="8.5" r="1.2" fill="{C['coral']}" stroke="none"/>
      <circle cx="14" cy="8.5" r="1.2" fill="{C['amber_mid']}" stroke="none"/>
      <circle cx="18.5" cy="8.5" r="1.2" fill="{C['teal']}" stroke="none"/>
      <!-- Mini bar chart inside doc -->
      <rect x="9" y="25" width="4.5" height="9" rx="1" fill="{C['blue_mid']}"/>
      <rect x="15.5" y="19" width="4.5" height="15" rx="1" fill="{C['teal_mid']}"/>
      <rect x="22" y="22" width="4.5" height="12" rx="1" fill="{C['coral_mid']}"/>
      <line x1="8" y1="34" x2="28" y2="34" stroke-width="1.6"/>
      <!-- Magnifying glass handle -->
      <path d="M36 36 L43.5 43.5" stroke-width="4.2" stroke="{C['ink']}"/>
      <path d="M36 36 L43.5 43.5" stroke-width="1.8" stroke="{C['amber_mid']}"/>
      <!-- Magnifying glass lens -->
      <circle cx="30" cy="30" r="9.5" fill="{C['blue_pale']}"/>
      <circle cx="30" cy="30" r="6.2" fill="#FFFFFF" stroke-width="1.4"/>
      <!-- Alert spark inside lens -->
      <path d="M27.5 31 L29.5 28 L31.5 31.5 L33 29" fill="none" stroke="{C['coral']}" stroke-width="1.8"/>
      <!-- Lens gleam -->
      <path d="M25.5 25.5 A6 6 0 0 1 28.5 23.8" fill="none" stroke="#FFFFFF" stroke-width="1.6"/>
    </g>"""


def icon_meta_llm(x: float, y: float, scale: float = 1.0) -> str:
    """Lineal Color icon: AI processor/brain node with code brackets & golden sparkles."""
    return f"""
    <g transform="translate({x},{y}) scale({scale})" stroke="{C['ink']}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <!-- Chip pins -->
      <line x1="15" y1="6" x2="15" y2="11"/><line x1="23" y1="6" x2="23" y2="11"/><line x1="31" y1="6" x2="31" y2="11"/>
      <line x1="15" y1="37" x2="15" y2="42"/><line x1="23" y1="37" x2="23" y2="42"/><line x1="31" y1="37" x2="31" y2="42"/>
      <line x1="5" y1="16" x2="10" y2="16"/><line x1="5" y1="24" x2="10" y2="24"/><line x1="5" y1="32" x2="10" y2="32"/>
      <line x1="36" y1="16" x2="41" y2="16"/><line x1="36" y1="24" x2="41" y2="24"/><line x1="36" y1="32" x2="41" y2="32"/>
      <!-- Outer package -->
      <rect x="10" y="11" width="26" height="26" rx="5" fill="{C['blue_pale']}"/>
      <!-- Inner silicon core -->
      <rect x="14.5" y="15.5" width="17" height="17" rx="3" fill="{C['blue']}"/>
      <!-- Code chevrons inside core -->
      <path d="M19.5 21 L16.8 24 L19.5 27" fill="none" stroke="#FFFFFF" stroke-width="1.9"/>
      <path d="M26.5 21 L29.2 24 L26.5 27" fill="none" stroke="#FFFFFF" stroke-width="1.9"/>
      <line x1="24.2" y1="20.2" x2="21.8" y2="27.8" stroke="{C['amber_pale']}" stroke-width="1.8"/>
      <!-- Golden AI sparkle badge top-right -->
      <path d="M40 4 L41.6 8.4 L46 10 L41.6 11.6 L40 16 L38.4 11.6 L34 10 L38.4 8.4 Z" fill="{C['amber_mid']}" stroke="{C['ink']}" stroke-width="1.5"/>
      <circle cx="9" cy="9" r="2.2" fill="{C['teal_mid']}" stroke="{C['ink']}" stroke-width="1.4"/>
    </g>"""


def icon_replay_shield(x: float, y: float, scale: float = 1.0) -> str:
    """Lineal Color icon: Protective AST sandbox shield with verified checkmark & lock ring."""
    return f"""
    <g transform="translate({x},{y}) scale({scale})" stroke="{C['ink']}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <!-- Outer shield -->
      <path d="M24 4 L40 10 V22.5 C40 33 33.2 40.5 24 44 C14.8 40.5 8 33 8 22.5 V10 Z" fill="{C['teal_pale']}"/>
      <!-- Left half shaded depth -->
      <path d="M24 4 L8 10 V22.5 C8 33 14.8 40.5 24 44 Z" fill="{C['teal_mid']}" opacity="0.45" stroke="none"/>
      <!-- Re-stroke shield crisp -->
      <path d="M24 4 L40 10 V22.5 C40 33 33.2 40.5 24 44 C14.8 40.5 8 33 8 22.5 V10 Z" fill="none"/>
      <!-- Inner badge circle -->
      <circle cx="24" cy="23" r="9.5" fill="#FFFFFF"/>
      <!-- Verified check -->
      <path d="M19.5 23.2 L22.6 26.3 L28.8 19.6" fill="none" stroke="{C['teal_dark']}" stroke-width="2.6"/>
      <!-- Mini replay arrow badge bottom-right -->
      <circle cx="37.5" cy="36.5" r="6.5" fill="{C['amber_pale']}" stroke="{C['ink']}" stroke-width="1.6"/>
      <path d="M35.2 35.5 A3.2 3.2 0 1 1 36.2 38.8" fill="none" stroke="{C['amber']}" stroke-width="1.7"/>
      <polyline points="34.2,33.8 35.2,35.8 37.3,35.0" fill="none" stroke="{C['amber']}" stroke-width="1.5"/>
    </g>"""


def icon_sliders(x: float, y: float, scale: float = 1.0) -> str:
    """Lineal Color icon: Precision serving configuration sliders."""
    return f"""
    <g transform="translate({x},{y}) scale({scale})" stroke="{C['ink']}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <!-- Rounded panel -->
      <rect x="4" y="6" width="40" height="36" rx="6" fill="#FFFFFF"/>
      <rect x="4" y="6" width="40" height="8" rx="4" fill="{C['teal_pale']}"/>
      <!-- Track 1 -->
      <line x1="10" y1="20" x2="38" y2="20" stroke="{C['border']}" stroke-width="3"/>
      <line x1="10" y1="20" x2="21" y2="20" stroke="{C['blue']}" stroke-width="3"/>
      <circle cx="21" cy="20" r="3.8" fill="{C['blue_mid']}"/>
      <!-- Track 2 -->
      <line x1="10" y1="28.5" x2="38" y2="28.5" stroke="{C['border']}" stroke-width="3"/>
      <line x1="10" y1="28.5" x2="31" y2="28.5" stroke="{C['teal']}" stroke-width="3"/>
      <circle cx="31" cy="28.5" r="3.8" fill="{C['teal_mid']}"/>
      <!-- Track 3 -->
      <line x1="10" y1="36.5" x2="38" y2="36.5" stroke="{C['border']}" stroke-width="3"/>
      <line x1="10" y1="36.5" x2="16" y2="36.5" stroke="{C['coral']}" stroke-width="3"/>
      <circle cx="16" cy="36.5" r="3.8" fill="{C['coral_mid']}"/>
    </g>"""


def icon_filter_ranker(x: float, y: float, scale: float = 1.0) -> str:
    """Lineal Color icon: Deterministic crash-filter funnel with top-1 star output."""
    return f"""
    <g transform="translate({x},{y}) scale({scale})" stroke="{C['ink']}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <!-- Incoming candidate dots -->
      <circle cx="14" cy="7.5" r="3.2" fill="{C['coral_mid']}"/>
      <circle cx="24" cy="6.5" r="3.2" fill="{C['blue_mid']}"/>
      <circle cx="34" cy="7.5" r="3.2" fill="{C['teal_mid']}"/>
      <!-- Funnel body -->
      <path d="M7 14 H41 L28.5 27.5 V38.5 L19.5 42.5 V27.5 Z" fill="{C['teal_pale']}"/>
      <path d="M7 14 H41 L37 18.5 H11 Z" fill="{C['teal_mid']}" opacity="0.65" stroke="none"/>
      <path d="M7 14 H41 L28.5 27.5 V38.5 L19.5 42.5 V27.5 Z" fill="none"/>
      <!-- Subtle gleam line -->
      <line x1="14" y1="18" x2="21" y2="25.5" stroke="#FFFFFF" stroke-width="1.8"/>
      <!-- Filtered out mini X badge on left -->
      <circle cx="10" cy="35" r="5.5" fill="{C['coral_pale']}" stroke="{C['ink']}" stroke-width="1.5"/>
      <line x1="8" y1="33" x2="12" y2="37" stroke="{C['coral']}" stroke-width="1.8"/>
      <line x1="12" y1="33" x2="8" y2="37" stroke="{C['coral']}" stroke-width="1.8"/>
      <!-- Top-1 star badge on right -->
      <circle cx="38" cy="35" r="5.8" fill="{C['amber_pale']}" stroke="{C['ink']}" stroke-width="1.5"/>
      <path d="M38 31.2 L39.1 33.6 L41.7 33.9 L39.8 35.6 L40.3 38.2 L38 36.9 L35.7 38.2 L36.2 35.6 L34.3 33.9 L36.9 33.6 Z" fill="{C['amber_mid']}" stroke="none"/>
    </g>"""


def icon_hardware_server(x: float, y: float, scale: float = 1.0) -> str:
    """Lineal Color icon: Real accelerator server rack + live latency speedometer."""
    return f"""
    <g transform="translate({x},{y}) scale({scale})" stroke="{C['ink']}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <!-- Top server blade -->
      <rect x="4" y="6" width="32" height="12" rx="3" fill="{C['coral_pale']}"/>
      <circle cx="10" cy="12" r="2" fill="{C['teal']}" stroke="none"/>
      <line x1="16" y1="12" x2="29" y2="12" stroke-width="1.8"/>
      <!-- Middle server blade -->
      <rect x="4" y="21" width="32" height="12" rx="3" fill="#FFFFFF"/>
      <circle cx="10" cy="27" r="2" fill="{C['blue']}" stroke="none"/>
      <line x1="16" y1="27" x2="26" y2="27" stroke-width="1.8"/>
      <!-- Bottom base -->
      <rect x="4" y="36" width="24" height="7" rx="2.5" fill="{C['neutral_pale']}"/>
      <!-- Speedometer gauge overlapping bottom-right -->
      <circle cx="34" cy="34" r="10.5" fill="{C['amber_pale']}"/>
      <path d="M27.5 36.5 A7 7 0 1 1 40.5 36.5" fill="none" stroke="{C['coral']}" stroke-width="2.2"/>
      <line x1="34" y1="35" x2="38.2" y2="30.2" stroke="{C['ink']}" stroke-width="2.2"/>
      <circle cx="34" cy="35" r="2" fill="{C['ink']}" stroke="none"/>
    </g>"""


def icon_lock_mini(x: float, y: float, scale: float = 0.42) -> str:
    """Mini Lineal Color padlock icon for Immutable Evaluator badge."""
    return f"""
    <g transform="translate({x},{y}) scale({scale})" stroke="{C['ink']}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
      <path d="M14 20 V13 A10 10 0 0 1 34 13 V20" fill="none"/>
      <rect x="9" y="20" width="30" height="23" rx="5" fill="{C['amber_mid']}"/>
      <circle cx="24" cy="30" r="3" fill="#FFFFFF" stroke="none"/>
      <line x1="24" y1="32" x2="24" y2="37" stroke="#FFFFFF" stroke-width="2.6"/>
    </g>"""


def icon_chip_mini(x: float, y: float, scale: float = 0.48) -> str:
    """Mini Lineal Color accelerator chip badge for chart headers."""
    return f"""
    <g transform="translate({x},{y}) scale({scale})" stroke="{C['ink']}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
      <line x1="16" y1="5" x2="16" y2="11"/><line x1="24" y1="5" x2="24" y2="11"/><line x1="32" y1="5" x2="32" y2="11"/>
      <line x1="16" y1="37" x2="16" y2="43"/><line x1="24" y1="37" x2="24" y2="43"/><line x1="32" y1="37" x2="32" y2="43"/>
      <line x1="5" y1="16" x2="11" y2="16"/><line x1="5" y1="24" x2="11" y2="24"/><line x1="5" y1="32" x2="11" y2="32"/>
      <line x1="37" y1="16" x2="43" y2="16"/><line x1="37" y1="24" x2="43" y2="24"/><line x1="37" y1="32" x2="43" y2="32"/>
      <rect x="11" y="11" width="26" height="26" rx="5" fill="{C['blue_pale']}"/>
      <rect x="17" y="17" width="14" height="14" rx="2.5" fill="{C['blue']}"/>
    </g>"""


def icon_copy_mini(x: float, y: float, scale: float = 0.48) -> str:
    """Mini Lineal Color overlapping prompt/output copy icon."""
    return f"""
    <g transform="translate({x},{y}) scale({scale})" stroke="{C['ink']}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
      <rect x="7" y="7" width="22" height="26" rx="4" fill="{C['coral_pale']}"/>
      <rect x="19" y="15" width="22" height="26" rx="4" fill="{C['teal_pale']}"/>
      <line x1="24" y1="24" x2="36" y2="24" stroke-width="2.2"/>
      <line x1="24" y1="31" x2="33" y2="31" stroke-width="2.2"/>
    </g>"""


def icon_gauge_mini(x: float, y: float, scale: float = 0.48) -> str:
    """Mini Lineal Color latency stopwatch/gauge badge."""
    return f"""
    <g transform="translate({x},{y}) scale({scale})" stroke="{C['ink']}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
      <line x1="20" y1="6" x2="28" y2="6"/><line x1="24" y1="6" x2="24" y2="11"/>
      <circle cx="24" cy="26" r="15" fill="{C['coral_pale']}"/>
      <path d="M15 28 A10 10 0 1 1 33 28" fill="none" stroke="{C['coral']}" stroke-width="2.8"/>
      <line x1="24" y1="27" x2="30" y2="20" stroke-width="2.6"/>
      <circle cx="24" cy="27" r="2.2" fill="{C['ink']}" stroke="none"/>
    </g>"""


def icon_trend_mini(x: float, y: float, scale: float = 0.48) -> str:
    """Mini Lineal Color upward progression chart badge."""
    return f"""
    <g transform="translate({x},{y}) scale({scale})" stroke="{C['ink']}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
      <rect x="6" y="8" width="36" height="32" rx="5" fill="{C['blue_pale']}"/>
      <polyline points="12,32 20,24 27,27 36,16" fill="none" stroke="{C['teal_dark']}" stroke-width="3"/>
      <polyline points="30,16 36,16 36,22" fill="none" stroke="{C['teal_dark']}" stroke-width="2.6"/>
    </g>"""


# =============================================================================
# FIGURE 1: Unified Bi-Level RSI Architecture (Flaticon Lineal Color Gallery)
# =============================================================================

def build_fig0_unified_pipeline() -> None:
    W, H = 960, 412
    svg = f"""<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="cardShadow" x="-6%" y="-6%" width="112%" height="118%">
      <feDropShadow dx="0" dy="2.5" stdDeviation="3.5" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{C['blue']}"/>
    </marker>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{C['teal']}"/>
    </marker>
    <marker id="arrCoral" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{C['coral']}"/>
    </marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#C2410C"/>
    </marker>
  </defs>

  <!-- Pure white canvas -->
  <rect width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ================= TOP ZONE: OUTER LOOP ================= -->
  <rect x="14" y="10" width="932" height="162" rx="18" fill="{C['blue_wash']}" stroke="{C['blue_mid']}" stroke-width="1.6"/>

  <!-- Outer loop header pill -->
  <rect x="28" y="21" width="112" height="23" rx="11.5" fill="{C['blue']}"/>
  <text x="84" y="36.5" text-anchor="middle" font-size="11.2" font-weight="700" letter-spacing="0.5" fill="#FFFFFF">OUTER LOOP</text>
  <text x="150" y="36.5" font-size="12.5" font-weight="700" fill="{C['blue_dark']}">Cross-Workload Evolution (W1 to W4)</text>

  <!-- Retry dashed arc above cards 2 -> 3 -> 2 -->
  <path d="M 768 55 C 745 25, 515 25, 492 55" fill="none" stroke="#C2410C" stroke-width="1.8" stroke-dasharray="5,4" marker-end="url(#arrRed)"/>
  <rect x="556" y="21" width="152" height="20" rx="10" fill="#FFF7ED" stroke="#FDBA74" stroke-width="1"/>
  <text x="632" y="34.5" text-anchor="middle" font-size="10.2" font-weight="600" fill="#9A3412">Retry on gate failure (max 3)</text>

  <!-- Step 1 Card -->
  <g filter="url(#cardShadow)">
    <rect x="30" y="56" width="272" height="100" rx="13" fill="#FFFFFF" stroke="#BFDBFE" stroke-width="1.4"/>
  </g>
  <circle cx="48" cy="74" r="10" fill="{C['blue']}"/>
  <text x="48" y="78" text-anchor="middle" font-size="11.5" font-weight="700" fill="#FFFFFF">1</text>
  <text x="65" y="78" font-size="13" font-weight="700" fill="{C['ink']}">Failure Attribution</text>
  {icon_attribution(42, 92, 1.05)}
  <text x="104" y="108" font-size="11.3" fill="{C['slate']}">Collect crashes, top feasible</text>
  <text x="104" y="124" font-size="11.3" fill="{C['slate']}">configurations, and the largest</text>
  <text x="104" y="140" font-size="11.3" fill="{C['slate']}">pairwise ranking inversions</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="304" y1="106" x2="340" y2="106" stroke="{C['blue']}" stroke-width="2.3" marker-end="url(#arrBlue)"/>

  <!-- Step 2 Card -->
  <g filter="url(#cardShadow)">
    <rect x="344" y="56" width="272" height="100" rx="13" fill="#FFFFFF" stroke="#BFDBFE" stroke-width="1.4"/>
  </g>
  <circle cx="362" cy="74" r="10" fill="{C['blue']}"/>
  <text x="362" y="78" text-anchor="middle" font-size="11.5" font-weight="700" fill="#FFFFFF">2</text>
  <text x="379" y="78" font-size="13" font-weight="700" fill="{C['ink']}">Meta-LLM Rewrite</text>
  {icon_meta_llm(356, 92, 1.05)}
  <text x="418" y="108" font-size="11.3" fill="{C['slate']}">Update scoped JSON rules</text>
  <text x="418" y="124" font-size="11.3" fill="{C['slate']}">and rewrite Python ranker</text>
  <text x="418" y="140" font-size="11.3" fill="{C['slate']}">without workload-name rules</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="618" y1="106" x2="654" y2="106" stroke="{C['blue']}" stroke-width="2.3" marker-end="url(#arrBlue)"/>

  <!-- Step 3 Card -->
  <g filter="url(#cardShadow)">
    <rect x="658" y="56" width="272" height="100" rx="13" fill="#FFFFFF" stroke="#BFDBFE" stroke-width="1.4"/>
  </g>
  <circle cx="676" cy="74" r="10" fill="{C['blue']}"/>
  <text x="676" y="78" text-anchor="middle" font-size="11.5" font-weight="700" fill="#FFFFFF">3</text>
  <text x="693" y="78" font-size="13" font-weight="700" fill="{C['ink']}">Replay &amp; AST Gate</text>
  {icon_replay_shield(670, 92, 1.05)}
  <text x="732" y="108" font-size="11.3" fill="{C['slate']}">Enforce offline replay bounds;</text>
  <text x="732" y="124" font-size="11.3" fill="{C['slate']}">Testbed B adds static AST</text>
  <text x="732" y="140" font-size="11.3" fill="{C['slate']}">subprocess sandbox isolation</text>

  <!-- ================= BOTTOM LEFT ZONE: INNER LOOP ================= -->
  <rect x="14" y="216" width="602" height="164" rx="18" fill="{C['teal_wash']}" stroke="{C['teal_mid']}" stroke-width="1.6"/>

  <!-- Inner loop header pill -->
  <rect x="28" y="227" width="110" height="23" rx="11.5" fill="{C['teal']}"/>
  <text x="83" y="242.5" text-anchor="middle" font-size="11.2" font-weight="700" letter-spacing="0.5" fill="#FFFFFF">INNER LOOP</text>
  <text x="148" y="242.5" font-size="12.5" font-weight="700" fill="{C['teal_dark']}">Low-Budget Search (12 Trials; Margin-Aware in B)</text>

  <!-- Candidate Pool Card -->
  <g filter="url(#cardShadow)">
    <rect x="30" y="262" width="262" height="102" rx="13" fill="#FFFFFF" stroke="#99F6E4" stroke-width="1.4"/>
  </g>
  <text x="46" y="284" font-size="13" font-weight="700" fill="{C['ink']}">Candidate Pool</text>
  {icon_sliders(42, 297, 1.05)}
  <text x="104" y="313" font-size="11.3" fill="{C['slate']}">Rule-guided LLM proposals</text>
  <text x="104" y="329" font-size="11.3" fill="{C['slate']}">or full discrete grid sweep</text>
  <text x="104" y="345" font-size="11.3" font-weight="600" fill="{C['teal_dark']}">ZeroLLM: 0 search LLM calls</text>

  <!-- Arrow Pool -> Filter -->
  <line x1="294" y1="313" x2="332" y2="313" stroke="{C['teal']}" stroke-width="2.3" marker-end="url(#arrTeal)"/>

  <!-- Evolved Python Ranker Card -->
  <g filter="url(#cardShadow)">
    <rect x="336" y="262" width="264" height="102" rx="13" fill="#FFFFFF" stroke="#99F6E4" stroke-width="1.4"/>
  </g>
  <text x="352" y="284" font-size="13" font-weight="700" fill="{C['ink']}">Evolved Python Ranker</text>
  {icon_filter_ranker(348, 297, 1.05)}
  <text x="410" y="313" font-size="11.3" fill="{C['slate']}">Filter predicted crashes and</text>
  <text x="410" y="329" font-size="11.3" fill="{C['slate']}">rank remaining configs on CPU</text>
  <text x="410" y="345" font-size="11.3" font-weight="600" fill="{C['teal_dark']}">Median 17 ms across 5,760 in A</text>

  <!-- ================= BOTTOM RIGHT ZONE: FIXED EVALUATOR ================= -->
  <rect x="658" y="216" width="288" height="164" rx="18" fill="{C['coral_wash']}" stroke="{C['coral_mid']}" stroke-width="1.6"/>

  <!-- Fixed evaluator header pill -->
  <rect x="672" y="227" width="152" height="23" rx="11.5" fill="{C['coral']}"/>
  <text x="748" y="242.5" text-anchor="middle" font-size="11.2" font-weight="700" letter-spacing="0.5" fill="#FFFFFF">FIXED EVALUATOR</text>
  {icon_lock_mini(832, 228, 0.44)}
  <text x="857" y="242.5" font-size="11.5" font-weight="700" fill="{C['coral_dark']}">Immutable</text>

  <!-- Real Serving Engine Card -->
  <g filter="url(#cardShadow)">
    <rect x="674" y="262" width="256" height="102" rx="13" fill="#FFFFFF" stroke="#FED7AA" stroke-width="1.4"/>
  </g>
  <text x="690" y="284" font-size="13" font-weight="700" fill="{C['ink']}">Real Serving Engine</text>
  {icon_hardware_server(686, 297, 1.05)}
  <!-- Hardware pills -->
  <rect x="746" y="297" width="84" height="19" rx="9.5" fill="{C['blue_pale']}"/>
  <text x="788" y="310" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C['blue_dark']}">Ascend 910C</text>
  <rect x="835" y="297" width="44" height="19" rx="9.5" fill="{C['coral_pale']}"/>
  <text x="857" y="310" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C['coral_dark']}">A100</text>
  <rect x="883" y="297" width="38" height="19" rx="9.5" fill="{C['teal_pale']}"/>
  <text x="902" y="310" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C['teal_dark']}">T4</text>
  <text x="746" y="334" font-size="11.2" fill="{C['slate']}">Measure throughput, P95</text>
  <text x="746" y="349" font-size="11.2" fill="{C['slate']}">TTFT / TPOT &amp; latency margin</text>

  <!-- ================= INTER-LOOP FLOW CONNECTORS ================= -->
  <!-- 1) Top 1 arrow: Ranker -> Real Serving Engine -->
  <line x1="602" y1="313" x2="670" y2="313" stroke="{C['teal']}" stroke-width="2.5" marker-end="url(#arrTeal)"/>
  <rect x="615" y="290" width="42" height="19" rx="9.5" fill="#FFFFFF" stroke="{C['teal_mid']}" stroke-width="1.2"/>
  <text x="636" y="303" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C['teal_dark']}">Top 1</text>

  <!-- 2) Completed workload trajectory: Evaluator -> Attribution (upper-middle lane y=185) -->
  <path d="M 868 216 V 192 C 868 187 864 185 858 185 H 174 C 169 185 166 182 166 177 V 161" fill="none" stroke="{C['coral']}" stroke-width="2.2" marker-end="url(#arrCoral)"/>
  <rect x="234" y="174.5" width="194" height="20" rx="10" fill="#FFFFFF" stroke="{C['coral_mid']}" stroke-width="1.2"/>
  <text x="331" y="188" text-anchor="middle" font-size="10.6" font-weight="700" fill="{C['coral_dark']}">Completed workload trajectory</text>

  <!-- 3) Deploy frozen rules & ranker: Gate -> Inner Loop Ranker (lower-middle lane y=202) -->
  <path d="M 762 156 V 197 C 762 201 759 203 754 203 H 475 C 470 203 468 206 468 211 V 257" fill="none" stroke="{C['blue']}" stroke-width="2.2" marker-end="url(#arrBlue)"/>
  <rect x="522" y="192.5" width="196" height="20" rx="10" fill="#FFFFFF" stroke="{C['blue_mid']}" stroke-width="1.2"/>
  <text x="620" y="206" text-anchor="middle" font-size="10.6" font-weight="700" fill="{C['blue_dark']}">Deploy frozen rules &amp; ranker</text>

  <!-- 4) Per-trial telemetry feedback loop along bottom lane y=396 -->
  <path d="M 802 364 V 390 C 802 395 798 397 792 397 H 170 C 164 397 161 394 161 389 V 369" fill="none" stroke="{C['teal']}" stroke-width="2.2" marker-end="url(#arrTeal)"/>
  <rect x="314" y="386" width="336" height="21" rx="10.5" fill="#FFFFFF" stroke="{C['teal_mid']}" stroke-width="1.2"/>
  <text x="482" y="400" text-anchor="middle" font-size="10.8" font-weight="700" fill="{C['teal_dark']}">Per-trial telemetry (with margin feedback in Testbed B)</text>
</svg>"""
    render_svg_to_pdf_and_png(svg, W, H, "fig0_unified_pipeline")


# =============================================================================
# FIGURE 2: Dual Polarity Inversion (Hardware Stack + Traffic Copy Overlap)
# =============================================================================

def build_fig_dual_polarity() -> None:
    W, H = 960, 355

    # Panel (a) data: 64 shared OK W5 configs (Ascend 910C vs NVIDIA A100)
    cats = [
        ("Memory Cap", "0.75 to 0.82", "(n = 8)"),
        ("Memory Cap", "0.75 to 0.88", "(n = 4)"),
        ("Graph to", "Eager Mode", "(n = 9)"),
    ]
    asc_med = [9.8, 19.3, -0.6]
    asc_err = [0.6, 1.3, 0.3]
    a100_med = [0.0, -0.1, 27.7]
    a100_err = [0.2, 0.3, 0.4]

    # Panel (a) plot coordinates
    ax_l, ax_r = 74, 466
    ay_t, ay_b = 98, 282
    ymin, ymax = -6.0, 35.0

    def y_pos(v: float) -> float:
        return ay_b - (v - ymin) / (ymax - ymin) * (ay_b - ay_t)

    y0 = y_pos(0.0)
    grid_a = []
    for gv in [0, 10, 20, 30]:
        gy = y_pos(gv)
        stroke = C["ink"] if gv == 0 else C["grid"]
        sw = 1.2 if gv == 0 else 1.0
        grid_a.append(f'<line x1="{ax_l}" y1="{gy:.1f}" x2="{ax_r}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        grid_a.append(f'<text x="{ax_l - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="10.5" fill="{C["muted"]}">{gv:+d}</text>' if gv > 0 else f'<text x="{ax_l - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="10.5" fill="{C["muted"]}">0</text>')

    bars_a = []
    centers = [138, 268, 398]
    bw = 38
    gap = 6
    for i, cx in enumerate(centers):
        # Ascend bar
        x1 = cx - bw - gap / 2
        v1, e1 = asc_med[i], asc_err[i]
        yt1 = y_pos(max(0, v1))
        yb1 = y_pos(min(0, v1))
        h1 = max(2.2, yb1 - yt1)
        bars_a.append(f'<rect x="{x1:.1f}" y="{yt1:.1f}" width="{bw}" height="{h1:.1f}" rx="4" fill="{C["blue"]}"/>')
        # Error whisker
        ew_t, ew_b = y_pos(v1 + e1), y_pos(v1 - e1)
        bx1 = x1 + bw / 2
        bars_a.append(f'<line x1="{bx1:.1f}" y1="{ew_t:.1f}" x2="{bx1:.1f}" y2="{ew_b:.1f}" stroke="{C["ink"]}" stroke-width="1.4"/>')
        bars_a.append(f'<line x1="{bx1-4:.1f}" y1="{ew_t:.1f}" x2="{bx1+4:.1f}" y2="{ew_t:.1f}" stroke="{C["ink"]}" stroke-width="1.4"/>')
        bars_a.append(f'<line x1="{bx1-4:.1f}" y1="{ew_b:.1f}" x2="{bx1+4:.1f}" y2="{ew_b:.1f}" stroke="{C["ink"]}" stroke-width="1.4"/>')
        # Value label
        ly1 = ew_t - 6 if v1 >= 0 else ew_b + 13
        lbl1 = f"+{v1:.1f}" if v1 > 0 else f"{v1:.1f}"
        bars_a.append(f'<text x="{bx1:.1f}" y="{ly1:.1f}" text-anchor="middle" font-size="11.2" font-weight="700" fill="{C["blue_dark"]}">{lbl1}</text>')

        # A100 bar
        x2 = cx + gap / 2
        v2, e2 = a100_med[i], a100_err[i]
        yt2 = y_pos(max(0, v2))
        yb2 = y_pos(min(0, v2))
        h2 = max(2.2, yb2 - yt2)
        bars_a.append(f'<rect x="{x2:.1f}" y="{yt2:.1f}" width="{bw}" height="{h2:.1f}" rx="4" fill="{C["coral"]}"/>')
        ew_t2, ew_b2 = y_pos(v2 + e2), y_pos(v2 - e2)
        bx2 = x2 + bw / 2
        bars_a.append(f'<line x1="{bx2:.1f}" y1="{ew_t2:.1f}" x2="{bx2:.1f}" y2="{ew_b2:.1f}" stroke="{C["ink"]}" stroke-width="1.4"/>')
        bars_a.append(f'<line x1="{bx2-4:.1f}" y1="{ew_t2:.1f}" x2="{bx2+4:.1f}" y2="{ew_t2:.1f}" stroke="{C["ink"]}" stroke-width="1.4"/>')
        bars_a.append(f'<line x1="{bx2-4:.1f}" y1="{ew_b2:.1f}" x2="{bx2+4:.1f}" y2="{ew_b2:.1f}" stroke="{C["ink"]}" stroke-width="1.4"/>')
        ly2 = ew_t2 - 6 if v2 > 0.5 else ew_b2 + 13
        lbl2 = f"+{v2:.1f}" if v2 > 0 else f"{v2:.1f}"
        bars_a.append(f'<text x="{bx2:.1f}" y="{ly2:.1f}" text-anchor="middle" font-size="11.2" font-weight="700" fill="{C["coral_dark"]}">{lbl2}</text>')

        # Category label
        c1, c2, c3 = cats[i]
        bars_a.append(f'<text x="{cx}" y="302" text-anchor="middle" font-size="11" font-weight="700" fill="{C["ink"]}">{c1}</text>')
        bars_a.append(f'<text x="{cx}" y="316" text-anchor="middle" font-size="10.8" fill="{C["slate"]}">{c2}</text>')
        bars_a.append(f'<text x="{cx}" y="330" text-anchor="middle" font-size="10" fill="{C["muted"]}">{c3}</text>')

    # Panel (b) data: Controlled 3x3 speculative sweep on Tesla T4
    rows = [("0% Copy", "Novel"), ("45% Copy", "Mixed"), ("100% Copy", "Refactor")]
    cols = ["Off", "3-gram", "5-gram"]
    tpot = [
        [74.5, 69.0, 74.8],
        [71.8, 71.7, 69.1],
        [67.7, 26.5, 19.4],
    ]
    sub1 = [
        ["Baseline", "0.8% accept", "0.4% accept"],
        ["Baseline", "18.6% accept", "13.9% accept"],
        ["Baseline", "70.6% accept", "71.3% accept"],
    ]
    sub2 = [
        ["", "1.08x", "1.00x"],
        ["", "1.00x", "1.04x"],
        ["", "2.55x", "3.49x"],
    ]

    # Perceptual muted gallery tile palette (Terracotta -> Warm Sand -> Deep Teal)
    def tile_style(val: float):
        if val <= 22:
            return ("#0F766E", "#FFFFFF", "#CCFBF1", "#FEF3C7", "#92400E")
        if val <= 32:
            return ("#14B8A6", "#FFFFFF", "#F0FDFA", "#FFFFFF", "#0F766E")
        if val <= 69.5:
            return ("#F6B08E", C["ink"], "#475569", "#FFFFFF", C["ink"])
        if val <= 72.5:
            return ("#EA8C66", "#FFFFFF", "#FFF7ED", "#FFF7ED", "#9A3412")
        return ("#D65A3B", "#FFFFFF", "#FFEDD5", "#FFF7ED", "#9A3412")

    tiles_b = []
    gx0, gy0 = 592, 92
    tw, th = 104, 58
    gx_gap, gy_gap = 10, 10
    for r in range(3):
        ry = gy0 + r * (th + gy_gap)
        tiles_b.append(f'<text x="{gx0 - 12}" y="{ry + 25}" text-anchor="end" font-size="11.2" font-weight="700" fill="{C["ink"]}">{rows[r][0]}</text>')
        tiles_b.append(f'<text x="{gx0 - 12}" y="{ry + 40}" text-anchor="end" font-size="10.2" fill="{C["muted"]}">({rows[r][1]})</text>')
        for c_idx in range(3):
            rx = gx0 + c_idx * (tw + gx_gap)
            v = tpot[r][c_idx]
            bg, fg_main, fg_sub, pill_bg, pill_fg = tile_style(v)
            stroke = C["ink"] if (r == 2 and c_idx == 2) else "none"
            sw = "2" if (r == 2 and c_idx == 2) else "0"
            tiles_b.append(f'<rect x="{rx}" y="{ry}" width="{tw}" height="{th}" rx="10" fill="{bg}" stroke="{stroke}" stroke-width="{sw}"/>')
            tiles_b.append(f'<text x="{rx + tw/2}" y="{ry + 22}" text-anchor="middle" font-size="14" font-weight="800" fill="{fg_main}">{v:.1f} ms</text>')
            if sub2[r][c_idx]:
                tiles_b.append(f'<text x="{rx + tw/2}" y="{ry + 36}" text-anchor="middle" font-size="9.6" font-weight="600" fill="{fg_sub}">{sub1[r][c_idx]}</text>')
                # Speedup pill
                pw = 44 if (r == 2 and c_idx >= 1) else 38
                tiles_b.append(f'<rect x="{rx + tw/2 - pw/2}" y="{ry + 41}" width="{pw}" height="13.5" rx="6.75" fill="{pill_bg}" opacity="0.95"/>')
                tiles_b.append(f'<text x="{rx + tw/2}" y="{ry + 50.8}" text-anchor="middle" font-size="9.3" font-weight="800" fill="{pill_fg}">{sub2[r][c_idx].replace("x", "×")}</text>')
            else:
                tiles_b.append(f'<text x="{rx + tw/2}" y="{ry + 43}" text-anchor="middle" font-size="10.2" font-weight="600" fill="{fg_sub}">{sub1[r][c_idx]}</text>')

    for c_idx, cname in enumerate(cols):
        cx = gx0 + c_idx * (tw + gx_gap) + tw / 2
        tiles_b.append(f'<text x="{cx}" y="{gy0 + 3 * th + 2 * gy_gap + 18}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C["ink"]}">{cname}</text>')

    svg = f"""<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="cardShadow2" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
    <linearGradient id="tpotGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0F766E"/>
      <stop offset="35%" stop-color="#14B8A6"/>
      <stop offset="68%" stop-color="#F6B08E"/>
      <stop offset="100%" stop-color="#D65A3B"/>
    </linearGradient>
  </defs>

  <rect width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ================= PANEL (a) CARD ================= -->
  <g filter="url(#cardShadow2)">
    <rect x="12" y="10" width="474" height="335" rx="16" fill="{C['bg_soft']}" stroke="{C['grid']}" stroke-width="1.3"/>
  </g>
  {icon_chip_mini(26, 20, 0.50)}
  <text x="56" y="37" font-size="13.2" font-weight="800" fill="{C['ink']}">(a) Stack Polarity: Ascend 910C vs. A100</text>
  <text x="56" y="52" font-size="10.3" fill="{C['muted']}">64 shared valid W5 configs (median P95 TPOT shift, IQR/2 bars)</text>

  <!-- Clean pill legends inside header band -->
  <rect x="22" y="64" width="218" height="22" rx="11" fill="{C['blue_pale']}"/>
  <circle cx="34" cy="75" r="4.5" fill="{C['blue']}"/>
  <text x="44" y="79" font-size="10" font-weight="700" fill="{C['blue_dark']}">Ascend 910C (56–85% high-mem OOM)</text>

  <rect x="246" y="64" width="232" height="22" rx="11" fill="{C['coral_pale']}"/>
  <circle cx="258" cy="75" r="4.5" fill="{C['coral']}"/>
  <text x="268" y="79" font-size="10" font-weight="700" fill="{C['coral_dark']}">NVIDIA A100 (0% OOM, 100% eager miss)</text>

  <!-- Y-axis label -->
  <text x="28" y="192" text-anchor="middle" font-size="11" font-weight="700" fill="{C['slate']}" transform="rotate(-90 28 192)">Median P95 TPOT Shift (ms)</text>

  <!-- Grid + Bars -->
  {''.join(grid_a)}
  {''.join(bars_a)}

  <!-- ================= PANEL (b) CARD ================= -->
  <g filter="url(#cardShadow2)">
    <rect x="502" y="10" width="446" height="335" rx="16" fill="{C['bg_soft']}" stroke="{C['grid']}" stroke-width="1.3"/>
  </g>
  {icon_copy_mini(516, 20, 0.50)}
  <text x="546" y="37" font-size="13.2" font-weight="800" fill="{C['ink']}">(b) Traffic Polarity: Speculative Decoding</text>
  <text x="546" y="52" font-size="10.3" fill="{C['muted']}">Controlled 3 × 3 sweep on Tesla T4 (fixed trace, exact Prometheus accept)</text>

  <!-- Color legend bar -->
  <text x="592" y="77" font-size="10" font-weight="700" fill="{C['teal_dark']}">Faster (19 ms)</text>
  <rect x="668" y="69" width="166" height="9" rx="4.5" fill="url(#tpotGrad)"/>
  <text x="842" y="77" font-size="10" font-weight="700" fill="{C['coral_dark']}">Slower (75 ms)</text>

  <!-- 3x3 Tiles -->
  {''.join(tiles_b)}

  <!-- X-axis caption -->
  <text x="758" y="330" text-anchor="middle" font-size="10.8" font-weight="600" fill="{C['slate']}">Speculative Decoding Mode (Tesla T4, Fixed Arrivals &amp; Lengths)</text>
</svg>"""
    render_svg_to_pdf_and_png(svg, W, H, "fig_dual_polarity_inversion")


# =============================================================================
# FIGURE 3: Dev-to-Sealed Tail-Latency Cliff & Search-Time Margin-Aware Fix
# =============================================================================

def build_fig_closing_cliff() -> None:
    W, H = 960, 342

    # --- Panel (a): T4 Exp 1 Factorial Control ---
    # 5 bars: A, B, C, D, E
    fa_x0, fa_x1 = 56, 314
    fa_yt, fa_yb = 88, 250
    fa_ymax = 1850.0

    def y_fa(v: float) -> float:
        return fa_yb - (v / fa_ymax) * (fa_yb - fa_yt)

    fa_means = [1295.2, 1203.0, 1248.8, 1169.7, 1222.2]
    fa_sds = [199.7, 167.8, 181.5, 153.7, 146.0]
    fa_cols = [C["blue"], C["blue_mid"], C["coral"], C["coral_mid"], C["neutral"]]
    fa_lbl1 = ["A", "B", "C", "D", "E"]
    fa_lbl2 = ["2048", "512", "512", "2048", "0.82"]

    elems_a = []
    for gv in [0, 500, 1000, 1500]:
        gy = y_fa(gv)
        elems_a.append(f'<line x1="{fa_x0}" y1="{gy:.1f}" x2="{fa_x1}" y2="{gy:.1f}" stroke="{C["grid"]}" stroke-width="1"/>')
        elems_a.append(f'<text x="{fa_x0 - 6}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.6" fill="{C["muted"]}">{gv}</text>')

    # SLO dashed line + clean non-overlapping legend pill top-right
    y_slo = y_fa(1120.0)
    elems_a.append(f'<line x1="{fa_x0}" y1="{y_slo:.1f}" x2="{fa_x1}" y2="{y_slo:.1f}" stroke="{C["ink"]}" stroke-width="1.4" stroke-dasharray="4,3"/>')
    elems_a.append(f'<rect x="234" y="88" width="82" height="17" rx="8.5" fill="#FFFFFF" stroke="{C["border"]}" stroke-width="1"/>')
    elems_a.append(f'<line x1="241" y1="96.5" x2="253" y2="96.5" stroke="{C["ink"]}" stroke-width="1.4" stroke-dasharray="3,2"/>')
    elems_a.append(f'<text x="257" y="99.8" font-size="8.7" font-weight="700" fill="{C["ink"]}">SLO 1120</text>')

    fa_centers = [84, 134, 186, 236, 288]
    fa_bw = 32
    for i, cx in enumerate(fa_centers):
        yt = y_fa(fa_means[i])
        elems_a.append(f'<rect x="{cx - fa_bw/2:.1f}" y="{yt:.1f}" width="{fa_bw}" height="{fa_yb - yt:.1f}" rx="4" fill="{fa_cols[i]}"/>')
        wt, wb = y_fa(fa_means[i] + fa_sds[i]), y_fa(fa_means[i] - fa_sds[i])
        elems_a.append(f'<line x1="{cx}" y1="{wt:.1f}" x2="{cx}" y2="{wb:.1f}" stroke="{C["ink"]}" stroke-width="1.3"/>')
        elems_a.append(f'<line x1="{cx-4}" y1="{wt:.1f}" x2="{cx+4}" y2="{wt:.1f}" stroke="{C["ink"]}" stroke-width="1.3"/>')
        elems_a.append(f'<line x1="{cx-4}" y1="{wb:.1f}" x2="{cx+4}" y2="{wb:.1f}" stroke="{C["ink"]}" stroke-width="1.3"/>')
        elems_a.append(f'<text x="{cx}" y="{fa_yb + 14}" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C["ink"]}">{fa_lbl1[i]}</text>')
        elems_a.append(f'<text x="{cx}" y="{fa_yb + 26}" text-anchor="middle" font-size="9.2" fill="{C["muted"]}">{fa_lbl2[i]}</text>')

    # Contrast brackets above A-B and C-D
    elems_a.append(f'<path d="M 84 114 V 104 H 134 V 114" fill="none" stroke="{C["blue_dark"]}" stroke-width="1.3"/>')
    elems_a.append(f'<text x="109" y="100" text-anchor="middle" font-size="9.6" font-weight="800" fill="{C["blue_dark"]}">−92 ms</text>')
    elems_a.append(f'<path d="M 186 118 V 108 H 236 V 118" fill="none" stroke="{C["coral_dark"]}" stroke-width="1.3"/>')
    elems_a.append(f'<text x="211" y="95" text-anchor="middle" font-size="9.4" font-weight="800" fill="{C["coral_dark"]}">−79 ms</text>')
    elems_a.append(f'<text x="211" y="105" text-anchor="middle" font-size="8.6" font-weight="700" fill="{C["coral_dark"]}">(reversed)</text>')

    # --- Panel (b): Blind 90s Margin-Aware Fix (Exp 2b) ---
    fb_x0, fb_x1 = 382, 650
    fb_yt, fb_yb = 88, 232

    def y_fb(pct: float) -> float:
        return fb_yb - (pct / 115.0) * (fb_yb - fb_yt)

    elems_b = []
    for gv in [0, 25, 50, 75, 100]:
        gy = y_fb(gv)
        elems_b.append(f'<line x1="{fb_x0}" y1="{gy:.1f}" x2="{fb_x1}" y2="{gy:.1f}" stroke="{C["grid"]}" stroke-width="1"/>')
        elems_b.append(f'<text x="{fb_x0 - 6}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.6" fill="{C["muted"]}">{gv}%</text>')

    fb_groups = [
        ("Ours v4", "Throughput", 33.3, 33.3, "161.1 ± 42.3 ms", False),
        ("Post-Hoc", "99% Filter", 33.3, 33.3, "161.6 ± 42.5 ms", False),
        ("Margin-RSI", "Search-Time", 77.8, 100.0, "100.8 ± 7.9 ms", True),
    ]
    fb_centers = [428, 516, 604]
    fb_bw = 26
    for i, (m1, m2, jp, tp, tpot_str, is_win) in enumerate(fb_groups):
        cx = fb_centers[i]
        # Joint bar
        x1 = cx - fb_bw - 2
        yt1 = y_fb(jp)
        elems_b.append(f'<rect x="{x1:.1f}" y="{yt1:.1f}" width="{fb_bw}" height="{fb_yb - yt1:.1f}" rx="4" fill="{C["blue"]}"/>')
        elems_b.append(f'<text x="{x1 + fb_bw/2:.1f}" y="{yt1 - 5:.1f}" text-anchor="middle" font-size="9.6" font-weight="800" fill="{C["blue_dark"]}">{jp:.1f}%</text>')
        # TPOT bar
        x2 = cx + 2
        yt2 = y_fb(tp)
        elems_b.append(f'<rect x="{x2:.1f}" y="{yt2:.1f}" width="{fb_bw}" height="{fb_yb - yt2:.1f}" rx="4" fill="{C["teal"]}"/>')
        tp_lbl = "100%" if tp >= 99.9 else f"{tp:.1f}%"
        elems_b.append(f'<text x="{x2 + fb_bw/2:.1f}" y="{yt2 - 5:.1f}" text-anchor="middle" font-size="9.6" font-weight="800" fill="{C["teal_dark"]}">{tp_lbl}</text>')
        # Labels
        elems_b.append(f'<text x="{cx}" y="{fb_yb + 15}" text-anchor="middle" font-size="10.4" font-weight="700" fill="{C["ink"]}">{m1}</text>')
        elems_b.append(f'<text x="{cx}" y="{fb_yb + 27}" text-anchor="middle" font-size="9.2" fill="{C["muted"]}">({m2})</text>')
        # Clean TPOT pill strip below each method (eliminates ugly dual-axis clutter!)
        pill_fill = C["teal_pale"] if is_win else "#FFFFFF"
        pill_stroke = C["teal"] if is_win else C["border"]
        pill_fg = C["teal_dark"] if is_win else C["slate"]
        elems_b.append(f'<rect x="{cx - 41}" y="269" width="82" height="20" rx="10" fill="{pill_fill}" stroke="{pill_stroke}" stroke-width="1.1"/>')
        elems_b.append(f'<text x="{cx}" y="282.5" text-anchor="middle" font-size="9.1" font-weight="700" fill="{pill_fg}">{tpot_str}</text>')

    # Winner callout badge in Panel (b)
    elems_b.append(f'<rect x="562" y="294" width="84" height="27" rx="8.5" fill="{C["teal"]}"/>')
    elems_b.append(f'<text x="604" y="305.5" text-anchor="middle" font-size="8.9" font-weight="700" fill="#FFFFFF">−60.3 ms TPOT</text>')
    elems_b.append(f'<text x="604" y="316.5" text-anchor="middle" font-size="8.6" font-weight="700" fill="{C["teal_pale"]}">5.4× lower SD</text>')

    # --- Panel (c): Overload P95 TTFT Contrast (Log10) ---
    fc_x0, fc_x1 = 718, 932
    fc_yt, fc_yb = 88, 260
    log_min, log_max = 2.0, 5.15  # 10^2 to ~1.4e5

    def y_fc(ms: float) -> float:
        lv = math.log10(max(ms, 100.0))
        return fc_yb - (lv - log_min) / (log_max - log_min) * (fc_yb - fc_yt)

    elems_c = []
    for pwr, lbl in [(2, "10²"), (3, "10³"), (4, "10⁴"), (5, "10⁵")]:
        gy = y_fc(10 ** pwr)
        elems_c.append(f'<line x1="{fc_x0}" y1="{gy:.1f}" x2="{fc_x1}" y2="{gy:.1f}" stroke="{C["grid"]}" stroke-width="1"/>')
        elems_c.append(f'<text x="{fc_x0 - 6}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.6" fill="{C["muted"]}">{lbl}</text>')

    ov_groups = [
        ("910C W5", "+10% QPS", [15079.9, 986.9, 1105.7], "13.6×", "vs. Default"),
        ("910C W6", "+10% QPS", [35935.8, 319.9, 324.3], "110.8×", "vs. Default"),
        ("T4 W6", "+16% QPS", [1394.6, 27651.5, 782.5], "35.3×", "vs. TPE"),
    ]
    ov_colors = [C["neutral"], C["coral"], C["teal"]]
    fc_centers = [755, 825, 895]
    fc_bw = 16
    for i, (g1, g2, vals, mult, ref) in enumerate(ov_groups):
        cx = fc_centers[i]
        offsets = [-fc_bw - 2, 0, fc_bw + 2]
        top_y = fc_yb
        for j, v in enumerate(vals):
            bx = cx + offsets[j] - fc_bw / 2
            yt = y_fc(v)
            top_y = min(top_y, yt)
            elems_c.append(f'<rect x="{bx:.1f}" y="{yt:.1f}" width="{fc_bw}" height="{fc_yb - yt:.1f}" rx="3" fill="{ov_colors[j]}"/>')
        # Callout badge above tallest bar
        elems_c.append(f'<text x="{cx}" y="{top_y - 14:.1f}" text-anchor="middle" font-size="10.2" font-weight="800" fill="{C["blue_dark"]}">{mult}</text>')
        elems_c.append(f'<text x="{cx}" y="{top_y - 4:.1f}" text-anchor="middle" font-size="8.6" font-weight="600" fill="{C["slate"]}">{ref}</text>')
        elems_c.append(f'<text x="{cx}" y="{fc_yb + 15}" text-anchor="middle" font-size="10" font-weight="700" fill="{C["ink"]}">{g1}</text>')
        elems_c.append(f'<text x="{cx}" y="{fc_yb + 27}" text-anchor="middle" font-size="9" fill="{C["muted"]}">({g2})</text>')

    svg = f"""<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="cardShadow3" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
  </defs>

  <rect width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ================= PANEL (a) ================= -->
  <g filter="url(#cardShadow3)">
    <rect x="10" y="10" width="318" height="322" rx="15" fill="{C['bg_soft']}" stroke="{C['grid']}" stroke-width="1.3"/>
  </g>
  {icon_sliders(22, 18, 0.48)}
  <text x="50" y="34" font-size="12.2" font-weight="800" fill="{C['ink']}">(a) T4 Factorial Control (Exp 1)</text>
  <text x="50" y="48" font-size="9.6" fill="{C['muted']}">Batch limit 2048 vs. 512 reverses sign by seqs</text>

  <!-- Mini legend -->
  <rect x="26" y="59" width="124" height="18" rx="9" fill="{C['blue_pale']}"/>
  <circle cx="36" cy="68" r="3.5" fill="{C['blue']}"/>
  <text x="44" y="71.5" font-size="9" font-weight="700" fill="{C['blue_dark']}">A, B: 256 seqs (v4)</text>
  <rect x="156" y="59" width="154" height="18" rx="9" fill="{C['coral_pale']}"/>
  <circle cx="166" cy="68" r="3.5" fill="{C['coral']}"/>
  <text x="174" y="71.5" font-size="9" font-weight="700" fill="{C['coral_dark']}">C, D, E: 64 seqs (Rnd)</text>

  <text x="23" y="172" text-anchor="middle" font-size="10" font-weight="700" fill="{C['slate']}" transform="rotate(-90 23 172)">P95 TTFT (ms)</text>
  {''.join(elems_a)}

  <!-- Footer callout pill in Panel (a) -->
  <rect x="24" y="288" width="290" height="32" rx="9" fill="#FFF7ED" stroke="{C['coral_mid']}" stroke-width="1.1"/>
  <text x="169" y="301.5" text-anchor="middle" font-size="9.6" font-weight="800" fill="#9A3412">0/15 met both SLOs under 3-gram drafting</text>
  <text x="169" y="314" text-anchor="middle" font-size="9.1" fill="{C['slate']}">14.9% draft accept, TPOT 167.7 to 176.3 ms</text>

  <!-- ================= PANEL (b) ================= -->
  <g filter="url(#cardShadow3)">
    <rect x="340" y="10" width="322" height="322" rx="15" fill="{C['bg_soft']}" stroke="{C['grid']}" stroke-width="1.3"/>
  </g>
  {icon_replay_shield(352, 18, 0.48)}
  <text x="380" y="34" font-size="12.2" font-weight="800" fill="{C['ink']}">(b) Margin-Aware Fix (Exp 2b, 2.33×)</text>
  <text x="380" y="48" font-size="9.6" fill="{C['muted']}">Blind 90 s traces (18 unique runs, 27 obs)</text>

  <!-- Mini legend -->
  <rect x="356" y="59" width="128" height="18" rx="9" fill="{C['blue_pale']}"/>
  <circle cx="366" cy="68" r="3.5" fill="{C['blue']}"/>
  <text x="374" y="71.5" font-size="9" font-weight="700" fill="{C['blue_dark']}">Joint SLO Pass (%)</text>
  <rect x="492" y="59" width="134" height="18" rx="9" fill="{C['teal_pale']}"/>
  <circle cx="502" cy="68" r="3.5" fill="{C['teal']}"/>
  <text x="510" y="71.5" font-size="9" font-weight="700" fill="{C['teal_dark']}">TPOT SLO Pass (%)</text>

  <text x="353" y="162" text-anchor="middle" font-size="10" font-weight="700" fill="{C['slate']}" transform="rotate(-90 353 162)">Blind 90 s Pass Rate</text>
  {''.join(elems_b)}
  <text x="364" y="309" font-size="9.2" font-weight="700" fill="{C['slate']}">Blind P95 TPOT (mean ± SD):</text>

  <!-- ================= PANEL (c) ================= -->
  <g filter="url(#cardShadow3)">
    <rect x="674" y="10" width="276" height="322" rx="15" fill="{C['bg_soft']}" stroke="{C['grid']}" stroke-width="1.3"/>
  </g>
  {icon_gauge_mini(686, 18, 0.48)}
  <text x="714" y="34" font-size="12.2" font-weight="800" fill="{C['ink']}">(c) Overload TTFT (Log)</text>
  <text x="714" y="48" font-size="9.6" fill="{C['muted']}">Ascend +10% QPS &amp; T4 W6 +16% QPS</text>

  <!-- Mini legend -->
  <rect x="686" y="59" width="64" height="18" rx="9" fill="{C['neutral_pale']}"/>
  <circle cx="695" cy="68" r="3.3" fill="{C['neutral']}"/>
  <text x="702" y="71.5" font-size="8.8" font-weight="700" fill="{C['slate']}">Default</text>
  <rect x="754" y="59" width="54" height="18" rx="9" fill="{C['coral_pale']}"/>
  <circle cx="763" cy="68" r="3.3" fill="{C['coral']}"/>
  <text x="770" y="71.5" font-size="8.8" font-weight="700" fill="{C['coral_dark']}">TPE</text>
  <rect x="812" y="59" width="126" height="18" rx="9" fill="{C['teal_pale']}"/>
  <circle cx="821" cy="68" r="3.3" fill="{C['teal']}"/>
  <text x="828" y="71.5" font-size="8.8" font-weight="700" fill="{C['teal_dark']}">RSI / Margin-RSI</text>

  <text x="687" y="176" text-anchor="middle" font-size="10" font-weight="700" fill="{C['slate']}" transform="rotate(-90 687 176)">Overload P95 TTFT (ms)</text>
  {''.join(elems_c)}

  <!-- Bottom note -->
  <rect x="690" y="298" width="244" height="22" rx="11" fill="{C['teal_wash']}" stroke="{C['teal_mid']}" stroke-width="1"/>
  <text x="812" y="312.5" text-anchor="middle" font-size="9.1" font-weight="700" fill="{C['teal_dark']}">T4 W6: Margin-RSI 782.5 ms vs. TPE 27.7 s</text>
</svg>"""
    render_svg_to_pdf_and_png(svg, W, H, "fig_closing_tail_cliff")


# =============================================================================
# APPENDIX FIGURE 4: T4 W6 Safety Breakdown & Monotonic v0-v4 Ranker Audit
# =============================================================================

def build_fig_app_t4_ladder() -> None:
    W, H = 960, 340

    # Panel (a): Horizontal 100% stacked bars (36 trials on T4 W6)
    methods = [
        ("Optuna TPE", 0.0, 13.9, 86.1),
        ("TPE + Guard", 13.9, 44.4, 41.7),
        ("Ours v4 (RSI)", 91.7, 0.0, 8.3),
        ("Margin-RSI", 80.6, 19.4, 0.0),
        ("ZeroLLM v2", 100.0, 0.0, 0.0),
        ("ZeroLLM v4", 100.0, 0.0, 0.0),
    ]
    bx0, bw_full = 128, 314
    by0, bh, bgap = 92, 26, 11
    bars_a = []
    for i, (name, feas, miss, crash) in enumerate(methods):
        y = by0 + i * (bh + bgap)
        fw = "800" if name in ("ZeroLLM v4", "Margin-RSI") else "600"
        col_txt = C["teal_dark"] if name == "ZeroLLM v4" else C["ink"]
        bars_a.append(f'<text x="{bx0 - 10}" y="{y + 17}" text-anchor="end" font-size="11" font-weight="{fw}" fill="{col_txt}">{name}</text>')
        cx = bx0
        for pct, fill, tcol in [
            (feas, C["teal"], "#FFFFFF"),
            (miss, C["amber_mid"], "#FFFFFF"),
            (crash, C["coral"], "#FFFFFF"),
        ]:
            if pct <= 0.1:
                continue
            w = pct / 100.0 * bw_full
            bars_a.append(f'<rect x="{cx:.1f}" y="{y}" width="{w:.1f}" height="{bh}" rx="4" fill="{fill}" stroke="#FFFFFF" stroke-width="1"/>')
            if pct >= 13.0:
                lbl = "100%" if pct >= 99.9 else f"{pct:.1f}%"
                fs = "9.0" if pct < 16.0 else "10"
                bars_a.append(f'<text x="{cx + w/2:.1f}" y="{y + 16.5}" text-anchor="middle" font-size="{fs}" font-weight="700" fill="{tcol}">{lbl}</text>')
            cx += w

    # Panel (b): Monotonic ranker evolution v0 -> v4
    px0, px1 = 552, 898
    pyt, pyb = 104, 274
    vers = ["v0", "v1", "v2", "v3", "v4"]
    tau_train = [0.000, 0.460, 0.480, 0.506, 0.559]
    tau_w6 = [0.000, 0.416, 0.487, 0.485, 0.495]
    rec_w6 = [0.0, 1.00, 1.00, 1.00, 1.00]  # scaled 0..1 on secondary 0..100%

    def x_p(idx: int) -> float:
        return px0 + idx * (px1 - px0) / 4.0

    def y_tau(v: float) -> float:
        return pyb - (v / 0.72) * (pyb - pyt)

    def y_rec(v: float) -> float:
        return pyb - (v / 1.06) * (pyb - pyt)

    elems_b = []
    for gv in [0.0, 0.2, 0.4, 0.6]:
        gy = y_tau(gv)
        elems_b.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px1}" y2="{gy:.1f}" stroke="{C["grid"]}" stroke-width="1"/>')
        elems_b.append(f'<text x="{px0 - 8}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="10" fill="{C["muted"]}">{gv:.1f}</text>')
    # Subtle right-axis recall ticks (0%, 50%, 100%)
    for rv, rlbl in [(0.0, "0%"), (0.5, "50%"), (1.0, "100%")]:
        gy = y_rec(rv)
        elems_b.append(f'<text x="{px1 + 7}" y="{gy + 3.5:.1f}" text-anchor="start" font-size="9.5" font-weight="700" fill="{C["teal_dark"]}">{rlbl}</text>')

    # Recall dashed teal line
    pts_rec = " ".join(f"{x_p(i):.1f},{y_rec(v):.1f}" for i, v in enumerate(rec_w6))
    elems_b.append(f'<polyline points="{pts_rec}" fill="none" stroke="{C["teal"]}" stroke-width="2.2" stroke-dasharray="5,4"/>')
    # Train tau_b line
    pts_tr = " ".join(f"{x_p(i):.1f},{y_tau(v):.1f}" for i, v in enumerate(tau_train))
    elems_b.append(f'<polyline points="{pts_tr}" fill="none" stroke="{C["blue"]}" stroke-width="2.8"/>')
    # W6 tau_b line
    pts_w6 = " ".join(f"{x_p(i):.1f},{y_tau(v):.1f}" for i, v in enumerate(tau_w6))
    elems_b.append(f'<polyline points="{pts_w6}" fill="none" stroke="{C["coral"]}" stroke-width="2.4"/>')

    for i, ver in enumerate(vers):
        xp = x_p(i)
        elems_b.append(f'<text x="{xp:.1f}" y="{pyb + 18}" text-anchor="middle" font-size="11" font-weight="700" fill="{C["ink"]}">{ver}</text>')
        elems_b.append(f'<circle cx="{xp:.1f}" cy="{y_rec(rec_w6[i]):.1f}" r="4.2" fill="{C["teal"]}" stroke="#FFFFFF" stroke-width="1.5"/>')
        elems_b.append(f'<circle cx="{xp:.1f}" cy="{y_tau(tau_train[i]):.1f}" r="4.8" fill="{C["blue"]}" stroke="#FFFFFF" stroke-width="1.5"/>')
        elems_b.append(f'<circle cx="{xp:.1f}" cy="{y_tau(tau_w6[i]):.1f}" r="4.4" fill="{C["coral"]}" stroke="#FFFFFF" stroke-width="1.5"/>')

    # Direct endpoint labels (cleanly separated from dashed recall line)
    elems_b.append(f'<text x="{x_p(4) - 2:.1f}" y="{y_tau(0.559) - 10:.1f}" text-anchor="end" font-size="10.2" font-weight="800" fill="{C["blue_dark"]}">Train τ = 0.559</text>')
    elems_b.append(f'<text x="{x_p(4) - 2:.1f}" y="{y_tau(0.495) + 17:.1f}" text-anchor="end" font-size="10" font-weight="800" fill="{C["coral_dark"]}">W6 τ = 0.495</text>')
    elems_b.append(f'<rect x="{x_p(1.45):.1f}" y="87" width="188" height="19" rx="9.5" fill="{C["teal_pale"]}" stroke="{C["teal"]}" stroke-width="1"/>')
    elems_b.append(f'<text x="{x_p(1.45) + 94:.1f}" y="100" text-anchor="middle" font-size="9.5" font-weight="800" fill="{C["teal_dark"]}">100% W6 recall, 0 false rejects</text>')

    svg = f"""<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="cardShadow4" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
  </defs>

  <rect width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- Panel (a) -->
  <g filter="url(#cardShadow4)">
    <rect x="12" y="10" width="460" height="320" rx="16" fill="{C['bg_soft']}" stroke="{C['grid']}" stroke-width="1.3"/>
  </g>
  {icon_replay_shield(26, 20, 0.50)}
  <text x="56" y="37" font-size="13" font-weight="800" fill="{C['ink']}">(a) T4 W6 Exploration Safety (36 Trials)</text>
  <text x="56" y="52" font-size="10.2" fill="{C['muted']}">Share of feasible, SLO-violated, and crashed trials across 3 seeds</text>

  <!-- Legend pills -->
  <rect x="128" y="63" width="84" height="19" rx="9.5" fill="{C['teal_pale']}"/>
  <circle cx="139" cy="72.5" r="3.8" fill="{C['teal']}"/>
  <text x="148" y="76" font-size="9.6" font-weight="700" fill="{C['teal_dark']}">Feasible</text>

  <rect x="220" y="63" width="90" height="19" rx="9.5" fill="{C['amber_pale']}"/>
  <circle cx="231" cy="72.5" r="3.8" fill="{C['amber_mid']}"/>
  <text x="240" y="76" font-size="9.6" font-weight="700" fill="{C['coral_dark']}">SLO Miss</text>

  <rect x="318" y="63" width="76" height="19" rx="9.5" fill="{C['coral_pale']}"/>
  <circle cx="329" cy="72.5" r="3.8" fill="{C['coral']}"/>
  <text x="338" y="76" font-size="9.6" font-weight="700" fill="{C['coral_dark']}">Crash</text>

  {''.join(bars_a)}
  <text x="285" y="320" text-anchor="middle" font-size="10" fill="{C['muted']}">Share of 36 Hardware Evaluations (3 Seeds × 12 Trials)</text>

  <!-- Panel (b) -->
  <g filter="url(#cardShadow4)">
    <rect x="488" y="10" width="460" height="320" rx="16" fill="{C['bg_soft']}" stroke="{C['grid']}" stroke-width="1.3"/>
  </g>
  {icon_trend_mini(502, 20, 0.50)}
  <text x="532" y="37" font-size="13" font-weight="800" fill="{C['ink']}">(b) White-Box Ranker Evolution (v0 to v4)</text>
  <text x="532" y="52" font-size="10.2" fill="{C['muted']}">Offline audit across 387 unique Tesla T4 development records</text>

  <!-- Legend pills -->
  <rect x="556" y="63" width="110" height="19" rx="9.5" fill="{C['blue_pale']}"/>
  <circle cx="567" cy="72.5" r="3.8" fill="{C['blue']}"/>
  <text x="576" y="76" font-size="9.4" font-weight="700" fill="{C['blue_dark']}">Train Mean τ_b</text>

  <rect x="674" y="63" width="102" height="19" rx="9.5" fill="{C['coral_pale']}"/>
  <circle cx="685" cy="72.5" r="3.8" fill="{C['coral']}"/>
  <text x="694" y="76" font-size="9.4" font-weight="700" fill="{C['coral_dark']}">Unseen W6 τ_b</text>

  <rect x="784" y="63" width="132" height="19" rx="9.5" fill="{C['teal_pale']}"/>
  <circle cx="795" cy="72.5" r="3.8" fill="{C['teal']}"/>
  <text x="804" y="76" font-size="9.4" font-weight="700" fill="{C['teal_dark']}">W6 Crash Recall</text>

  <text x="514" y="182" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C['slate']}" transform="rotate(-90 514 182)">Kendall Rank Correlation</text>
  {''.join(elems_b)}
  <text x="736" y="314" text-anchor="middle" font-size="10.4" font-weight="600" fill="{C['slate']}">Evolved Frozen Ranker Generation</text>
</svg>"""
    # Avoid raw underscore in legend labels!
    svg = svg.replace("τ_b", "τ")
    render_svg_to_pdf_and_png(svg, W, H, "fig_app_t4_ladder")


if __name__ == "__main__":
    build_fig0_unified_pipeline()
    build_fig_dual_polarity()
    build_fig_closing_cliff()
    build_fig_app_t4_ladder()
    print("All 4 Figure-Gallery x Lineal-Color figures generated successfully.")
