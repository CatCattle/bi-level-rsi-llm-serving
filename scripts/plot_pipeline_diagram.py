"""Generate Best-Paper conceptual vector PDF & 300 DPI PNG for Figure 1 (Bi-Level RSI).

Minimalist, high-whitespace editorial architecture diagram free of unnecessary
engineering units or low-level jargon. Exported at exact 5.50-inch physical width
(`figsize=(5.50, 2.46)`) so LaTeX inclusion at `width=\\linewidth` (396 pt) preserves
1:1 print scale with all text >= 7.3 pt.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
PNG_OUT = ROOT / "results" / "final_figures" / "fig0_pipeline.png"
PDF_OUT = ROOT / "report_latex" / "figures" / "fig0_pipeline.pdf"
PNG_OUT.parent.mkdir(parents=True, exist_ok=True)
PDF_OUT.parent.mkdir(parents=True, exist_ok=True)

# Refined editorial Best-Paper palette
INK = "#0F172A"
SUBINK = "#475569"
SHADOW = "#E2E8F0"

OUTER_BG = "#F4F7FE"
OUTER_BORDER = "#BFDBFE"
OUTER_MAIN = "#2563EB"
OUTER_DEEP = "#1E3A8A"

INNER_BG = "#F2FBF9"
INNER_BORDER = "#99F6E4"
INNER_MAIN = "#0D9488"
INNER_DEEP = "#115E59"

EVAL_BG = "#FFF8F1"
EVAL_BORDER = "#FDBA74"
EVAL_MAIN = "#EA580C"
EVAL_DEEP = "#9A3412"

RETRY_COL = "#DC2626"


def draw_soft_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    accent: str,
    fc: str = "#FFFFFF",
    step_num: str | None = None,
) -> None:
    # Subtle drop shadow
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.045, y - 0.045),
            w,
            h,
            boxstyle="round,pad=0.01,rounding_size=0.11",
            facecolor=SHADOW,
            edgecolor="none",
            alpha=0.85,
            zorder=2,
        )
    )
    # Main white card
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.01,rounding_size=0.11",
            facecolor=fc,
            edgecolor=accent,
            linewidth=0.9,
            zorder=3,
        )
    )
    # Clean top color stripe inside card
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.14, y + h - 0.055),
            w - 0.28,
            0.055,
            boxstyle="round,pad=0.0,rounding_size=0.025",
            facecolor=accent,
            edgecolor="none",
            alpha=0.88,
            zorder=4,
        )
    )

    if step_num is not None:
        cx = x + 0.28
        cy = y + h * 0.65
        ax.add_patch(Circle((cx, cy), 0.135, facecolor=accent, edgecolor="none", zorder=5))
        ax.text(
            cx,
            cy - 0.005,
            step_num,
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color="#FFFFFF",
            zorder=6,
        )
        ax.text(
            x + 0.49,
            cy,
            title,
            ha="left",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color=INK,
            zorder=5,
        )
    else:
        ax.text(
            x + w / 2,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color=INK,
            zorder=5,
        )

    ax.text(
        x + w / 2,
        y + h * 0.25,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.4,
        color=SUBINK,
        linespacing=1.18,
        zorder=5,
    )


def draw_padlock(ax, cx: float, cy: float, color: str) -> None:
    """Minimalist crisp vector padlock symbolizing the immutable evaluator."""
    # Shackle arc
    ax.add_patch(
        Arc(
            (cx, cy + 0.03),
            0.14,
            0.16,
            angle=0,
            theta1=0,
            theta2=180,
            edgecolor=color,
            linewidth=1.2,
            zorder=6,
        )
    )
    # Lock body
    ax.add_patch(
        FancyBboxPatch(
            (cx - 0.095, cy - 0.10),
            0.19,
            0.14,
            boxstyle="round,pad=0.0,rounding_size=0.03",
            facecolor=color,
            edgecolor="none",
            zorder=6,
        )
    )
    # Keyhole dot
    ax.add_patch(Circle((cx, cy - 0.03), 0.022, facecolor="#FFFFFF", edgecolor="none", zorder=7))


def draw_section_label(ax, x: float, y: float, tag: str, desc: str, bg: str, fg_desc: str) -> None:
    ax.text(
        x,
        y,
        tag,
        ha="left",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#FFFFFF",
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.28", fc=bg, ec="none"),
        zorder=5,
    )
    # Estimate width of tag cleanly for subtitle offset
    offset = 0.22 + len(tag) * 0.118
    ax.text(
        x + offset,
        y,
        desc,
        ha="left",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=fg_desc,
        zorder=5,
    )


def draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = SUBINK, lw: float = 1.15) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.40,head_width=0.20",
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=6,
    )


def draw_pill_label(ax, x: float, y: float, text: str, fg: str, ec: str, fc: str = "#FFFFFF") -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=fg,
        bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.30", fc=fc, ec=ec, lw=0.8),
        zorder=7,
    )


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(5.50, 2.46), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 5.10)
    ax.axis("off")

    # ================================================================
    # 1. OUTER LOOP (Top tier — Cross-Workload Evolution)
    # ================================================================
    ax.add_patch(
        FancyBboxPatch(
            (0.08, 2.88),
            9.84,
            2.14,
            boxstyle="round,pad=0.01,rounding_size=0.16",
            facecolor=OUTER_BG,
            edgecolor=OUTER_BORDER,
            linewidth=1.0,
            linestyle="--",
            zorder=1,
        )
    )
    draw_section_label(ax, 0.26, 4.78, "OUTER LOOP", "Cross-Workload Evolution", OUTER_DEEP, OUTER_DEEP)

    draw_soft_card(
        ax,
        0.26,
        3.10,
        2.78,
        1.14,
        "Error Diagnosis",
        "Summarize crashes &\ntop feasible configs",
        OUTER_MAIN,
        step_num="1",
    )
    draw_soft_card(
        ax,
        3.52,
        3.10,
        2.96,
        1.14,
        "Rule & Code Update",
        "Refine experience rules\n& Python ranker",
        OUTER_MAIN,
        step_num="2",
    )
    draw_soft_card(
        ax,
        6.96,
        3.10,
        2.78,
        1.14,
        "Replay Gate",
        "Verify on history;\npromote or keep prior",
        OUTER_DEEP,
        fc="#EFF6FF",
        step_num="3",
    )

    draw_arrow(ax, 3.06, 3.67, 3.49, 3.67, OUTER_MAIN)
    draw_arrow(ax, 6.50, 3.67, 6.93, 3.67, OUTER_MAIN)

    # Sleek curved retry arc cleanly between Card 3 and Card 2
    retry_arc = FancyArrowPatch(
        (8.35, 4.26),
        (5.00, 4.26),
        connectionstyle="arc3,rad=0.18",
        arrowstyle="-|>,head_length=3.6,head_width=2.0",
        color=RETRY_COL,
        linewidth=1.0,
        linestyle="--",
        zorder=6,
    )
    ax.add_patch(retry_arc)
    ax.text(
        6.68,
        4.68,
        "Fail: retry",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=RETRY_COL,
        bbox=dict(boxstyle="round,pad=0.10", fc=OUTER_BG, ec="none"),
        zorder=7,
    )

    # ================================================================
    # 2. INNER LOOP (Bottom-left — Per-Workload Search)
    # ================================================================
    ax.add_patch(
        FancyBboxPatch(
            (0.08, 0.08),
            6.14,
            2.04,
            boxstyle="round,pad=0.01,rounding_size=0.16",
            facecolor=INNER_BG,
            edgecolor=INNER_BORDER,
            linewidth=1.0,
            linestyle="--",
            zorder=1,
        )
    )
    draw_section_label(ax, 0.26, 1.90, "INNER LOOP", "Low-Budget Search", INNER_DEEP, INNER_DEEP)

    draw_soft_card(
        ax,
        0.26,
        0.54,
        2.68,
        1.08,
        "Candidate Pool",
        "Rule-guided proposals\nor full-grid sweep",
        INNER_MAIN,
    )
    draw_soft_card(
        ax,
        3.36,
        0.54,
        2.68,
        1.08,
        "Evolved Ranker",
        "Filter likely crashes &\nscore candidates",
        INNER_MAIN,
    )

    draw_arrow(ax, 2.96, 1.08, 3.33, 1.08, INNER_MAIN)

    # ================================================================
    # 3. FIXED EVALUATOR (Bottom-right — Immutable Hardware Harness)
    # ================================================================
    ax.add_patch(
        FancyBboxPatch(
            (6.92, 0.08),
            3.00,
            2.04,
            boxstyle="round,pad=0.01,rounding_size=0.16",
            facecolor=EVAL_BG,
            edgecolor=EVAL_BORDER,
            linewidth=1.15,
            zorder=1,
        )
    )
    draw_padlock(ax, 7.16, 1.92, EVAL_DEEP)
    ax.text(
        7.35,
        1.90,
        "FIXED EVALUATOR",
        ha="left",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=EVAL_DEEP,
        zorder=5,
    )

    draw_soft_card(
        ax,
        7.10,
        0.54,
        2.64,
        1.08,
        "Serving Engine",
        "Measure throughput,\ntail latency & status",
        EVAL_MAIN,
    )

    # Inner -> Fixed Evaluator
    draw_arrow(ax, 6.06, 1.08, 7.07, 1.08, INK, lw=1.2)
    ax.text(6.56, 1.21, "Top-1", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=INK, zorder=6)

    # Bottom per-query feedback loop
    ax.plot([8.42, 8.42, 1.60, 1.60], [0.52, 0.24, 0.24, 0.52], color=INNER_MAIN, lw=1.05, zorder=5)
    draw_arrow(ax, 1.60, 0.38, 1.60, 0.52, INNER_MAIN, lw=1.05)
    draw_pill_label(ax, 5.00, 0.24, "Per-query feedback", INNER_DEEP, "#99F6E4")

    # ================================================================
    # 4. CLEAN MIDDLE CORRIDOR (y = 2.12 .. 2.88)
    # ================================================================
    # Outer -> Inner (Deploy frozen rules & ranker)
    ax.plot([8.00, 8.00, 4.70, 4.70], [3.08, 2.34, 2.34, 1.64], color=OUTER_MAIN, lw=1.15, zorder=5)
    draw_arrow(ax, 4.70, 1.78, 4.70, 1.64, OUTER_MAIN, lw=1.15)
    draw_pill_label(ax, 6.40, 2.34, "Deploy frozen rules & ranker", OUTER_DEEP, OUTER_BORDER)

    # Fixed Evaluator -> Outer (End-of-workload trajectory, clear right of FIXED EVALUATOR)
    ax.plot([9.52, 9.52, 1.65, 1.65], [1.64, 2.66, 2.66, 3.08], color=EVAL_MAIN, lw=1.15, zorder=5)
    draw_arrow(ax, 1.65, 2.94, 1.65, 3.08, EVAL_MAIN, lw=1.15)
    draw_pill_label(ax, 3.55, 2.66, "Workload trajectory", EVAL_DEEP, EVAL_BORDER)

    fig.savefig(PDF_OUT)
    fig.savefig(PNG_OUT, dpi=300)
    plt.close(fig)
    print(f"Generated conceptual Best-Paper 5.50in {PDF_OUT} and {PNG_OUT}")


if __name__ == "__main__":
    main()
