"""Generate unified NeurIPS/OSDI Outstanding-Paper figures combining:
  - Testbed A: Huawei Ascend 910C (7B & 14B) + NVIDIA A100-40GB (7B) [960 real runs]
  - Testbed B: NVIDIA Tesla T4 (15GB, 3B, Speculative + AST Sandbox + Margin-Aware) [478 real runs]

Outputs (both vector PDF and 300 DPI PNG in results/unified_figures/ and report_latex/figures/):
  1. fig0_unified_pipeline.{pdf,png}        -- Minimalist unified Bi-Level RSI + AST Sandbox + Margin-Aware diagram
  2. fig_dual_polarity_inversion.{pdf,png}  -- Side-by-side Hardware Reversal (910C vs A100) + Traffic Speculative Reversal (T4 3x3)
  3. fig_closing_tail_cliff.{pdf,png}       -- 3-panel Diagnose -> Fix -> Boundary story (Exp 1 Factorial, Exp 2b Blind 90s, Overload Boundary)
  4. fig_app_t4_ladder.{pdf,png}            -- Appendix figure: Testbed B 36-trial safety ladder (W5/W6) + monotonic tau_b evolution
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "unified_figures"
TEX_FIG_DIR = ROOT / "report_latex" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TEX_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Unified Okabe-Ito / NeurIPS editorial palette
INK = "#0F172A"
BODY = "#334155"
MUTED = "#64748B"
SPINE = "#334155"
GRID = "#E2E8F0"

C_BLUE = "#1D4ED8"
C_NAVY = "#1E3A8A"
C_TEAL = "#0F766E"
C_ORANGE = "#D95F02"
C_AMBER = "#F59E0B"
C_PURPLE = "#6D28D9"
C_CRIMSON = "#B91C1C"
C_SLATE = "#94A3B8"
C_DARK_SLATE = "#475569"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlepad": 6.5,
    "axes.labelsize": 9.0,
    "axes.labelcolor": INK,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "xtick.color": SPINE,
    "ytick.color": SPINE,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_ax(ax: plt.Axes, ygrid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linestyle="-", linewidth=0.7, alpha=0.95)
    else:
        ax.yaxis.grid(False)
    ax.xaxis.grid(False)


def save_dual(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        p = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.04)
        shutil.copy2(p, TEX_FIG_DIR / f"{stem}.{ext}")
    plt.close(fig)


def load_jsonl(rel: str) -> List[Dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in (ROOT / rel).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


# =============================================================================
# FIGURE 1: Minimalist Unified Bi-Level RSI Architecture Diagram
# =============================================================================
def draw_box(ax, x, y, w, h, title, subtitle, fc, ec, title_col=INK, badge=None, badge_col=None, lw=1.35):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if badge is not None:
        circ = patches.Circle((x + 0.30, y + h - 0.30), 0.17, facecolor=badge_col or ec, edgecolor="none", zorder=4)
        ax.add_patch(circ)
        ax.text(x + 0.30, y + h - 0.30, badge, ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=5)
        ax.text(x + 0.56, y + h - 0.30, title, ha="left", va="center", fontsize=9.2, fontweight="bold", color=title_col, zorder=5)
        ax.text(x + w / 2, y + 0.36, subtitle, ha="center", va="center", fontsize=7.9, color=BODY, linespacing=1.22, zorder=5)
    else:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=title_col, zorder=5)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=7.9, color=BODY, linespacing=1.22, zorder=5)


def make_fig0_unified_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.15))
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 4.55)
    ax.axis("off")

    # Outer Loop container (top)
    outer_bg = FancyBboxPatch(
        (0.18, 2.52), 9.64, 1.88,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor="#F8FAFC", edgecolor="#93C5FD", linewidth=1.2, linestyle="--", zorder=1,
    )
    ax.add_patch(outer_bg)
    ax.text(0.36, 4.18, "OUTER LOOP", ha="left", va="center", fontsize=7.8, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc=C_NAVY, ec="none"), zorder=4)
    ax.text(1.62, 4.18, "Cross-Workload Evolution", ha="left", va="center",
            fontsize=8.6, fontweight="bold", color=C_NAVY, zorder=4)

    # Outer 3 boxes
    draw_box(ax, 0.38, 2.74, 2.74, 1.12, "Failure Attribution",
             "Extract crashes, top feasible\nconfigs, and rank inversions",
             "#FFFFFF", C_BLUE, C_NAVY, badge="1", badge_col=C_BLUE)
    draw_box(ax, 3.62, 2.74, 2.74, 1.12, "Meta-LLM Rewrite",
             "Update scoped experience rules\nand rewrite Python ranker",
             "#FFFFFF", C_BLUE, C_NAVY, badge="2", badge_col=C_BLUE)
    draw_box(ax, 6.86, 2.74, 2.76, 1.12, "Replay and AST Gate",
             "Offline replay; Testbed B adds\nAST sandbox before promotion",
             "#FFFFFF", C_NAVY, C_NAVY, badge="3", badge_col=C_NAVY)

    # Arrows inside Outer Loop
    for x1, x2 in [(3.14, 3.60), (6.38, 6.84)]:
        ax.add_patch(FancyArrowPatch((x1, 3.30), (x2, 3.30), arrowstyle="-|>,head_length=5,head_width=3",
                                     color=C_BLUE, lw=1.45, zorder=4))

    # Retry dashed arc from 3 back to 2 (cleanly positioned on the right)
    retry = FancyArrowPatch((8.24, 3.88), (5.00, 3.88), connectionstyle="arc3,rad=0.14",
                            arrowstyle="-|>,head_length=5,head_width=3", color=C_CRIMSON, lw=1.15, linestyle="--", zorder=4)
    ax.add_patch(retry)
    ax.text(6.62, 4.24, "Retry on gate failure", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_CRIMSON, zorder=5)

    # Inner Loop container (bottom left/center)
    inner_bg = FancyBboxPatch(
        (0.18, 0.18), 6.26, 1.94,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor="#F0FDFA", edgecolor="#5EEAD4", linewidth=1.2, linestyle="--", zorder=1,
    )
    ax.add_patch(inner_bg)
    ax.text(0.36, 1.90, "INNER LOOP", ha="left", va="center", fontsize=7.8, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc=C_TEAL, ec="none"), zorder=4)
    ax.text(1.56, 1.90, "Low-Budget Search, 12 Trials (Margin-Aware in B)", ha="left", va="center",
            fontsize=7.9, fontweight="bold", color=C_TEAL, zorder=4)

    draw_box(ax, 0.38, 0.48, 2.66, 1.12, "Candidate Pool",
             "Rule-guided LLM proposals\nor full-grid sweep (zero LLM)",
             "#FFFFFF", C_TEAL, C_TEAL)
    draw_box(ax, 3.56, 0.48, 2.66, 1.12, "Evolved Python Filter",
             "Filter likely crashes and rank\ncandidates on CPU (17 ms in A)",
             "#FFFFFF", C_TEAL, C_TEAL)

    ax.add_patch(FancyArrowPatch((3.06, 1.04), (3.54, 1.04), arrowstyle="-|>,head_length=5,head_width=3",
                                 color=C_TEAL, lw=1.45, zorder=4))

    # Fixed Evaluator container (bottom right)
    eval_bg = FancyBboxPatch(
        (6.74, 0.18), 3.08, 1.94,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor="#FFF7ED", edgecolor="#FDBA74", linewidth=1.35, zorder=1,
    )
    ax.add_patch(eval_bg)
    ax.text(6.92, 1.90, "FIXED EVALUATOR", ha="left", va="center", fontsize=7.8, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc=C_ORANGE, ec="none"), zorder=4)
    draw_box(ax, 6.94, 0.48, 2.68, 1.12, "Real Serving Engine",
             "Ascend 910C, A100, and Tesla T4\nThroughput, latency, and margin",
             "#FFFFFF", C_ORANGE, "#9A3412")

    # Top-1 arrow from Filter -> Evaluator
    ax.add_patch(FancyArrowPatch((6.24, 1.04), (6.92, 1.04), arrowstyle="-|>,head_length=5.5,head_width=3.2",
                                 color=INK, lw=1.55, zorder=5))
    ax.text(6.58, 1.22, "Top 1", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=INK, zorder=5)

    # Per-query telemetry & margin feedback arrow along bottom
    ax.plot([8.28, 8.28, 1.71, 1.71], [0.46, 0.25, 0.25, 0.46], color=C_TEAL, lw=1.25, zorder=3)
    ax.add_patch(FancyArrowPatch((1.71, 0.34), (1.71, 0.47), arrowstyle="-|>,head_length=4.5,head_width=2.8",
                                 color=C_TEAL, lw=1.25, zorder=4))
    ax.text(4.95, 0.25, "Per-query telemetry (with margin feedback in Testbed B)", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="#99F6E4", lw=0.8), zorder=5)

    # Completed trajectory arrow: Evaluator -> Outer Loop Box 1
    ax.plot([9.05, 9.05, 1.75, 1.75], [1.62, 2.34, 2.34, 2.72], color=C_ORANGE, lw=1.35, zorder=3)
    ax.add_patch(FancyArrowPatch((1.75, 2.55), (1.75, 2.73), arrowstyle="-|>,head_length=5,head_width=3",
                                 color=C_ORANGE, lw=1.35, zorder=4))
    ax.text(3.30, 2.34, "Completed workload trajectory", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color="#9A3412",
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFF7ED", ec="#FDBA74", lw=0.8), zorder=5)

    # Deploy promoted rules & ranker arrow: Outer Loop Box 3 -> Inner Filter
    ax.plot([7.70, 7.70, 4.89, 4.89], [2.72, 2.18, 2.18, 1.62], color=C_BLUE, lw=1.45, zorder=3)
    ax.add_patch(FancyArrowPatch((4.89, 1.80), (4.89, 1.61), arrowstyle="-|>,head_length=5,head_width=3",
                                 color=C_BLUE, lw=1.45, zorder=4))
    ax.text(6.32, 2.18, "Deploy frozen rules and ranker", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.16", fc="#EFF6FF", ec="#93C5FD", lw=0.8), zorder=5)

    save_dual(fig, "fig0_unified_pipeline")


# =============================================================================
# FIGURE 2: Dual Polarity Reversal (Hardware 910C vs A100 + Traffic Speculative)
# =============================================================================
def make_fig_dual_polarity() -> None:
    # Load Testbed A real matched pairs directly from archived caches
    w5_910 = load_jsonl("results/conf_w5/eval_cache.jsonl")
    a100_w5 = [r for r in load_jsonl("results/ext3_a100/eval_cache.jsonl") if r["workload_id"] == "W5_confirmatory"]

    m910 = {r["config_hash"]: r for r in w5_910}
    ma100 = {r["config_hash"]: r for r in a100_w5}
    common_ok = [h for h in sorted(set(m910) & set(ma100)) if m910[h]["status"] == "OK" and ma100[h]["status"] == "OK"]

    def _key_no(c: Dict[str, Any], omit: str):
        return tuple((k, v) for k, v in sorted(c.items()) if k != omit)

    by_gmu: Dict[Any, Dict[float, str]] = {}
    by_eager: Dict[Any, Dict[bool, str]] = {}
    for h in common_ok:
        c = m910[h]["config"]
        by_gmu.setdefault(_key_no(c, "gpu_memory_utilization"), {})[c["gpu_memory_utilization"]] = h
        by_eager.setdefault(_key_no(c, "enforce_eager"), {})[c["enforce_eager"]] = h

    def _pair_deltas(group_map, k1, k2):
        d910, da100 = [], []
        for mp in group_map.values():
            if k1 in mp and k2 in mp:
                h1, h2 = mp[k1], mp[k2]
                d910.append(m910[h2]["p95_tpot_ms"] - m910[h1]["p95_tpot_ms"])
                da100.append(ma100[h2]["p95_tpot_ms"] - ma100[h1]["p95_tpot_ms"])
        return np.array(d910), np.array(da100)

    g82_910, g82_a100 = _pair_deltas(by_gmu, 0.75, 0.82)
    g88_910, g88_a100 = _pair_deltas(by_gmu, 0.75, 0.88)
    eag_910, eag_a100 = _pair_deltas(by_eager, False, True)

    fig = plt.figure(figsize=(9.2, 3.10))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.30, left=0.06, right=0.985, top=0.88, bottom=0.17)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel (a): Hardware Sensitivity Reversal (Testbed A)
    style_ax(ax1)
    labels = [
        f"Memory Cap\n0.75 to 0.82\n(n = {len(g82_910)})",
        f"Memory Cap\n0.75 to 0.88\n(n = {len(g88_910)})",
        f"Graph to\nEager Mode\n(n = {len(eag_910)})",
    ]
    med_910 = [float(np.median(g82_910)), float(np.median(g88_910)), float(np.median(eag_910))]
    med_a100 = [float(np.median(g82_a100)), float(np.median(g88_a100)), float(np.median(eag_a100))]
    iqr_910 = [float(np.percentile(a, 75) - np.percentile(a, 25)) / 2.0 for a in (g82_910, g88_910, eag_910)]
    iqr_a100 = [float(np.percentile(a, 75) - np.percentile(a, 25)) / 2.0 for a in (g82_a100, g88_a100, eag_a100)]

    ax1.axvspan(-0.52, 1.5, color="#EFF6FF", alpha=0.50, zorder=0)
    ax1.axvspan(1.5, 2.52, color="#FFF7ED", alpha=0.55, zorder=0)
    ax1.axvline(1.5, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, med_910, yerr=iqr_910, capsize=2.8, error_kw=dict(ecolor=INK, lw=0.9),
                 width=w, color=C_BLUE, edgecolor="white", linewidth=0.6, label="Ascend 910C (56–85% high-memory OOM)", zorder=3)
    b2 = ax1.bar(x + w / 2, med_a100, yerr=iqr_a100, capsize=2.8, error_kw=dict(ecolor=INK, lw=0.9),
                 width=w, color=C_ORANGE, edgecolor="white", linewidth=0.6, label="NVIDIA A100 (0% OOM, 100% eager miss)", zorder=3)
    ax1.axhline(0.0, color=SPINE, linewidth=0.95, zorder=2)

    for idx, (bar, err) in enumerate(zip(b1, iqr_910)):
        v = med_910[idx]
        lbl = f"+{v:.1f}" if v >= 0 else f"\u2212{abs(v):.1f}"
        ax1.text(bar.get_x() + bar.get_width() / 2, (v + err + 1.3) if v >= 0 else (v - err - 1.5),
                 lbl, ha="center", va="bottom" if v >= 0 else "top", fontsize=8.1, fontweight="bold", color=C_NAVY)
    for idx, (bar, err) in enumerate(zip(b2, iqr_a100)):
        v = med_a100[idx]
        lbl = "0.0" if abs(v) < 0.05 else (f"+{v:.1f}" if v >= 0 else f"\u2212{abs(v):.1f}")
        ax1.text(bar.get_x() + bar.get_width() / 2, (v + err + 1.3) if v >= 0 else (v - err - 1.5),
                 lbl, ha="center", va="bottom" if v >= 0 else "top", fontsize=8.1, fontweight="bold", color="#9A3412")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.1)
    ax1.set_ylabel("Median P95 TPOT Change (ms)")
    ax1.set_title(f"(a) Stack Sensitivity: 910C vs. A100 ({len(common_ok)} Shared Configs)", loc="left", fontsize=9.4)
    ax1.set_ylim(-8.5, 44.5)
    ax1.set_xlim(-0.52, 2.52)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.3)

    # Panel (b): Traffic-Overlap Speculative Polarity Reversal (Testbed B, Exp 5 exact values)
    tpot_mat = np.array([
        [74.5, 69.0, 74.8],   # Low 0% copy
        [71.8, 71.7, 69.1],   # Med 45% copy
        [67.7, 26.5, 19.4],   # High 100% copy
    ])
    acc_txt = [
        ["Baseline", "0.8% accept\n1.08×", "0.4% accept\n1.00×"],
        ["Baseline", "18.6% accept\n1.00×", "13.9% accept\n1.04×"],
        ["Baseline", "70.6% accept\n2.55×", "71.3% accept\n3.49×"],
    ]
    im = ax2.imshow(tpot_mat, cmap="RdYlGn_r", vmin=16, vmax=80, aspect="auto")
    for r in range(3):
        for c in range(3):
            v = tpot_mat[r, c]
            txt_col = "white" if (v < 30 or v > 69) else INK
            ax2.text(c, r - 0.14, f"{v:.1f} ms", ha="center", va="center",
                     fontsize=8.6, fontweight="bold", color=txt_col)
            ax2.text(c, r + 0.22, acc_txt[r][c], ha="center", va="center",
                     fontsize=7.2, fontweight="bold" if (r == 2 and c == 2) else "normal", color=txt_col, linespacing=1.08)

    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["Off", "3-gram", "5-gram"], fontsize=8.4)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["0% Copy\n(Novel)", "45% Copy\n(Mixed)", "100% Copy\n(Refactor)"], fontsize=8.1)
    ax2.set_xlabel("Speculative Decoding Mode (Tesla T4, Fixed Trace)")
    ax2.set_title("(b) Traffic Reversal: Speculative Decoding (T4 3×3)", loc="left", fontsize=9.5)
    for sp in ax2.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E1")
        sp.set_linewidth(0.8)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.048, pad=0.03)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("P95 TPOT (ms, lower is better)", fontsize=7.6)

    save_dual(fig, "fig_dual_polarity_inversion")


# =============================================================================
# FIGURE 3: Closing the Tail-Latency Cliff (Diagnose -> Fix -> Boundary)
# =============================================================================
def make_fig_closing_tail_cliff() -> None:
    fig = plt.figure(figsize=(10.2, 2.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.12, 1.0], wspace=0.48, left=0.055, right=0.985, top=0.86, bottom=0.19)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    for a in (ax1, ax2, ax3):
        style_ax(a)

    # Panel (a): Exp 1 5-Group Factorial Control (T4 W5, 3 unseen 90s traces)
    groups = ["Group A\n2048", "Group B\n512", "Group C\n512", "Group D\n2048", "Group E\nMem 0.82"]
    ttft_m = [1295.2, 1203.0, 1248.8, 1169.7, 1222.2]
    ttft_sd = [199.7, 167.8, 181.5, 153.7, 146.0]
    cols1 = [C_BLUE, "#60A5FA", C_ORANGE, "#FB923C", C_SLATE]
    x1 = np.arange(len(groups))
    ax1.bar(x1, ttft_m, yerr=ttft_sd, capsize=2.5, width=0.58, color=cols1, edgecolor="white", lw=0.6,
            error_kw=dict(ecolor=INK, lw=0.85), zorder=3)
    ax1.axhline(1120.0, color=C_CRIMSON, linestyle="--", lw=1.05, label="TTFT SLO (1120 ms)", zorder=4)
    ax1.annotate("−92 ms", xy=(0.5, 1535), ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_NAVY)
    ax1.annotate("−79 ms\n(reversed)", xy=(2.5, 1465), ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_CRIMSON, linespacing=0.95)
    ax1.text(2.0, 270, "0/15 met both SLOs\n14.9% accept, TPOT 168–176 ms", ha="center", va="center",
             fontsize=7.0, fontweight="bold", color="#9A3412",
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#FDBA74", lw=0.8), zorder=5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(groups, fontsize=7.1)
    ax1.set_xlabel("Batch Token Limit (A–D) or Memory Cap (E)", fontsize=7.3)
    ax1.set_ylabel("P95 TTFT (ms)")
    ax1.set_ylim(0, 2020)
    ax1.set_title("(a) T4 Factorial Control (Exp 1)", loc="left", fontsize=9.2)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.8)

    # Panel (b): Exp 2b Blind 90s Audit across 3 Disjoint Traces (T4 W5)
    methods2 = ["Ours v4\n(Throughput)", "Post-Hoc\n(99%)", "Margin-RSI\n(Search-Time)"]
    joint_pass = [33.3, 33.3, 77.8]
    tpot_pass = [33.3, 33.3, 100.0]
    tpot_vals = [161.1, 161.6, 100.8]
    tpot_sds = [42.3, 42.5, 7.9]

    x2 = np.arange(len(methods2))
    w2 = 0.34
    b_j = ax2.bar(x2 - w2 / 2, joint_pass, width=w2, color=C_TEAL, edgecolor="white", lw=0.6, label="Joint SLO Pass (%)", zorder=3)
    b_p = ax2.bar(x2 + w2 / 2, tpot_pass, width=w2, color="#3B82F6", edgecolor="white", lw=0.6, label="TPOT SLO Pass (%)", zorder=3)
    for bar, v in zip(b_j, joint_pass):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold" if v > 50 else "normal", color=C_TEAL)
    for bar, v in zip(b_p, tpot_pass):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold" if v > 50 else "normal", color=C_NAVY)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(C_CRIMSON)
    ax2_r.errorbar(x2, tpot_vals, yerr=tpot_sds, color=C_CRIMSON, marker="D", markersize=4.5, lw=1.4, capsize=2.8,
                   label="P95 TPOT (ms)", zorder=5)
    ax2_r.axhline(122.0, color=C_CRIMSON, linestyle=":", lw=1.0, zorder=2)
    ax2_r.set_ylabel("P95 TPOT (ms)", color=C_CRIMSON, fontsize=8.2)
    ax2_r.tick_params(axis="y", colors=C_CRIMSON, labelsize=7.8)
    ax2_r.set_ylim(55, 225)
    ax2_r.annotate(
        "100.8 ± 7.9 ms\n60.3 ms lower, 5.4× less SD",
        xy=(1.96, 100.8),
        xytext=(1.12, 74.0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.30,head_width=0.16", color=C_CRIMSON, lw=1.05, connectionstyle="arc3,rad=0.14"),
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=C_CRIMSON,
        bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec="#FECACA", lw=0.7),
        zorder=6,
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(methods2, fontsize=7.3)
    ax2.set_ylabel("Blind 90s Pass Rate (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("(b) Margin-Aware Fix (Exp 2b, 2.33×)", loc="left", fontsize=9.2)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.5)

    # Panel (c): Overload TTFT (910C +10% & T4 W6 +16%) — exact per-method attribution
    regimes = ["910C W5\n(+10% QPS)", "910C W6\n(+10% QPS)", "T4 W6\n(+16% QPS)"]
    def_ttft = [15079.9, 35935.8, 686.2]
    tpe_ttft = [986.9, 319.9, 27651.0]
    rsi_ttft = [1105.7, 324.3, 782.5]

    x3 = np.arange(len(regimes))
    w3 = 0.25
    ax3.bar(x3 - w3, def_ttft, width=w3, color=C_SLATE, edgecolor="white", lw=0.5, label="Default", zorder=3)
    ax3.bar(x3, tpe_ttft, width=w3, color=C_ORANGE, edgecolor="white", lw=0.5, label="Optuna TPE", zorder=3)
    ax3.bar(x3 + w3, rsi_ttft, width=w3, color=C_BLUE, edgecolor="white", lw=0.5, label="RSI and Margin-RSI", zorder=3)
    ax3.set_yscale("log")
    ax3.set_ylim(100, 160000)
    ax3.text(0.0, 22000, "13.6×\nvs. Default", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_NAVY)
    ax3.text(1.0, 48000, "110.8×\nvs. Default", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_NAVY)
    ax3.text(2.0, 38000, "35.3×\nvs. TPE", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_NAVY)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(regimes, fontsize=7.5)
    ax3.set_ylabel("Overload P95 TTFT (ms, log)")
    ax3.set_title("(c) Overload TTFT Contrast", loc="left", fontsize=9.2)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.6)

    save_dual(fig, "fig_closing_tail_cliff")


# =============================================================================
# APPENDIX FIGURE: Testbed B 36-Trial Safety Breakdown & Monotonic tau_b
# =============================================================================
def make_fig_app_t4_ladder() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.15), gridspec_kw={"width_ratios": [1.32, 1.0]})
    style_ax(ax1, ygrid=False)
    style_ax(ax2, ygrid=True)

    # Panel (a): Testbed B W6 36-trial safety breakdown (Table 5a exact counts out of 36)
    methods = ["Optuna TPE", "TPE + Guard", "Margin-RSI v4", "Ours v4", "ZeroLLM v2", "ZeroLLM v4"]
    feas = np.array([0, 5, 29, 33, 36, 36]) / 36.0 * 100.0
    viol = np.array([5, 16, 7, 0, 0, 0]) / 36.0 * 100.0
    crash = np.array([31, 15, 0, 3, 0, 0]) / 36.0 * 100.0

    y = np.arange(len(methods))
    ax1.barh(y, feas, color=C_TEAL, edgecolor="white", lw=0.6, label="Feasible (SLO Met)")
    ax1.barh(y, viol, left=feas, color=C_AMBER, edgecolor="white", lw=0.6, label="SLO Violated")
    ax1.barh(y, crash, left=feas + viol, color=C_CRIMSON, edgecolor="white", lw=0.6, label="Invalid, OOM, or Timeout")
    for i in range(len(methods)):
        if feas[i] >= 12:
            ax1.text(feas[i] / 2, i, f"{feas[i]:.1f}%", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white")
        elif feas[i] == 0:
            ax1.text(2.0, i, "0%", ha="left", va="center", fontsize=7.8, fontweight="bold", color=INK)
        if crash[i] >= 25:
            ax1.text(feas[i] + viol[i] + crash[i] / 2, i, f"{crash[i]:.1f}% crash", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white")

    ax1.set_yticks(y)
    ax1.set_yticklabels(methods, fontsize=8.3)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of 36 Logical GPU Evaluations (%)")
    ax1.set_title("(a) Testbed B Unseen W6 Exploration Safety (Tesla T4)", loc="left", fontsize=9.6)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=3, frameon=False, fontsize=7.5)

    # Panel (b): Testbed B monotonic white-box code evolution (Table 3 exact values)
    vers = ["v0", "v1", "v2", "v3", "v4"]
    x = np.arange(len(vers))
    train_tau = [0.000, 0.460, 0.480, 0.506, 0.559]
    w5_tau = [0.000, 0.501, 0.534, 0.535, 0.514]
    w6_tau = [0.000, 0.416, 0.487, 0.485, 0.495]
    w6_rec = [0.000, 1.000, 1.000, 1.000, 1.000]

    ax2.plot(x, train_tau, color=C_BLUE, marker="o", lw=2.0, label=r"Train Mean $\tau_b$ ($W_1$–$W_4$)")
    ax2.plot(x, w5_tau, color=C_TEAL, marker="s", lw=1.6, linestyle="--", label=r"Unseen $W_5$ $\tau_b$ (182 configs)")
    ax2.plot(x, w6_tau, color=C_PURPLE, marker="^", lw=1.6, linestyle="-.", label=r"Unseen $W_6$ $\tau_b$ (109 configs)")
    ax2.plot(x, w6_rec, color=C_ORANGE, marker="D", lw=1.4, linestyle=":", label=r"$W_6$ Crash Recall (0 false rejects)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r"$v_0$", r"$v_1$", r"$v_2$", r"$v_3$", r"$v_4$"], fontsize=8.8)
    ax2.set_ylim(-0.04, 1.08)
    ax2.set_xlabel("Frozen Python Ranker Generation")
    ax2.set_ylabel(r"Kendall's $\tau_b$ or Crash Recall")
    ax2.set_title("(b) Testbed B Monotonic Code Evolution (387 Configs)", loc="left", fontsize=9.6)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.2)

    fig.tight_layout(pad=0.45, w_pad=1.0)
    save_dual(fig, "fig_app_t4_ladder")


def main() -> None:
    make_fig0_unified_pipeline()
    make_fig_dual_polarity()
    make_fig_closing_tail_cliff()
    make_fig_app_t4_ladder()
    print(f"Generated all 4 unified publication figures in {OUT_DIR} and {TEX_FIG_DIR}")


if __name__ == "__main__":
    main()
