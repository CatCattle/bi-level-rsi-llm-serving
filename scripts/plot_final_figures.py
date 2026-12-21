"""Generate Best-Paper editorial vector PDF and 300 DPI PNG figures (Figures 2–7).

Every figure is exported at exact 5.50-inch physical width (`figsize=(5.50, H)`,
without `bbox_inches='tight'` width expansion) so that LaTeX inclusion at
`width=\\linewidth` (396 pt) preserves 1:1 print scale and keeps all ordinary embedded
PDF labels >= 7.3 pt at final printed dimensions (logarithmic tick superscripts smaller).

Reads directly from verified real-hardware JSON/JSONL artifacts:
  - results/conf_w5/confirmatory_W5_confirmatory_summary.json & eval_cache.jsonl
  - results/conf_w6_decode/confirmatory_W6_unseen_decode_summary.json & eval_cache.jsonl
  - results/conf_14b/baselines/ext1a_14b_baselines_summary.json
  - results/conf_14b/rsi_adapt/ext1a_14b_rsi_adapt_summary.json
  - results/ext3_a100/a100_transfer_summary.json & eval_cache.jsonl
  - results/real_910c_v3/eval_cache.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PNG_DIR = ROOT / "results" / "final_figures"
PDF_DIR = ROOT / "report_latex" / "figures"
PNG_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)

# Unified Figure Gallery x Flaticon Lineal Color styling
INK = "#1E293B"
MUTED = "#64748B"
SPINE = "#475569"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.4,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlepad": 6.0,
    "axes.labelsize": 8.3,
    "axes.labelcolor": INK,
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.75,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "xtick.color": SPINE,
    "ytick.color": SPINE,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
    "hatch.linewidth": 0.65,
})

# Cohesive muted academic gallery palette (matching Figures 1-4)
C_DEFAULT = "#94A3B8"   # Cool slate gray: fixed Default
C_RAND    = "#CBD5E1"   # Light cool slate: Random + Guard
C_STATIC  = "#64748B"   # Charcoal slate: Static-2
C_TPE     = "#E06D44"   # Warm terracotta: Unfiltered TPE & NVIDIA A100
C_TPEG    = "#F4A261"   # Soft amber: TPE + Guard / secondary warm
C_KB2R2   = "#60A5FA"   # Soft sky blue: KB2/R2
C_KB4R0   = "#7C6FA8"   # Muted periwinkle-violet: KB4/R0 (Experience-Only)
C_KB2R4   = "#14B8A6"   # Crisp teal: KB2/R4 (Code Upgrade)
C_RSI     = "#3B71CA"   # Editorial cobalt: Full M8 & Ascend 910C
C_RSI_DK  = "#1E40AF"   # Deep cobalt: Full M100
C_ZERO2   = "#94A3B8"   # Muted steel: Zero v2
C_ZERO2_B = "#64748B"   # Steel slate for Zero v2 distinct from Default
C_ZERO4   = "#0D9488"   # Academic teal: Zero v4 (Code-only Hero)
C_PASS    = "#0F766E"
C_FAIL    = "#C2410C"


def style_ax(ax: plt.Axes, ygrid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", which="both", length=3.0, width=0.75, color=SPINE)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linestyle="-", linewidth=0.65, alpha=0.95)
        ax.xaxis.grid(False)


def load_json(rel: str) -> Dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def load_jsonl(rel: str) -> List[Dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in (ROOT / rel).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(PDF_DIR / f"{stem}.pdf")
    fig.savefig(PNG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def plot_fig1_confirmatory_w5_w6(w5: Dict[str, Any], w6: Dict[str, Any]) -> None:
    """Supplementary Figure: 12-method confirmatory comparison with semantic regime shading."""
    methods = [
        ("Default", "Default", C_DEFAULT),
        ("Random_Safe", "Rand+G", C_RAND),
        ("Static_2Rule_Safe", "Static-2", C_STATIC),
        ("Official_Optuna_TPE", "TPE", C_TPE),
        ("Official_Safe_TPE", "TPE+G", C_TPEG),
        ("CrossAbl_KBv2_Rankerv2", "KB2/R2", C_KB2R2),
        ("CrossAbl_KBv4_Rankerv0_ExpOnly", "KB4/R0", C_KB4R0),
        ("CrossAbl_KBv2_Rankerv4", "KB2/R4", C_KB2R4),
        ("FullRSI_v4_M8", "Full M8", C_RSI),
        ("FullRSI_v4_M100_Hybrid", "Full M100", C_RSI_DK),
        ("ZeroLLM_v2", "Zero v2", "#7C93B0"),
        ("ZeroLLM_v4", "Zero v4", C_ZERO4),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(5.50, 5.45), sharex=True)
    for p_idx, (ax, data, title, ymax) in enumerate([
        (axes[0], w5, "(a) W5 Mixed Bimodal (Ascend 910C, Qwen2.5-7B)", 1030),
        (axes[1], w6, "(b) W6 Unseen Decode-Heavy (Ascend 910C, Qwen2.5-7B)", 1420),
    ]):
        style_ax(ax, ygrid=True)
        # Subtle regime tint separating Baselines (0..4) from Bi-Level RSI (5..11)
        ax.axvspan(4.5, 11.65, color="#EFF6FF", alpha=0.65, zorder=0)
        ax.axvline(4.5, color="#93C5FD", linestyle="--", linewidth=0.85, zorder=1)

        comp = data["comparison"]
        x = np.arange(len(methods))
        exp_vals = [comp[m[0]]["expected_feasible_tput"] for m in methods]
        cond_vals = [comp[m[0]]["conditional_feasible_tput"] for m in methods]
        colors = [m[2] for m in methods]

        ax.bar(
            x,
            exp_vals,
            width=0.66,
            color=colors,
            edgecolor="white",
            linewidth=0.55,
            zorder=3,
            label="Expected feasible throughput (0 on miss)",
        )
        cond_x, cond_y = [], []
        for i, m in enumerate(methods):
            r = comp[m[0]]
            if 0.0 < r["slo_success_rate"] < 1.0:
                cond_x.append(i)
                cond_y.append(r["conditional_feasible_tput"])
        if cond_x:
            ax.scatter(
                cond_x,
                cond_y,
                marker="D",
                s=34,
                color=INK,
                facecolor="#FDE047",
                linewidth=0.95,
                zorder=5,
                label="Conditional throughput (passing seeds)",
            )

        for i, m in enumerate(methods):
            r = comp[m[0]]
            slo_pct = int(round(r["slo_success_rate"] * 100))
            cr_s = f"c{r['mean_crashes']:.1f}"
            has_diamond = 0.0 < r["slo_success_rate"] < 1.0
            top_y = max(exp_vals[i], cond_vals[i] if has_diamond else 0)
            y_pad = ymax * (0.048 if has_diamond else 0.022)
            ax.text(
                i,
                top_y + y_pad,
                f"{slo_pct}%\n{cr_s}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=INK if i >= 5 else MUTED,
                fontweight="bold" if i in (8, 9, 11) else "normal",
                linespacing=1.05,
            )

        # Clean regime headers at top of each panel
        ax.text(2.0, ymax * 0.94, "Baselines", ha="center", va="top", fontsize=7.5, fontweight="bold", color=MUTED)
        ax.text(8.0, ymax * 0.94, "Bi-Level RSI & Ablations", ha="center", va="top", fontsize=7.5, fontweight="bold", color=C_RSI_DK)

        ax.set_ylabel("Feasible Throughput (tok/s)")
        ax.set_title(title, loc="left", fontsize=8.6)
        ax.set_ylim(0, ymax)
        ax.set_xlim(-0.65, 11.65)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=2,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.2,
    )
    axes[1].set_xticks(np.arange(len(methods)))
    axes[1].set_xticklabels([m[1] for m in methods], fontsize=7.8, rotation=28, ha="right")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945), pad=0.45, h_pad=0.95)
    save_both(fig, "fig1_confirmatory_w5_w6")


def plot_fig2_convergence_and_ablation(w5: Dict[str, Any], w6: Dict[str, Any]) -> None:
    """Supplementary Figure: Anytime convergence + cross-ablation query efficiency."""
    fig, axes = plt.subplots(2, 1, figsize=(5.50, 5.65))

    # Panel (a)
    ax = axes[0]
    style_ax(ax, ygrid=True)
    curves_spec = [
        ("FullRSI_v4_M8", "Full M8", C_RSI, "-", "o", 2.1),
        ("FullRSI_v4_M100_Hybrid", "Full M100", C_RSI_DK, "--", "s", 1.65),
        ("CrossAbl_KBv4_Rankerv0_ExpOnly", "KB4/R0", C_KB4R0, "-.", "^", 1.6),
        ("Static_2Rule_Safe", "Static-2", C_STATIC, ":", "v", 1.6),
        ("Official_Safe_TPE", "TPE+G", C_TPEG, "--", "D", 1.55),
        ("Official_Optuna_TPE", "TPE", C_TPE, ":", "X", 1.55),
    ]
    steps = np.arange(1, 13)
    for key, short_name, col, ls, mk, lw in curves_spec:
        rec = w5["comparison"][key]
        slo_p = int(round(rec["slo_success_rate"] * 100))
        q1 = rec["mean_first_slo_step"]
        label = f"{short_name} ({slo_p}%, {q1:.1f} q)"
        mat = np.array([s["curve_best_feasible_tput"] for s in rec["per_seed"]], dtype=float)
        mean_c = mat.mean(axis=0)
        std_c = mat.std(axis=0, ddof=1)
        ax.plot(
            steps,
            mean_c,
            label=label,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.45,
            linewidth=lw,
            zorder=4 if key == "FullRSI_v4_M8" else 3,
        )
        if key in ("FullRSI_v4_M8", "Official_Optuna_TPE"):
            ax.fill_between(steps, np.clip(mean_c - std_c, 0, None), mean_c + std_c, color=col, alpha=0.11, zorder=1)

    ax.set_xlabel(r"Logical Evaluator Query ($t = 1, \ldots, 12$)")
    ax.set_ylabel("Mean Best Feasible Throughput (tok/s)")
    ax.set_title("(a) Anytime Search Convergence on W5 Mixed", loc="left", fontsize=8.6)
    ax.set_xticks(steps)
    ax.set_ylim(-20, 1020)
    ax.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        fontsize=7.45,
        columnspacing=0.9,
    )

    # Panel (b)
    ax2 = axes[1]
    style_ax(ax2, ygrid=True)
    ab_methods = [
        ("CrossAbl_KBv2_Rankerv2", "KB2/R2"),
        ("CrossAbl_KBv4_Rankerv0_ExpOnly", "KB4/R0\n(Exp)"),
        ("CrossAbl_KBv2_Rankerv4", "KB2/R4\n(Code)"),
        ("FullRSI_v4_M8", "Full M8"),
        ("ZeroLLM_v2", "Zero v2"),
        ("ZeroLLM_v4", "Zero v4"),
    ]
    x = np.arange(len(ab_methods))
    w = 0.36
    w5_steps = [w5["comparison"][m[0]]["mean_first_slo_step"] for m in ab_methods]
    w6_steps = [w6["comparison"][m[0]]["mean_first_slo_step"] for m in ab_methods]

    b1 = ax2.bar(x - w / 2, w5_steps, width=w, color=C_RSI, edgecolor="white", linewidth=0.55, label="W5 Mixed (Bimodal)")
    b2 = ax2.bar(x + w / 2, w6_steps, width=w, color=C_ZERO4, edgecolor="white", linewidth=0.55, label="W6 Unseen Decode")

    for i, bar in enumerate(b1):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.25,
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold" if i == 3 else "normal",
            color=C_RSI if i == 3 else INK,
        )
    for i, bar in enumerate(b2):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.25,
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold" if i == 2 else "normal",
            color=C_ZERO4 if i == 2 else INK,
        )

    w5_m8_exact = float(np.mean([s["first_slo_step"] for s in w5["comparison"]["FullRSI_v4_M8"]["per_seed"]]))
    w5_exp_exact = float(np.mean([s["first_slo_step"] for s in w5["comparison"]["CrossAbl_KBv4_Rankerv0_ExpOnly"]["per_seed"]]))
    w6_r2_exact = float(np.mean([s["first_slo_step"] for s in w6["comparison"]["CrossAbl_KBv2_Rankerv2"]["per_seed"]]))
    w6_r4_exact = float(np.mean([s["first_slo_step"] for s in w6["comparison"]["CrossAbl_KBv2_Rankerv4"]["per_seed"]]))
    w5_red = 100.0 * (1.0 - w5_m8_exact / w5_exp_exact)
    w6_red = 100.0 * (1.0 - w6_r4_exact / w6_r2_exact)

    ax2.annotate(
        f"−{w5_red:.1f}% vs. KB4/R0",
        xy=(3 - w / 2 + 0.02, w5_steps[3] + 1.05),
        xytext=(2.85, 10.15),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=C_RSI, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        fontsize=7.45,
        fontweight="bold",
        color=C_RSI,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD", lw=0.8),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in ab_methods], fontsize=7.8)
    ax2.set_ylabel("Queries to First Feasible (↓)")
    ax2.set_title("(b) Cross-Ablation & Zero-LLM Query Efficiency", loc="left", fontsize=8.6)
    ax2.set_ylim(0, 12.2)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.6)

    fig.tight_layout(pad=0.45, h_pad=1.0)
    save_both(fig, "fig2_convergence_and_ablation")


def plot_fig3_offline_ranker_audit(
    w5: Dict[str, Any],
    w6: Dict[str, Any],
    c14_base: Dict[str, Any],
    a100: Dict[str, Any],
) -> None:
    """Supplementary Figure: White-box offline ranker audit across 4 unseen search pools."""
    fig, axes = plt.subplots(2, 1, figsize=(5.50, 5.55), sharex=True)

    pools = [
        ("W5 Mixed\n(910C 7B, n=142)", w5["offline_audit"]["v2"], w5["offline_audit"]["v4"]),
        ("W6 Decode\n(910C 7B, n=176)", w6["offline_audit"]["v2"], w6["offline_audit"]["v4"]),
        ("W5 14B\n(910C 14B, n=68)", None, c14_base["offline_v4_on_14b_pool"]),
        ("W5 A100\n(A100 7B, n=96)", None, a100["offline_cross_hw_audit"]["v4_910C_zeroshot"]),
    ]

    ax = axes[0]
    style_ax(ax, ygrid=True)
    x = np.arange(len(pools))
    w = 0.25
    tau_v4 = [p[2]["mean_kendall_tau"] for p in pools]
    ftau_v4 = [p[2]["feasible_kendall_tau"] for p in pools]
    ftau_v2 = [p[1]["feasible_kendall_tau"] if p[1] else np.nan for p in pools]

    b1 = ax.bar(x - w, tau_v4, width=w, color=C_RSI, edgecolor="white", linewidth=0.55, label=r"v4: Overall $\tau_b$")
    b2 = ax.bar(x, ftau_v4, width=w, color=C_ZERO4, edgecolor="white", linewidth=0.55, label=r"v4: Feasible-subset $\tau_{\mathrm{feas}}$")
    v2_idx = [i for i, v in enumerate(ftau_v2) if not np.isnan(v)]
    v2_vals = [ftau_v2[i] for i in v2_idx]
    b3 = ax.bar(
        [i + w for i in v2_idx],
        v2_vals,
        width=w,
        color="#FDE68A",
        edgecolor="#B45309",
        linewidth=0.75,
        hatch="///",
        label=r"v2: Feasible-subset $\tau_{\mathrm{feas}}$",
    )

    ax.axhline(0, color=SPINE, linewidth=0.9)

    def _fmt_signed(val: float) -> str:
        return f"+{val:.2f}" if val >= 0 else f"\u2212{abs(val):.2f}"

    for i, bar in enumerate(b1):
        h = bar.get_height()
        ha = "right" if i == 3 else "center"
        x_pos = bar.get_x() + bar.get_width() / 2 + (0.04 if i == 3 else 0.0)
        ax.text(x_pos, h + 0.05, _fmt_signed(h), ha=ha, va="bottom", fontsize=7.5, fontweight="bold", color=C_RSI_DK)

    for i, bar in enumerate(b2):
        h = bar.get_height()
        if i == 0:
            ax.text(0.125, h - 0.06, f"{_fmt_signed(h)} (both)", ha="center", va="top", fontsize=7.4, fontweight="bold", color=C_FAIL)
        elif i == 3:
            ax.text(bar.get_x() + bar.get_width() / 2 + 0.04, h + 0.14, _fmt_signed(h), ha="left", va="bottom", fontsize=7.5, fontweight="bold", color=C_ZERO4)
        else:
            ax.text(bar.get_x() + bar.get_width() / 2 + 0.055, h + 0.05, _fmt_signed(h), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_ZERO4)

    for idx_pos, bar in zip(v2_idx, b3):
        if idx_pos == 0:
            continue
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h - 0.06, _fmt_signed(h), ha="center", va="top", fontsize=7.5, fontweight="bold", color="#92400E")

    tau_gain = ftau_v4[1] - ftau_v2[1]
    ax.annotate(
        f"{_fmt_signed(tau_gain)} gain (v2 to v4)",
        xy=(1.0, ftau_v4[1] + 0.19),
        xytext=(1.78, 0.81),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=C_ZERO4, lw=1.1, connectionstyle="arc3,rad=0.12"),
        fontsize=7.5,
        fontweight="bold",
        color=C_ZERO4,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#5EEAD4", lw=0.8),
    )
    ax.set_ylabel(r"Kendall's $\tau_b$")
    ax.set_title("(a) Overall vs. Feasible-Subset Ranking Correlation", loc="left", fontsize=8.6)
    ax.set_ylim(-1.02, 1.05)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=7.45)

    ax2 = axes[1]
    style_ax(ax2, ygrid=True)
    rec = [p[2]["crash_filter_recall"] * 100 for p in pools]
    prec = [p[2]["crash_filter_precision"] * 100 for p in pools]
    fpr = [p[2]["ok_false_reject_rate"] * 100 for p in pools]

    r1 = ax2.bar(x - w, rec, width=w, color=C_ZERO4, edgecolor="white", linewidth=0.55, label="Hard-reject crash recall (%)")
    r2 = ax2.bar(x, prec, width=w, color=C_KB2R2, edgecolor="white", linewidth=0.55, label="Hard-reject crash precision (%)")
    r3 = ax2.bar(x + w, fpr, width=w, color=C_TPE, edgecolor="white", linewidth=0.55, label="OK config false-reject rate (%)")

    for bar in list(r1) + list(r2) + list(r3):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.45, color=INK)

    ax2.annotate(
        "15/90 OK rejected\n(memory cap > 0.905)",
        xy=(3 + w, fpr[3] + 11.5),
        xytext=(3.06, 129.0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=C_TPE, lw=1.05, connectionstyle="arc3,rad=-0.12"),
        fontsize=7.3,
        fontweight="bold",
        color="#9A3412",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFF7ED", ec="#FDBA74", lw=0.8),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([p[0] for p in pools], fontsize=7.8)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) Ranker v4 Hard-Rejection Audit Across Four Unseen Pools", loc="left", fontsize=8.6)
    ax2.set_ylim(0, 150)
    ax2.legend(loc="upper left", ncol=1, frameon=False, fontsize=7.5)

    fig.tight_layout(rect=(0.025, 0.0, 1.0, 1.0), pad=0.45, h_pad=0.95)
    save_both(fig, "fig3_offline_ranker_audit")


def _compute_hw_stats() -> Dict[str, Any]:
    w5_910 = load_jsonl("results/conf_w5/eval_cache.jsonl")
    w6_910 = load_jsonl("results/conf_w6_decode/eval_cache.jsonl")
    v3_910 = load_jsonl("results/real_910c_v3/eval_cache.jsonl")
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

    def _oom_rate(recs):
        sub = [r for r in recs if r["config"]["gpu_memory_utilization"] >= 0.93 and not r["config"]["enforce_eager"]]
        oom = sum(1 for r in sub if r["status"] == "CRASH_OOM")
        return (100.0 * oom / max(1, len(sub))), oom, len(sub)

    a100_eager_ok = [r for r in a100_w5 if r["status"] == "OK" and r["config"]["enforce_eager"]]
    a100_eager_fail = sum(1 for r in a100_eager_ok if not r["slo_met"])
    a100_graph_ok = [r for r in a100_w5 if r["status"] == "OK" and not r["config"]["enforce_eager"]]
    a100_graph_fail = sum(1 for r in a100_graph_ok if not r["slo_met"])

    return {
        "common_ok_n": len(common_ok),
        "g82": _pair_deltas(by_gmu, 0.75, 0.82),
        "g88": _pair_deltas(by_gmu, 0.75, 0.88),
        "eag": _pair_deltas(by_eager, False, True),
        "oom_v3": _oom_rate(v3_910),
        "oom_w5": _oom_rate(w5_910),
        "oom_w6": _oom_rate(w6_910),
        "oom_a100": _oom_rate(a100_w5),
        "a100_graph_slo_fail": (100.0 * a100_graph_fail / max(1, len(a100_graph_ok)), a100_graph_fail, len(a100_graph_ok)),
        "a100_eager_slo_fail": (100.0 * a100_eager_fail / max(1, len(a100_eager_ok)), a100_eager_fail, len(a100_eager_ok)),
    }


def plot_fig4_hardware_physics_inversion() -> None:
    """Main-Body Figure 2: Compact Best-Paper 3-panel cross-stack sensitivity inversion."""
    st = _compute_hw_stats()
    g82_910, g82_a100 = st["g82"]
    g88_910, g88_a100 = st["g88"]
    eag_910, eag_a100 = st["eag"]

    # Compact 2.68-inch height so it fits natively inside Page 5 of the 6-page main body!
    fig = plt.figure(figsize=(5.50, 2.68))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.18, 1.0],
        width_ratios=[1.55, 1.0],
        hspace=0.58,
        wspace=0.34,
        left=0.11,
        right=0.985,
        top=0.915,
        bottom=0.125,
    )
    ax_top = fig.add_subplot(gs[0, :])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    style_ax(ax_top, ygrid=True)
    style_ax(ax_bl, ygrid=True)
    style_ax(ax_br, ygrid=True)

    labels = [
        f"GMU 0.75→0.82 (n={len(g82_910)})",
        f"GMU 0.75→0.88 (n={len(g88_910)})",
        f"Graph→Eager (n={len(eag_910)})",
    ]
    med_910 = [float(np.median(g82_910)), float(np.median(g88_910)), float(np.median(eag_910))]
    med_a100 = [float(np.median(g82_a100)), float(np.median(g88_a100)), float(np.median(eag_a100))]
    iqr_910 = [float(np.percentile(a, 75) - np.percentile(a, 25)) / 2.0 for a in (g82_910, g88_910, eag_910)]
    iqr_a100 = [float(np.percentile(a, 75) - np.percentile(a, 25)) / 2.0 for a in (g82_a100, g88_a100, eag_a100)]

    # Subtle vertical contrast zone separating GMU sensitivity (left) vs Eager sensitivity (right)
    ax_top.axvspan(-0.55, 1.5, color="#EFF6FF", alpha=0.45, zorder=0)
    ax_top.axvspan(1.5, 2.55, color="#FFF7ED", alpha=0.55, zorder=0)
    ax_top.axvline(1.5, color="#CBD5E1", linestyle="--", linewidth=0.85, zorder=1)

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax_top.bar(
        x - w / 2,
        med_910,
        yerr=iqr_910,
        capsize=2.6,
        error_kw=dict(ecolor=INK, lw=0.85),
        width=w,
        color=C_RSI,
        edgecolor="white",
        linewidth=0.55,
        label="Ascend 910C (vLLM 0.30.0)",
        zorder=3,
    )
    b2 = ax_top.bar(
        x + w / 2,
        med_a100,
        yerr=iqr_a100,
        capsize=2.6,
        error_kw=dict(ecolor=INK, lw=0.85),
        width=w,
        color=C_TPE,
        edgecolor="white",
        linewidth=0.55,
        label="NVIDIA A100-40GB (vLLM 0.35.0)",
        zorder=3,
    )
    ax_top.axhline(0.0, color=SPINE, linewidth=0.9, zorder=2)

    for idx, (bar, err) in enumerate(zip(b1, iqr_910)):
        v = med_910[idx]
        lbl_v = f"+{v:.2f}" if v >= 0 else f"\u2212{abs(v):.2f}"
        y_txt = (v + err + 1.4) if v >= 0 else (v - err - 1.5)
        ax_top.text(
            bar.get_x() + bar.get_width() / 2,
            y_txt,
            lbl_v,
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=7.5,
            fontweight="bold",
            color=C_RSI_DK,
        )
    for idx, (bar, err) in enumerate(zip(b2, iqr_a100)):
        v = med_a100[idx]
        lbl_v = "0.00" if abs(v) < 0.005 else (f"+{v:.2f}" if v >= 0 else f"\u2212{abs(v):.2f}")
        y_txt = (v + err + 1.4) if v >= 0 else (v - err - 1.5)
        ax_top.text(
            bar.get_x() + bar.get_width() / 2,
            y_txt,
            lbl_v,
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=7.5,
            fontweight="bold",
            color="#9A3412",
        )

    ax_top.set_xticks(x)
    ax_top.set_xticklabels(labels, fontsize=7.6)
    ax_top.set_ylabel(r"$\Delta$ P95 TPOT (ms)", fontsize=7.8)
    ax_top.set_title(f"(a) Matched-Pair Latency Sensitivity ({st['common_ok_n']} Shared OK Configs; IQR/2)", loc="left", fontsize=8.3)
    ax_top.set_ylim(-8.5, 43.0)
    ax_top.set_xlim(-0.55, 2.55)
    ax_top.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.35, columnspacing=0.9)

    oom_items = [
        ("910C v3\n(W1–W5)", st["oom_v3"], C_RSI),
        ("910C\nW5", st["oom_w5"], C_RSI),
        ("910C\nW6", st["oom_w6"], C_RSI),
        ("A100\nW5", st["oom_a100"], C_ZERO4),
    ]
    x1 = np.arange(len(oom_items))
    bars1 = ax_bl.bar(x1, [it[1][0] for it in oom_items], width=0.56, color=[it[2] for it in oom_items], edgecolor="white", linewidth=0.55)
    for bar, (_, (rate, o, n), col) in zip(bars1, oom_items):
        ax_bl.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 3.5,
            f"{rate:.1f}%\n({o}/{n})",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=C_ZERO4 if o == 0 else INK,
            linespacing=1.02,
        )
    ax_bl.set_xticks(x1)
    ax_bl.set_xticklabels([it[0] for it in oom_items], fontsize=7.35)
    ax_bl.set_ylabel("OOM Rate (%)", fontsize=7.8)
    ax_bl.set_title("(b) Graph GMU ≥ 0.93 OOM", loc="left", fontsize=8.3)
    ax_bl.set_ylim(0, 126)

    slo_items = [
        ("A100 Graph\n(OK)", st["a100_graph_slo_fail"], C_TPEG),
        ("A100 Eager\n(OK)", st["a100_eager_slo_fail"], C_TPE),
    ]
    x2 = np.arange(len(slo_items))
    bars2 = ax_br.bar(x2, [it[1][0] for it in slo_items], width=0.46, color=[it[2] for it in slo_items], edgecolor="white", linewidth=0.55)
    for bar, (_, (rate, f, n), _) in zip(bars2, slo_items):
        ax_br.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 3.5,
            f"{rate:.1f}%\n({f}/{n})",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#9A3412" if rate == 100.0 else INK,
            linespacing=1.02,
        )
    ax_br.set_xticks(x2)
    ax_br.set_xticklabels([it[0] for it in slo_items], fontsize=7.35)
    ax_br.set_ylabel("SLO Fail (%)", fontsize=7.8)
    ax_br.set_title("(c) A100 W5 SLO Fail", loc="left", fontsize=8.3)
    ax_br.set_ylim(0, 134)

    save_both(fig, "fig4_hardware_physics_inversion")


def plot_fig5_cross_model_and_hardware(
    c14_base: Dict[str, Any],
    c14_rsi: Dict[str, Any],
    a100: Dict[str, Any],
) -> None:
    """Supplementary Figure: 2x2 cross-model (7B->14B) and cross-platform (910C->A100) transfer."""
    fig, axes = plt.subplots(2, 2, figsize=(5.50, 5.15), sharex="col", gridspec_kw={"height_ratios": [1.35, 1.0]})
    for row in axes:
        for a in row:
            style_ax(a, ygrid=True)

    m14 = [
        ("Def", c14_base["comparison"]["14B_Default"], C_DEFAULT),
        ("Rand+G", c14_base["comparison"]["14B_Random_Safe"], C_RAND),
        ("TPE", c14_base["comparison"]["14B_Official_Optuna_TPE"], C_TPE),
        ("TPE+G", c14_base["comparison"]["14B_Official_Safe_TPE"], C_TPEG),
        ("7B Zero", c14_base["comparison"]["14B_Transfer7B_v4_ZeroLLM"], C_ZERO4),
        ("7B M100", c14_rsi["comparison"]["14B_Transfer7B_v4_M100"], C_KB2R2),
        ("14B v5", c14_rsi["comparison"]["14B_Adapted_v5_M100"], C_RSI),
    ]
    x14 = np.arange(len(m14))
    tp14 = [r[1]["mean_best_feasible_tput"] for r in m14]
    cr14 = [r[1]["mean_crashes"] for r in m14]
    cols14 = [r[2] for r in m14]

    axes[0, 0].axvspan(3.5, 6.55, color="#EFF6FF", alpha=0.55, zorder=0)
    axes[1, 0].axvspan(3.5, 6.55, color="#EFF6FF", alpha=0.55, zorder=0)

    b1 = axes[0, 0].bar(x14, tp14, width=0.62, color=cols14, edgecolor="white", linewidth=0.55)
    for i, (bar, v) in enumerate(zip(b1, tp14)):
        y_off = 10 if (i % 2 == 0) else 34
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, v + y_off, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3, color=INK)
    axes[0, 0].set_ylabel("Best Feasible Throughput (tok/s)")
    axes[0, 0].set_title("(a) 7B to 14B Transfer (910C)", loc="left", fontsize=8.5)
    axes[0, 0].set_ylim(0, 435)

    c1 = axes[1, 0].bar(x14, cr14, width=0.62, color=cols14, edgecolor="white", linewidth=0.55)
    for i, (bar, v) in enumerate(zip(c1, cr14)):
        axes[1, 0].text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.14,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold" if i >= 4 else "normal",
            color=C_ZERO4 if (i >= 4 and v == 0) else INK,
        )
    axes[1, 0].set_ylabel("Mean Crashes / 12 Q")
    axes[1, 0].set_ylim(0, 4.9)
    axes[1, 0].set_xticks(x14)
    axes[1, 0].set_xticklabels([r[0] for r in m14], fontsize=7.5, rotation=28, ha="right")

    ma = [
        ("Def", a100["comparison"]["A100_Default"], C_DEFAULT),
        ("Rand+G", a100["comparison"]["A100_Random_Safe"], C_RAND),
        ("Stat-2", a100["comparison"]["A100_Static_Rules"], C_STATIC),
        ("TPE", a100["comparison"]["A100_Optuna_TPE"], C_TPE),
        ("TPE+G", a100["comparison"]["A100_Optuna_TPE_Safe"], C_TPEG),
        ("v4 M8", a100["comparison"]["Transfer_910C_v4_M8"], C_RSI),
        ("v4 Zero", a100["comparison"]["Transfer_910C_v4_ZeroLLM"], C_ZERO4),
    ]
    xa = np.arange(len(ma))
    tpa = [r[1]["mean_best_feasible_tput"] for r in ma]
    cra = [r[1]["mean_crashes"] for r in ma]
    colsa = [r[2] for r in ma]

    axes[0, 1].axvspan(4.5, 6.55, color="#EFF6FF", alpha=0.55, zorder=0)
    axes[1, 1].axvspan(4.5, 6.55, color="#EFF6FF", alpha=0.55, zorder=0)

    b2 = axes[0, 1].bar(xa, tpa, width=0.62, color=colsa, edgecolor="white", linewidth=0.55)
    for i, (bar, v) in enumerate(zip(b2, tpa)):
        if i in (1, 2):
            continue
        y_off = 24 if (i % 2 == 0) else 108
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, v + y_off, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3, color=INK)
    shared_50 = float(np.mean([tpa[1], tpa[2]]))
    axes[0, 1].text(1.5, shared_50 + 38, f"{shared_50:.1f}\n(1/2 SLO)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=MUTED, linespacing=1.08)
    axes[0, 1].set_ylabel("Expected Throughput (tok/s)")
    axes[0, 1].set_title("(b) 910C to A100 Transfer (W5)", loc="left", fontsize=8.5)
    axes[0, 1].set_ylim(0, 1280)

    c2 = axes[1, 1].bar(xa, cra, width=0.62, color=colsa, edgecolor="white", linewidth=0.55)
    for i, (bar, v) in enumerate(zip(c2, cra)):
        axes[1, 1].text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.12,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold" if i >= 5 else "normal",
            color=C_ZERO4 if (i >= 5 and v == 0) else INK,
        )
    axes[1, 1].set_ylabel("Mean Crashes / 12 Q")
    axes[1, 1].set_ylim(0, 3.8)
    axes[1, 1].set_xticks(xa)
    axes[1, 1].set_xticklabels([r[0] for r in ma], fontsize=7.5, rotation=28, ha="right")

    fig.tight_layout(pad=0.45, h_pad=0.75, w_pad=0.85)
    save_both(fig, "fig5_cross_model_and_hardware_transfer")


def plot_fig6_sealed_stress(w5: Dict[str, Any], w6: Dict[str, Any]) -> None:
    """Supplementary Figure: Held-out overload stress verification (3 repeats/finalist)."""
    methods = [
        ("Default", "Def", C_DEFAULT),
        ("Official_Optuna_TPE", "TPE", C_TPE),
        ("Official_Safe_TPE", "TPE+G", C_TPEG),
        ("CrossAbl_KBv4_Rankerv0_ExpOnly", "KB4/R0", C_KB4R0),
        ("FullRSI_v4_M8", "M8", C_RSI),
        ("FullRSI_v4_M100_Hybrid", "M100", C_RSI_DK),
        ("ZeroLLM_v4", "Zero v4", C_ZERO4),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(5.50, 5.65), sharex="col")
    for row in axes:
        for a in row:
            style_ax(a, ygrid=True)

    cols = [
        (0, w5, "(a) W5 Sealed (+10.00% QPS)", 1200.0, 152.0, (0, 250)),
        (1, w6, "(b) W6 Sealed (+10.07% QPS)", 600.0, 96.0, (0, 140)),
    ]
    x = np.arange(len(methods))
    for cidx, data, title, slo_ttft, slo_tpot, tpot_ylim in cols:
        sv = data["sealed_verification"]
        ttft_m, ttft_s, tpot_m, tpot_s, passes = [], [], [], [], []
        for k, _, _ in methods:
            raw = sv[k]["raw"]
            ttft_m.append(float(np.mean([r["p95_ttft_ms"] for r in raw])))
            ttft_s.append(float(np.std([r["p95_ttft_ms"] for r in raw], ddof=1)))
            tpot_m.append(float(np.mean([r["p95_tpot_ms"] for r in raw])))
            tpot_s.append(float(np.std([r["p95_tpot_ms"] for r in raw], ddof=1)))
            passes.append(int(sv[k]["slo_pass_count"]))

        ax_top = axes[0, cidx]
        b_top = ax_top.bar(
            x,
            ttft_m,
            yerr=ttft_s,
            capsize=2.4,
            error_kw=dict(ecolor=INK, lw=0.8),
            width=0.60,
            color=[m[2] for m in methods],
            edgecolor="white",
            linewidth=0.55,
        )
        ax_top.set_yscale("log")
        ax_top.axhline(slo_ttft, color=INK, linestyle="--", linewidth=1.05, label=f"TTFT SLO ({int(slo_ttft)} ms)")
        for i, bar in enumerate(b_top):
            lbl = f"{ttft_m[i]:.0f}"
            base_y = max(ttft_m[i] * 1.25, slo_ttft * 1.18) if (cidx == 0 and i in (1, 2, 3, 4)) else ttft_m[i] * 1.25
            if cidx == 0 and i in (2, 4, 6):
                base_y *= 1.55
            if cidx == 1 and i in (2, 4, 6):
                base_y *= 1.55
            ax_top.text(
                bar.get_x() + bar.get_width() / 2,
                base_y,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if i in (0, 4, 5) else "normal",
                color=INK,
            )
        ax_top.set_title(title, loc="left", fontsize=8.5)
        ax_top.set_ylim(100, 165000)
        if cidx == 0:
            ax_top.set_ylabel("Sealed P95 TTFT (ms, log)")
        ax_top.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=7.35)

        ax_bot = axes[1, cidx]
        b_bot = ax_bot.bar(
            x,
            tpot_m,
            yerr=tpot_s,
            capsize=2.4,
            error_kw=dict(ecolor=INK, lw=0.8),
            width=0.60,
            color=[m[2] for m in methods],
            edgecolor="white",
            linewidth=0.55,
        )
        ax_bot.axhline(slo_tpot, color=C_TPE, linestyle="--", linewidth=1.15, label=f"TPOT SLO ({int(slo_tpot)} ms)")
        for i, bar in enumerate(b_bot):
            mark = "✓" if passes[i] == 3 else "✗"
            col = C_PASS if passes[i] == 3 else C_FAIL
            y_off = tpot_ylim[1] * (0.03 if (i % 2 == 0) else 0.13)
            ax_bot.text(
                bar.get_x() + bar.get_width() / 2,
                tpot_m[i] + tpot_s[i] + y_off,
                f"{tpot_m[i]:.1f}\n{mark}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=col,
                linespacing=0.98,
            )
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([m[1] for m in methods], fontsize=7.5, rotation=28, ha="right")
        if cidx == 0:
            ax_bot.set_ylabel("Sealed P95 TPOT (ms)")
        ax_bot.set_ylim(*tpot_ylim)
        ax_bot.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=7.35)

    fig.tight_layout(pad=0.45, h_pad=0.85, w_pad=0.75)
    save_both(fig, "fig6_sealed_stress_verification")


def main() -> None:
    w5 = load_json("results/conf_w5/confirmatory_W5_confirmatory_summary.json")
    w6 = load_json("results/conf_w6_decode/confirmatory_W6_unseen_decode_summary.json")
    c14_base = load_json("results/conf_14b/baselines/ext1a_14b_baselines_summary.json")
    c14_rsi = load_json("results/conf_14b/rsi_adapt/ext1a_14b_rsi_adapt_summary.json")
    a100 = load_json("results/ext3_a100/a100_transfer_summary.json")

    plot_fig1_confirmatory_w5_w6(w5, w6)
    plot_fig2_convergence_and_ablation(w5, w6)
    plot_fig3_offline_ranker_audit(w5, w6, c14_base, a100)
    plot_fig4_hardware_physics_inversion()
    plot_fig5_cross_model_and_hardware(c14_base, c14_rsi, a100)
    plot_fig6_sealed_stress(w5, w6)
    print(f"Generated Best-Paper 1:1 5.50in vector PDFs in {PDF_DIR} and 300 DPI PNGs in {PNG_DIR}")


if __name__ == "__main__":
    main()
