"""Generate ultra-clean, plain-English 300 DPI unified poster figures combining:
  - Testbed A: Huawei Ascend 910C (7B & 14B) + NVIDIA A100-40GB (7B) [960 runs]
  - Testbed B: NVIDIA Tesla T4 (15GB, 3B, Speculative + Margin-Aware) [478 runs]

Designed for 15-second poster legibility from 2 meters away: zero cryptic jargon.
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
OUT_DIR = ROOT / "results" / "poster_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INK = "#0F172A"
MUTED = "#475569"
SPINE = "#334155"
GRID = "#E2E8F0"

C_BLUE = "#1D4ED8"
C_NAVY = "#1E3A8A"
C_TEAL = "#0F766E"
C_ORANGE = "#D95F02"
C_AMBER = "#F59E0B"
C_CRIMSON = "#B91C1C"
C_SLATE = "#94A3B8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlepad": 7.0,
    "axes.labelsize": 9.8,
    "axes.labelcolor": INK,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.95,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "xtick.color": SPINE,
    "ytick.color": SPINE,
    "legend.fontsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.dpi": 300,
})


def style_ax(ax: plt.Axes, ygrid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linestyle="-", linewidth=0.75, alpha=0.95)
    else:
        ax.yaxis.grid(False)
    ax.xaxis.grid(False)


def load_json(rel: str) -> Dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def load_jsonl(rel: str) -> List[Dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in (ROOT / rel).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def make_poster_main_results(w6: Dict[str, Any]) -> None:
    """2-panel headline results across BOTH testbeds:
    (a) Testbed A (Ascend 910C Decode): Pure Code-Rewrite Gain (+52.7 tok/s, 0 LLM)
    (b) Testbed B (Tesla T4 Decode): 36-Trial Exploration Safety (0% vs 100% Feasible)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.50, 3.45), gridspec_kw={"width_ratios": [1.0, 1.24]})
    style_ax(ax1, ygrid=True)
    style_ax(ax2, ygrid=False)

    # Panel (a): Testbed A Pure Code Upgrade
    comp6 = w6["comparison"]
    items = [
        ("Optuna\nTPE", comp6["Official_Optuna_TPE"]["expected_feasible_tput"], C_ORANGE),
        ("Early\n(0 LLM)", comp6["ZeroLLM_v2"]["expected_feasible_tput"], C_SLATE),
        ("Evolved\n(0 LLM)", comp6["ZeroLLM_v4"]["expected_feasible_tput"], C_TEAL),
        ("Bi-Level\nRSI", comp6["FullRSI_v4_M100_Hybrid"]["expected_feasible_tput"], C_BLUE),
    ]
    x = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    bars = ax1.bar(x, vals, width=0.56, color=cols, edgecolor="white", linewidth=0.65, zorder=3)
    for i, (bar, v) in enumerate(zip(bars, vals)):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 22, f"{v:.0f}", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold" if i >= 2 else "normal", color=cols[i] if i >= 2 else INK)

    gain = vals[2] - vals[1]
    ax1.annotate(
        f"+{gain:.1f} tok/s\npure code gain",
        xy=(2.0, vals[2] + 92),
        xytext=(1.02, 1145),
        arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.20", color=C_TEAL, lw=1.35, connectionstyle="arc3,rad=-0.16"),
        fontsize=8.5,
        fontweight="bold",
        color=C_TEAL,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.26", fc="#F0FDFA", ec="#5EEAD4", lw=0.9),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([it[0] for it in items], fontsize=8.4)
    ax1.set_ylabel("Expected Speed (tok/s)")
    ax1.set_title("(a) Ascend 910C: Pure Code Gain", loc="left", fontsize=10.0)
    ax1.set_ylim(0, 1360)

    # Panel (b): Testbed B T4 W6 Exploration Safety (36 logical runs per method)
    methods = ["Optuna\nTPE", "TPE +\nGuard", "Margin\nRSI", "Bi-Level\nRSI", "Evolved\n(0 LLM)"]
    feas = np.array([0, 5, 29, 33, 36]) / 36.0 * 100.0
    viol = np.array([5, 16, 7, 0, 0]) / 36.0 * 100.0
    crash = np.array([31, 15, 0, 3, 0]) / 36.0 * 100.0
    y = np.arange(len(methods))

    ax2.barh(y, feas, height=0.60, color=C_TEAL, edgecolor="white", lw=0.6, label="SLO Met")
    ax2.barh(y, viol, left=feas, height=0.60, color=C_AMBER, edgecolor="white", lw=0.6, label="SLO Miss")
    ax2.barh(y, crash, left=feas + viol, height=0.60, color=C_CRIMSON, edgecolor="white", lw=0.6, label="Crash / OOM")

    for i in range(len(methods)):
        if feas[i] >= 13:
            ax2.text(feas[i] / 2, i, f"{feas[i]:.0f}%", ha="center", va="center", fontsize=8.6, fontweight="bold", color="white")
        else:
            ax2.text(2.0, i, "0%", ha="left", va="center", fontsize=8.4, fontweight="bold", color=INK)
        if crash[i] >= 35:
            ax2.text(feas[i] + viol[i] + crash[i] / 2, i, f"{crash[i]:.0f}% crash", ha="center", va="center",
                     fontsize=8.3, fontweight="bold", color="white")

    ax2.set_yticks(y)
    ax2.set_yticklabels(methods, fontsize=8.5)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of 36 Hardware Trials (%)")
    ax2.set_title("(b) Tesla T4: Zero-Crash Safety (Decode)", loc="left", fontsize=10.0)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, -0.34), ncol=3, frameon=False, fontsize=8.1, columnspacing=1.0)

    fig.tight_layout(pad=0.40, w_pad=1.1)
    fig.savefig(OUT_DIR / "poster_unified_main.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_poster_polarity() -> None:
    """2-panel Dual Polarity Reversal figure optimized for poster legibility:
    (a) Hardware Reversal: Ascend 910C vs NVIDIA A100 (64 Shared Runs)
    (b) Traffic Reversal: Speculative Decoding on Tesla T4 (3x3 Controlled Sweep)
    """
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

    fig = plt.figure(figsize=(7.50, 3.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.34, left=0.07, right=0.98, top=0.88, bottom=0.19)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    style_ax(ax1, ygrid=True)
    labels = ["Mem Cap\n0.75→0.82", "Mem Cap\n0.75→0.88", "Graph→\nEager Mode"]
    med_910 = [float(np.median(g82_910)), float(np.median(g88_910)), float(np.median(eag_910))]
    med_a100 = [float(np.median(g82_a100)), float(np.median(g88_a100)), float(np.median(eag_a100))]
    iqr_910 = [float(np.percentile(a, 75) - np.percentile(a, 25)) / 2.0 for a in (g82_910, g88_910, eag_910)]
    iqr_a100 = [float(np.percentile(a, 75) - np.percentile(a, 25)) / 2.0 for a in (g82_a100, g88_a100, eag_a100)]

    ax1.axvspan(-0.52, 1.5, color="#EFF6FF", alpha=0.50, zorder=0)
    ax1.axvspan(1.5, 2.52, color="#FFF7ED", alpha=0.55, zorder=0)
    ax1.axvline(1.5, color="#CBD5E1", linestyle="--", lw=0.9, zorder=1)

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, med_910, yerr=iqr_910, capsize=2.8, error_kw=dict(ecolor=INK, lw=0.9),
                 width=w, color=C_BLUE, edgecolor="white", lw=0.6, label="Ascend 910C (56–85% OOM)", zorder=3)
    b2 = ax1.bar(x + w / 2, med_a100, yerr=iqr_a100, capsize=2.8, error_kw=dict(ecolor=INK, lw=0.9),
                 width=w, color=C_ORANGE, edgecolor="white", lw=0.6, label="NVIDIA A100 (100% eager fail)", zorder=3)
    ax1.axhline(0.0, color=SPINE, lw=0.95, zorder=2)

    for idx, (bar, err) in enumerate(zip(b1, iqr_910)):
        v = med_910[idx]
        lbl = f"+{v:.1f}" if v >= 0 else f"\u2212{abs(v):.1f}"
        ax1.text(bar.get_x() + bar.get_width() / 2, (v + err + 1.4) if v >= 0 else (v - err - 1.6),
                 lbl, ha="center", va="bottom" if v >= 0 else "top", fontsize=8.6, fontweight="bold", color=C_NAVY)
    for idx, (bar, err) in enumerate(zip(b2, iqr_a100)):
        v = med_a100[idx]
        lbl = "0.0" if abs(v) < 0.05 else (f"+{v:.1f}" if v >= 0 else f"\u2212{abs(v):.1f}")
        ax1.text(bar.get_x() + bar.get_width() / 2, (v + err + 1.4) if v >= 0 else (v - err - 1.6),
                 lbl, ha="center", va="bottom" if v >= 0 else "top", fontsize=8.6, fontweight="bold", color="#9A3412")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Token Delay Change (ms)")
    ax1.set_title("(a) Hardware Reversal (64 Shared)", loc="left", fontsize=9.8)
    ax1.set_ylim(-8.5, 45.0)
    ax1.set_xlim(-0.52, 2.52)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)

    # Panel (b): Traffic Reversal Heatmap (T4 Speculative)
    tpot_mat = np.array([
        [74.5, 69.0, 74.8],
        [71.8, 71.7, 69.1],
        [67.7, 26.5, 19.4],
    ])
    acc_txt = [
        ["base", "0.8% acc\n1.08×", "0.4% acc\n1.00×"],
        ["base", "18.6% acc\n1.00×", "13.9% acc\n1.04×"],
        ["base", "70.6% acc\n2.55×", "71.3% acc\n3.49×"],
    ]
    im = ax2.imshow(tpot_mat, cmap="RdYlGn_r", vmin=16, vmax=80, aspect="auto")
    for r in range(3):
        for c in range(3):
            v = tpot_mat[r, c]
            tc = "white" if (v < 30 or v > 69) else INK
            ax2.text(c, r - 0.14, f"{v:.1f}ms", ha="center", va="center", fontsize=8.8, fontweight="bold", color=tc)
            ax2.text(c, r + 0.22, acc_txt[r][c], ha="center", va="center", fontsize=7.4,
                     fontweight="bold" if (r == 2 and c == 2) else "normal", color=tc, linespacing=1.06)

    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["Off", "3-gram", "5-gram"], fontsize=8.6)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["0% Copy", "45% Copy", "100% Copy"], fontsize=8.4)
    ax2.set_xlabel("Speculative Decoding (Tesla T4)")
    ax2.set_title("(b) Traffic Reversal (3.49× Swing)", loc="left", fontsize=9.8)
    for sp in ax2.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E1")
        sp.set_linewidth(0.8)

    fig.savefig(OUT_DIR / "poster_unified_polarity.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_poster_margin_fix() -> None:
    """Clean single-focus poster chart for Card 06:
    Blind 90-second SLO verification across 3 brand-new W5 traces (T4).
    """
    fig, ax = plt.subplots(figsize=(3.95, 3.65))
    style_ax(ax, ygrid=True)

    methods = ["Bi-Level\nRSI", "Post-Hoc\nMargin", "Margin-Aware\nRSI (Ours)"]
    joint_pass = [33.3, 33.3, 77.8]
    tpot_pass = [33.3, 33.3, 100.0]
    tpot_vals = [161.1, 161.6, 100.8]
    tpot_sds = [42.3, 42.5, 7.9]

    x = np.arange(len(methods))
    w = 0.34
    b1 = ax.bar(x - w / 2, joint_pass, width=w, color=C_TEAL, edgecolor="white", lw=0.6, label="Joint SLO Pass (%)", zorder=3)
    b2 = ax.bar(x + w / 2, tpot_pass, width=w, color="#3B82F6", edgecolor="white", lw=0.6, label="Token-Delay Pass (%)", zorder=3)

    for bar, v in zip(b1, joint_pass):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold" if v > 50 else "normal", color=C_TEAL)
    for bar, v in zip(b2, tpot_pass):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold" if v > 50 else "normal", color=C_NAVY)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_color(C_CRIMSON)
    ax_r.errorbar(x, tpot_vals, yerr=tpot_sds, color=C_CRIMSON, marker="D", markersize=5.2, lw=1.6, capsize=3.2,
                  label="Per-Token Delay (ms)", zorder=5)
    ax_r.axhline(122.0, color=C_CRIMSON, linestyle=":", lw=1.1, zorder=2)
    ax_r.set_ylabel("Per-Token Delay (ms)", color=C_CRIMSON, fontsize=9.0)
    ax_r.tick_params(axis="y", colors=C_CRIMSON, labelsize=8.4)
    ax_r.set_ylim(55, 228)

    ax_r.annotate(
        "100.8±7.9ms\n−60.3ms · 5.4× SD↓",
        xy=(1.98, 100.8),
        xytext=(1.18, 76.0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.18", color=C_CRIMSON, lw=1.15, connectionstyle="arc3,rad=0.15"),
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=C_CRIMSON,
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#FECACA", lw=0.8),
        zorder=6,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.5)
    ax.set_ylabel("Blind 90s Pass Rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title("Blind 90s Compliance (3 New Traces)", loc="left", fontsize=9.8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)

    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_DIR / "poster_unified_margin.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    w6 = load_json("results/conf_w6_decode/confirmatory_W6_unseen_decode_summary.json")
    make_poster_main_results(w6)
    make_poster_polarity()
    make_poster_margin_fix()
    print(f"Generated unified plain-English poster assets in {OUT_DIR}")


if __name__ == "__main__":
    main()
