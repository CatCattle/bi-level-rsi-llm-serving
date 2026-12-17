"""Generate publication-grade figures (Fig 1..4) and Markdown summary table from summary_report.json.

Usage:
    uv run python scripts/plot_results.py --report results/mock_run/summary_report.json --out-dir results/mock_run/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9.2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    }
)

COLORS = {
    "Default": "#6B7280",
    "Random": "#9CA3AF",
    "Optuna_TPE": "#2563EB",
    "WarmStart_BestCfg": "#D97706",
    "Ours_v0_ColdEvo": "#7C3AED",
    "Ablation_ExpOnly": "#DB2777",
    "Ours_v4": "#059669",
}

LABELS = {
    "Default": "vLLM Default",
    "Random": "Random Search",
    "Optuna_TPE": "Optuna (TPE)",
    "WarmStart_BestCfg": "Best-Config Warm Start",
    "Ours_v0_ColdEvo": "Cold-Start Evo (v0)",
    "Ablation_ExpOnly": "Ablation: Exp-Only (v0 ranker)",
    "Ours_v4": "Ours: Full Bi-Level RSI (v4)",
}


def plot_fig1_convergence(report: Dict[str, Any], out_dir: Path) -> None:
    comp = report["target_comparison"]
    budget = int(report["budget"])
    xs = np.arange(1, budget + 1)

    fig, ax = plt.subplots(figsize=(7.6, 4.6))

    # Default horizontal baseline
    if "Default" in comp:
        def_val = comp["Default"]["mean_best_feasible_tput"]
        ax.axhline(
            def_val,
            color=COLORS["Default"],
            linestyle="--",
            linewidth=1.5,
            label=f"{LABELS['Default']} ({def_val:.0f} tok/s)",
        )

    order = ["Random", "Optuna_TPE", "WarmStart_BestCfg", "Ours_v0_ColdEvo", "Ablation_ExpOnly", "Ours_v4"]
    for method in order:
        if method not in comp:
            continue
        curves = [s["curve_best_feasible_tput"] for s in comp[method]["per_seed"]]
        arr = np.array(curves, dtype=float)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        lw = 2.6 if method == "Ours_v4" else 1.8
        marker = "o" if method == "Ours_v4" else None
        ax.plot(xs, mean, label=LABELS[method], color=COLORS[method], linewidth=lw, marker=marker, markersize=4.5)
        if arr.shape[0] > 1:
            ax.fill_between(xs, np.maximum(0.0, mean - std), mean + std, color=COLORS[method], alpha=0.12)

    ax.set_xlabel("Real Evaluation Budget (Number of Benchmark Runs)")
    ax.set_ylabel("Best SLO-Compliant Throughput (tokens/s)")
    ax.set_title("Fig 1. Search Convergence on Held-Out Target Workload (W5)")
    ax.set_xticks(xs)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_convergence.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_outer_rsi_transfer(report: Dict[str, Any], out_dir: Path) -> None:
    comp = report["target_comparison"]
    gens = [("Ours_v0_ColdEvo", 0), ("Ours_v1", 1), ("Ours_v2", 2), ("Ours_v4", 4)]
    ks, tputs, tput_stds, steps, crashes = [], [], [], [], []

    for key, k in gens:
        if key not in comp:
            continue
        ks.append(k)
        vals = [s["best_feasible_tput"] for s in comp[key]["per_seed"]]
        tputs.append(float(np.mean(vals)))
        tput_stds.append(float(np.std(vals)))
        steps.append(comp[key]["mean_first_slo_step"] or float(report["budget"]))
        crashes.append(float(comp[key]["mean_crashes"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Left: Feasible Throughput vs k prior workloads
    ax1.errorbar(ks, tputs, yerr=tput_stds, color="#059669", marker="o", linewidth=2.3, capsize=4, label="Ours (Bi-Level RSI)")
    if "Optuna_TPE" in comp:
        ax1.axhline(comp["Optuna_TPE"]["mean_best_feasible_tput"], color=COLORS["Optuna_TPE"], linestyle="--", linewidth=1.4, label="Optuna (TPE)")
    if "Ablation_ExpOnly" in comp:
        ax1.axhline(comp["Ablation_ExpOnly"]["mean_best_feasible_tput"], color=COLORS["Ablation_ExpOnly"], linestyle=":", linewidth=1.6, label="Ablation: Exp-Only")
    ax1.set_xticks(ks)
    ax1.set_xlabel("Prior Workloads Experienced (k)")
    ax1.set_ylabel("Best SLO-Compliant Throughput (tokens/s)")
    ax1.set_title("(a) Target Throughput vs. Prior Experience")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Right: Steps to first SLO & Crashes
    x_pos = np.arange(len(ks))
    width = 0.36
    b1 = ax2.bar(x_pos - width / 2, steps, width, color="#2563EB", alpha=0.85, label="Steps to 1st SLO")
    b2 = ax2.bar(x_pos + width / 2, crashes, width, color="#DC2626", alpha=0.85, label="Mean Crashes / Run")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"k={k} (v{k})" for k in ks])
    ax2.set_xlabel("RSI Generation")
    ax2.set_ylabel("Count (Lower is Better)")
    ax2.set_title("(b) Search Efficiency & Crash Avoidance")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.suptitle("Fig 2. Outer-Loop Cross-Workload Self-Evolution on W5", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_outer_rsi_transfer.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_ranker_evolution(report: Dict[str, Any], out_dir: Path) -> None:
    prog = report["offline_ranker_progression"]
    ev_recs = {f"v{r['generation']}": r for r in report.get("evolution_records", [])}

    gens = sorted(prog.keys(), key=lambda g: int(g[1:]))
    xs = np.arange(len(gens))
    taus = [prog[g]["mean_kendall_tau"] for g in gens]
    recalls = [prog[g]["crash_filter_recall"] for g in gens]

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.plot(xs, taus, color="#059669", marker="o", linewidth=2.4, markersize=7, label="Kendall's τ-b (Ranking Accuracy)")
    ax.plot(xs, recalls, color="#2563EB", marker="s", linestyle="--", linewidth=1.8, markersize=6, label="Crash / OOM Filter Recall")

    for i, g in enumerate(gens):
        status_tag = "Init" if g == "v0" else ("Promoted" if ev_recs.get(g, {}).get("accepted") else "Held (Gate)")
        ax.annotate(
            f"{taus[i]:+.2f}\n({status_tag})",
            xy=(xs[i], taus[i]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            color="#065F46" if status_tag == "Promoted" else "#4B5563",
        )

    ax.set_xticks(xs)
    ax.set_xticklabels([f"rank_and_filter_{g}.py" for g in gens], rotation=12)
    ax.set_ylim(-0.08, 1.18)
    ax.set_ylabel("Offline Score on Held-Out W5 Config Pool")
    ax.set_title("Fig 3. Code-Level Self-Evolution of `rank_and_filter.py` (Offline Audit)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_ranker_evolution.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_sealed_verification(report: Dict[str, Any], out_dir: Path) -> None:
    comp = report["target_comparison"]
    sealed = report["sealed_verification"]
    methods = [m for m in ("Default", "Random", "Optuna_TPE", "WarmStart_BestCfg", "Ours_v0_ColdEvo", "Ablation_ExpOnly", "Ours_v4") if m in sealed]

    dev_vals = [comp[m]["mean_best_feasible_tput"] for m in methods]
    sealed_vals = [sealed[m]["throughput_tok_s"] for m in methods]
    sealed_ok = [bool(sealed[m]["slo_met"]) for m in methods]

    x = np.arange(len(methods))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 4.6))

    ax.bar(x - width / 2, dev_vals, width, color="#93C5FD", edgecolor="#1D4ED8", label="Dev Best Feasible Throughput")
    s_colors = ["#10B981" if ok else "#EF4444" for ok in sealed_ok]
    bars_s = ax.bar(x + width / 2, sealed_vals, width, color=s_colors, edgecolor="#111827", alpha=0.9, label="Sealed Verification (Green=SLO Pass, Red=Fail)")

    for bar, ok in zip(bars_s, sealed_ok):
        h = bar.get_height()
        badge = "PASS" if ok else "SLO FAIL"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(sealed_vals) * 0.02,
            f"{h:.0f}\n{badge}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#065F46" if ok else "#B91C1C",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m].replace("Ours: Full Bi-Level RSI (v4)", "Ours (v4)").replace("Ablation: Exp-Only (v0 ranker)", "Exp-Only") for m in methods], rotation=15)
    ax.set_ylabel("Throughput (tokens/s)")
    ax.set_ylim(0, max(dev_vals + sealed_vals) * 1.18)
    ax.set_title("Fig 4. Dev vs. Sealed Held-Out Verification on W5 (+8% QPS Stress)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_sealed_verification.png", bbox_inches="tight")
    plt.close(fig)


def write_summary_table(report: Dict[str, Any], out_dir: Path) -> None:
    comp = report["target_comparison"]
    sealed = report["sealed_verification"]
    lines = [
        "# Table 1. Main Comparison & Sealed Verification on W5 (Budget = 12)\n",
        "| Method | Dev Feasible Tput (tok/s) | 1st SLO Step | Dev Crashes | Sealed Tput (tok/s) | Sealed P95 TTFT (ms) | Sealed P95 TPOT (ms) | Sealed SLO |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for m in ("Default", "Random", "Optuna_TPE", "WarmStart_BestCfg", "Ours_v0_ColdEvo", "Ablation_ExpOnly", "Ours_v4"):
        if m not in comp or m not in sealed:
            continue
        c = comp[m]
        s = sealed[m]
        step_str = f"{c['mean_first_slo_step']:.2f}" if c["mean_first_slo_step"] is not None else "N/A"
        slo_str = "PASS" if s["slo_met"] else "FAIL"
        lines.append(
            f"| {LABELS[m]} | {c['mean_best_feasible_tput']:.1f} | {step_str} | {c['mean_crashes']:.2f} | "
            f"{s['throughput_tok_s']:.1f} | {s['p95_ttft_ms']:.1f} | {s['p95_tpot_ms']:.1f} | **{slo_str}** |"
        )
    (out_dir / "table1_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot F9 Bi-Level RSI experiment figures.")
    parser.add_argument("--report", type=str, default="results/mock_run/summary_report.json")
    parser.add_argument("--out-dir", type=str, default="results/mock_run/figures")
    args = parser.parse_args()

    report_path = Path(args.report)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    plot_fig1_convergence(report, out_dir)
    plot_fig2_outer_rsi_transfer(report, out_dir)
    plot_fig3_ranker_evolution(report, out_dir)
    plot_fig4_sealed_verification(report, out_dir)
    write_summary_table(report, out_dir)
    print(f"Generated 4 figures + table1_summary.md in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
