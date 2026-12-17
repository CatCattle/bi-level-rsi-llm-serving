"""Full Experiment Runner for F9 Bi-Level RSI (supports both `--mode mock` and `--mode real` on 910C).

Usage (local mock dry-run, ~2 seconds):
    python3 scripts/run_experiment.py --mode mock --seeds 3 --budget 12

Usage (real 910C inside vllm-ascend container):
    python3 scripts/run_experiment.py --mode real --model-path /models/... --port 18006 --seeds 3 --budget 12
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from f9_rsi.baselines import (
    run_best_config_warm_start,
    run_default,
    run_random,
    run_tpe,
)
from f9_rsi.evaluator import BaseEvaluator, MockEvaluator, VLLMAscendEvaluator
from f9_rsi.inner_loop import run_evolutionary_search
from f9_rsi.llm_client import build_llm_client
from f9_rsi.metrics import evaluate_ranker_offline, summarize_trajectory
from f9_rsi.outer_rsi import evolve_outer_rsi, load_ranker_from_file
from f9_rsi.schema import EvalResult, canonical_config_hash
from f9_rsi.workloads import generate_all_workloads, load_workload


TRAIN_WORKLOADS = [
    "W1_short_bursty",
    "W2_long_rag_prefix",
    "W3_long_isolated",
    "W4_decode_heavy",
]
TARGET_WORKLOAD = "W5_mixed_target"


def _aggregate_seed_runs(runs: List[List[EvalResult]]) -> Dict[str, Any]:
    summaries = [summarize_trajectory(r) for r in runs]
    n = max(1, len(summaries))
    mean_tput = sum(s["best_feasible_tput"] for s in summaries) / n
    slo_steps = [s["first_slo_step"] for s in summaries if s["first_slo_step"] is not None]
    mean_slo_step = (sum(slo_steps) / len(slo_steps)) if slo_steps else None
    mean_crashes = sum(s["crashes"] for s in summaries) / n
    best_run = max(summaries, key=lambda s: s["best_fitness"])
    return {
        "seeds": len(runs),
        "mean_best_feasible_tput": round(mean_tput, 2),
        "mean_first_slo_step": round(mean_slo_step, 2) if mean_slo_step is not None else None,
        "slo_success_rate": round(len(slo_steps) / n, 3),
        "mean_crashes": round(mean_crashes, 2),
        "best_config": best_run["best_config"],
        "per_seed": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run F9 Bi-Level RSI Experiment Matrix.")
    parser.add_argument("--mode", choices=["mock", "real"], default="mock")
    parser.add_argument("--workloads-dir", type=str, default=str(ROOT / "data" / "workloads"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "mock_run"))
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--use-mock-llm", action="store_true", help="Force MockLLMClient even if OPENAI_API_KEY is set")
    # Real 910C evaluator args
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--port", type=int, default=18006)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists() and args.mode == "mock":
        shutil.rmtree(out_dir)
    artifacts_dir = out_dir / "rsi_generations"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Ensure workloads exist
    if not (Path(args.workloads_dir) / "dev" / "profiles.json").exists():
        generate_all_workloads(args.workloads_dir, base_seed=2026)

    profiles_by_wid: Dict[str, Dict[str, Any]] = {}
    for wid in TRAIN_WORKLOADS + [TARGET_WORKLOAD]:
        _, prof = load_workload(args.workloads_dir, wid, split="dev")
        profiles_by_wid[wid] = prof.to_dict()

    cache_path = str(out_dir / "eval_cache.jsonl")
    evaluator: BaseEvaluator
    if args.mode == "mock":
        evaluator = MockEvaluator(workloads_dir=args.workloads_dir, cache_path=cache_path, seed=2026)
    else:
        if not args.model_path:
            raise ValueError("--model-path is required in --mode real")
        evaluator = VLLMAscendEvaluator(
            model_path=args.model_path,
            workloads_dir=args.workloads_dir,
            port=args.port,
            served_model_name="qwen2.5-7b",
            cache_path=cache_path,
            log_dir=str(out_dir / "server_logs"),
            startup_timeout_s=210,
            warmup_requests=6,
            max_model_len=8192,
        )

    llm_client = build_llm_client(use_mock=(args.mode == "mock" or args.use_mock_llm))

    # Copy Gen-0 baseline into artifacts_dir
    v0_src = ROOT / "f9_rsi" / "rank_and_filter_v0.py"
    v0_dst = artifacts_dir / "rank_and_filter_v0.py"
    shutil.copyfile(v0_src, v0_dst)
    (artifacts_dir / "experience_kb_v0.json").write_text("[]", encoding="utf-8")

    # =========================================================================
    # PHASE 1: Outer-Loop RSI Evolution Sequence (W1 -> W2 -> W3 -> W4)
    # =========================================================================
    print("=== PHASE 1: Outer-Loop RSI Evolution (W1 -> W4) ===")
    current_rules: List[Dict[str, Any]] = []
    current_ranker_path = v0_dst
    all_train_history: List[EvalResult] = []
    prior_best_by_wid: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    evolution_records: List[Dict[str, Any]] = []

    for gen_idx, wid in enumerate(TRAIN_WORKLOADS, start=1):
        ranker_fn = load_ranker_from_file(current_ranker_path)
        traj = run_evolutionary_search(
            evaluator=evaluator,
            workload_id=wid,
            workload_profile=profiles_by_wid[wid],
            ranker_fn=ranker_fn,
            experience_rules=current_rules,
            llm_client=llm_client,
            budget=args.budget,
            seed=100 + gen_idx,
            split="dev",
        )
        all_train_history.extend(traj)
        summary = summarize_trajectory(traj)
        if summary["best_config"] is not None:
            prior_best_by_wid[wid] = (profiles_by_wid[wid], summary["best_config"])

        ev_rec = evolve_outer_rsi(
            generation=gen_idx,
            workload_profile=profiles_by_wid[wid],
            latest_trajectory=traj,
            all_history=all_train_history,
            profiles_by_wid=profiles_by_wid,
            current_rules=current_rules,
            current_ranker_path=current_ranker_path,
            artifacts_dir=artifacts_dir,
            llm_client=llm_client,
        )
        evolution_records.append(ev_rec)
        current_ranker_path = Path(ev_rec["ranker_path"])
        current_rules = json.loads(Path(ev_rec["kb_path"]).read_text(encoding="utf-8"))
        print(
            f"  Gen v{gen_idx} after {wid:18s} | accepted={ev_rec['accepted']} | "
            f"train_tau: {ev_rec['old_metrics']['mean_kendall_tau']:+.3f} -> {ev_rec['new_metrics']['mean_kendall_tau']:+.3f} | "
            f"crash_recall={ev_rec['new_metrics']['crash_filter_recall']:.2f} | rules={ev_rec['num_rules']}"
        )

    # =========================================================================
    # PHASE 2: Fair Comparison & Ablation on Held-Out Target Workload W5
    # =========================================================================
    print(f"\n=== PHASE 2: Fair Comparison on {TARGET_WORKLOAD} (budget={args.budget}, seeds={args.seeds}) ===")
    target_prof = profiles_by_wid[TARGET_WORKLOAD]
    method_runs: Dict[str, List[List[EvalResult]]] = {}

    method_runs["Default"] = [run_default(evaluator, TARGET_WORKLOAD, split="dev")]
    method_runs["Random"] = [
        run_random(evaluator, TARGET_WORKLOAD, budget=args.budget, seed=s) for s in range(args.seeds)
    ]
    method_runs["Optuna_TPE"] = [
        run_tpe(evaluator, TARGET_WORKLOAD, budget=args.budget, seed=s) for s in range(args.seeds)
    ]
    method_runs["WarmStart_BestCfg"] = [
        run_best_config_warm_start(
            evaluator, TARGET_WORKLOAD, target_prof, prior_best_by_wid, budget=args.budget, seed=s
        )
        for s in range(args.seeds)
    ]

    for gen in (0, 1, 2, 4):
        r_fn = load_ranker_from_file(artifacts_dir / f"rank_and_filter_v{gen}.py")
        kb = json.loads((artifacts_dir / f"experience_kb_v{gen}.json").read_text(encoding="utf-8"))
        label = "Ours_v0_ColdEvo" if gen == 0 else f"Ours_v{gen}"
        method_runs[label] = [
            run_evolutionary_search(
                evaluator=evaluator,
                workload_id=TARGET_WORKLOAD,
                workload_profile=target_prof,
                ranker_fn=r_fn,
                experience_rules=kb,
                llm_client=llm_client,
                budget=args.budget,
                seed=s,
                split="dev",
                use_experience_in_prompt=(gen > 0),
            )
            for s in range(args.seeds)
        ]

    # Key Ablation: v4 Experience KB in Prompt + Gen-0 blank ranker (no self-evolved code!)
    v0_fn = load_ranker_from_file(artifacts_dir / "rank_and_filter_v0.py")
    v4_kb = json.loads((artifacts_dir / "experience_kb_v4.json").read_text(encoding="utf-8"))
    method_runs["Ablation_ExpOnly"] = [
        run_evolutionary_search(
            evaluator=evaluator,
            workload_id=TARGET_WORKLOAD,
            workload_profile=target_prof,
            ranker_fn=v0_fn,
            experience_rules=v4_kb,
            llm_client=llm_client,
            budget=args.budget,
            seed=s,
            split="dev",
            use_experience_in_prompt=True,
        )
        for s in range(args.seeds)
    ]

    method_summaries: Dict[str, Any] = {}
    print(f"  {'Method':20s} | {'Feasible Tput':>13s} | {'1st SLO Step':>12s} | {'SLO Rate':>8s} | {'Crashes':>7s}")
    print("  " + "-" * 72)
    for m_name, runs in method_runs.items():
        agg = _aggregate_seed_runs(runs)
        method_summaries[m_name] = agg
        step_str = f"{agg['mean_first_slo_step']:.2f}" if agg["mean_first_slo_step"] is not None else "N/A"
        print(
            f"  {m_name:20s} | {agg['mean_best_feasible_tput']:13.2f} | {step_str:>12s} | "
            f"{agg['slo_success_rate']*100:7.1f}% | {agg['mean_crashes']:7.2f}"
        )

    # =========================================================================
    # PHASE 3: Zero-Cost Offline Ranker Self-Evolution Audit on Pooled W5 Data
    # =========================================================================
    print(f"\n=== PHASE 3: Offline Ranker Self-Evolution on Held-Out {TARGET_WORKLOAD} Pool ===")
    w5_pool_map: Dict[str, EvalResult] = {}
    for runs in method_runs.values():
        for run in runs:
            for rec in run:
                w5_pool_map[rec.config_hash] = rec
    w5_pool = list(w5_pool_map.values())

    offline_ranker_progression: Dict[str, Dict[str, float]] = {}
    for gen in range(0, 5):
        r_fn = load_ranker_from_file(artifacts_dir / f"rank_and_filter_v{gen}.py")
        m = evaluate_ranker_offline(r_fn, w5_pool, {TARGET_WORKLOAD: target_prof})
        offline_ranker_progression[f"v{gen}"] = m
        print(
            f"  rank_and_filter_v{gen}.py | Kendall_tau={m['mean_kendall_tau']:+.4f} | "
            f"Crash_Recall={m['crash_filter_recall']:.2f} | Top1_Feasible={m['top1_feasible_rate']:.2f} "
            f"(pool={int(m['num_records'])} unique configs)"
        )

    # =========================================================================
    # PHASE 4: Sealed Held-Out Verification (Fresh Run, bypass_cache=True)
    # =========================================================================
    print(f"\n=== PHASE 4: Sealed Held-Out Verification on {TARGET_WORKLOAD} (sealed split) ===")
    sealed_results: Dict[str, Dict[str, Any]] = {}
    for m_name in ("Default", "Random", "Optuna_TPE", "WarmStart_BestCfg", "Ours_v0_ColdEvo", "Ablation_ExpOnly", "Ours_v4"):
        best_cfg = method_summaries[m_name]["best_config"]
        if best_cfg is None:
            continue
        s_res = evaluator.evaluate(best_cfg, TARGET_WORKLOAD, split="sealed", bypass_cache=True)
        sealed_results[m_name] = s_res.to_dict()
        print(
            f"  {m_name:20s} | sealed_status={s_res.status:9s} | slo_met={str(s_res.slo_met):5s} | "
            f"tput={s_res.throughput_tok_s:7.1f} | p95_ttft={s_res.p95_ttft_ms:6.1f}ms | p95_tpot={s_res.p95_tpot_ms:5.1f}ms"
        )

    report = {
        "mode": args.mode,
        "budget": args.budget,
        "seeds": args.seeds,
        "evolution_records": evolution_records,
        "target_comparison": method_summaries,
        "offline_ranker_progression": offline_ranker_progression,
        "sealed_verification": sealed_results,
    }
    report_path = out_dir / "summary_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull report saved to: {report_path}")


if __name__ == "__main__":
    main()
