"""Extension 1A (Cards C & D - Phy-ID 12 & 14, Qwen2.5-14B-Instruct):
Cross-Model-Scale Transfer (7B v4 -> 14B Direct Transfer & 1-Step Outer RSI Adaptation v4 -> v5_14B).

Roles:
  --role baselines : Card C (Phy-ID 12) -> Default, Random, Optuna_TPE, Transfer_7B_v4_ZeroLLM on W5_14b_mixed
  --role rsi_adapt : Card D (Phy-ID 14) -> Transfer_7B_v4_M100 on W5_14b_mixed, then adapt v4->v5_14B on W4_14b_decode,
                     then evaluate Adapted_v5_14B_M100 & Adapted_v5_14B_ZeroLLM on W5_14b_mixed (+ sealed).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from f9_rsi.baselines import run_default, run_random, run_tpe
from f9_rsi.evaluator import MockEvaluator, VLLMAscendEvaluator
from f9_rsi.inner_loop import run_evolutionary_search, run_zero_llm_code_search
from f9_rsi.llm_client import build_llm_client
from f9_rsi.metrics import evaluate_ranker_offline, summarize_trajectory
from f9_rsi.outer_rsi import evolve_outer_rsi, load_ranker_from_file
from f9_rsi.schema import EvalResult
from f9_rsi.workloads import load_workload


def _agg(runs: List[List[EvalResult]]) -> Dict[str, Any]:
    sums = [summarize_trajectory(r) for r in runs]
    n = max(1, len(sums))
    steps = [s["first_slo_step"] for s in sums if s["first_slo_step"] is not None]
    best_run = max(sums, key=lambda s: s["best_fitness"])
    return {
        "seeds": len(runs),
        "mean_best_feasible_tput": round(sum(s["best_feasible_tput"] for s in sums) / n, 2),
        "mean_first_slo_step": round(sum(steps) / len(steps), 2) if steps else None,
        "slo_success_rate": round(len(steps) / n, 3),
        "mean_crashes": round(sum(s["crashes"] for s in sums) / n, 2),
        "best_config": best_run["best_config"],
        "per_seed": sums,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["baselines", "rsi_adapt"], required=True)
    parser.add_argument("--mode", choices=["mock", "real"], default="real")
    parser.add_argument("--model-path", type=str, default="/models/Qwen2.5-14B-Instruct")
    parser.add_argument("--workloads-dir", type=str, default="data/workloads")
    parser.add_argument("--rsi-dir", type=str, default="results/real_910c_v3/rsi_generations")
    parser.add_argument("--out-dir", type=str, default="results/ext1a_14b")
    parser.add_argument("--port", type=int, default=18012)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) / args.role
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = str(out_dir / "eval_cache.jsonl")

    if args.mode == "mock":
        ev = MockEvaluator(args.workloads_dir, cache_path=cache_path, seed=2026)
        llm = build_llm_client(use_mock=True)
    else:
        ev = VLLMAscendEvaluator(
            model_path=args.model_path,
            workloads_dir=args.workloads_dir,
            port=args.port,
            served_model_name="qwen2.5-14b",
            cache_path=cache_path,
            log_dir=str(out_dir / "server_logs"),
            startup_timeout_s=240,
            warmup_requests=5,
            max_model_len=8192,
        )
        llm = build_llm_client(use_mock=False)

    target_wid = "W5_14b_mixed"
    adapt_wid = "W4_14b_decode"
    _, target_prof = load_workload(args.workloads_dir, target_wid, split="dev")
    _, adapt_prof = load_workload(args.workloads_dir, adapt_wid, split="dev")
    target_d = target_prof.to_dict()
    adapt_d = adapt_prof.to_dict()

    rsi_dir = Path(args.rsi_dir)
    v4_path = rsi_dir / "rank_and_filter_v4.py"
    v4_fn = load_ranker_from_file(v4_path)
    v4_kb = json.loads((rsi_dir / "experience_kb_v4.json").read_text(encoding="utf-8"))

    runs_map: Dict[str, List[List[EvalResult]]] = {}
    adapt_record = None

    if args.role == "baselines":
        print("=== EXTENSION 1A [Card C - 14B Official Baselines + Direct ZeroLLM Transfer] ===", flush=True)
        runs_map["14B_Default"] = [run_default(ev, target_wid, split="dev")]
        runs_map["14B_Random_Safe"] = [run_random(ev, target_wid, budget=args.budget, seed=s, static_safe=True) for s in range(args.seeds)]
        runs_map["14B_Official_Optuna_TPE"] = [run_tpe(ev, target_wid, budget=args.budget, seed=s, require_optuna=True, static_safe=False) for s in range(args.seeds)]
        runs_map["14B_Official_Safe_TPE"] = [run_tpe(ev, target_wid, budget=args.budget, seed=s, require_optuna=True, static_safe=True) for s in range(args.seeds)]
        runs_map["14B_Transfer7B_v4_ZeroLLM"] = [
            run_zero_llm_code_search(ev, target_wid, target_d, v4_fn, budget=args.budget, seed=s)
            for s in range(args.seeds)
        ]
    else:
        print("=== EXTENSION 1A [Card D - 14B Direct Transfer & Outer RSI Adaptation v4 -> v5_14B] ===", flush=True)
        # 1. Direct transfer of 7B v4 (M=100) to 14B target
        runs_map["14B_Transfer7B_v4_M100"] = [
            run_evolutionary_search(
                ev, target_wid, target_d, v4_fn, v4_kb, llm,
                budget=args.budget, num_candidates=100, seed=s, use_experience_in_prompt=True,
            )
            for s in range(args.seeds)
        ]

        # 2. 1-step Outer RSI adaptation on 14B W4_14b_decode -> v5_14B
        print("\n--- Running 1-step 14B adaptation trajectory on W4_14b_decode ---", flush=True)
        adapt_traj = run_evolutionary_search(
            ev, adapt_wid, adapt_d, v4_fn, v4_kb, llm,
            budget=args.budget, num_candidates=100, seed=42, use_experience_in_prompt=True,
        )
        gen_dir = out_dir / "rsi_14b_gen"
        gen_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(v4_path, gen_dir / "rank_and_filter_v4.py")
        adapt_record = evolve_outer_rsi(
            generation=5,
            workload_profile=adapt_d,
            latest_trajectory=adapt_traj,
            all_history=adapt_traj,
            profiles_by_wid={adapt_wid: adapt_d},
            current_rules=v4_kb,
            current_ranker_path=gen_dir / "rank_and_filter_v4.py",
            artifacts_dir=gen_dir,
            llm_client=llm,
            max_retries=3,
        )
        print(
            f"  14B Gen v5 | accepted={adapt_record['accepted']} | "
            f"tau: {adapt_record['old_metrics']['mean_kendall_tau']:+.3f} -> {adapt_record['new_metrics']['mean_kendall_tau']:+.3f} | "
            f"rules={adapt_record['num_rules']}",
            flush=True,
        )

        v5_fn = load_ranker_from_file(Path(adapt_record["ranker_path"]))
        v5_kb = json.loads(Path(adapt_record["kb_path"]).read_text(encoding="utf-8"))

        # 3. Evaluate adapted v5_14B on W5_14b_mixed
        runs_map["14B_Adapted_v5_M100"] = [
            run_evolutionary_search(
                ev, target_wid, target_d, v5_fn, v5_kb, llm,
                budget=args.budget, num_candidates=100, seed=s, use_experience_in_prompt=True,
            )
            for s in range(args.seeds)
        ]
        runs_map["14B_Adapted_v5_ZeroLLM"] = [
            run_zero_llm_code_search(ev, target_wid, target_d, v5_fn, budget=args.budget, seed=s)
            for s in range(args.seeds)
        ]

    summaries = {}
    print(f"\n  {'Method':28s} | {'Feasible Tput':>13s} | {'1st SLO Step':>12s} | {'SLO Rate':>8s} | {'Crashes':>7s}", flush=True)
    print("  " + "-" * 80, flush=True)
    for name, runs in runs_map.items():
        agg = _agg(runs)
        summaries[name] = agg
        step_s = f"{agg['mean_first_slo_step']:.2f}" if agg["mean_first_slo_step"] is not None else "N/A"
        print(
            f"  {name:28s} | {agg['mean_best_feasible_tput']:13.2f} | {step_s:>12s} | "
            f"{agg['slo_success_rate']*100:7.1f}% | {agg['mean_crashes']:7.2f}",
            flush=True,
        )

    print(f"\n=== SEALED VERIFICATION ({target_wid} sealed) ===", flush=True)
    sealed = {}
    for name, agg in summaries.items():
        if agg["best_config"] is None:
            continue
        sr = ev.evaluate(agg["best_config"], target_wid, split="sealed", bypass_cache=True)
        sealed[name] = sr.to_dict()
        print(
            f"  {name:28s} | slo={str(sr.slo_met):5s} | tput={sr.throughput_tok_s:7.1f} | "
            f"ttft={sr.p95_ttft_ms:6.1f}ms | tpot={sr.p95_tpot_ms:5.1f}ms",
            flush=True,
        )

    # Offline audit on pooled 14B W5 configs
    pool_map = {}
    for runs in runs_map.values():
        for run in runs:
            for rec in run:
                pool_map[rec.config_hash] = rec
    pool = list(pool_map.values())
    offline_v4 = evaluate_ranker_offline(v4_fn, pool, {target_wid: target_d})
    offline_v5 = evaluate_ranker_offline(v5_fn, pool, {target_wid: target_d}) if args.role == "rsi_adapt" else None

    report = {
        "role": args.role,
        "model": "Qwen2.5-14B-Instruct",
        "workload": target_wid,
        "budget": args.budget,
        "seeds": args.seeds,
        "adapt_record": adapt_record,
        "comparison": summaries,
        "sealed": sealed,
        "offline_v4_on_14b_pool": offline_v4,
        "offline_v5_on_14b_pool": offline_v5,
    }
    rp = out_dir / f"ext1a_14b_{args.role}_summary.json"
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Extension 1A ({args.role}) report to {rp}", flush=True)


if __name__ == "__main__":
    main()
