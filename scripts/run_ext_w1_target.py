"""Extension 1B (Card B - Phy-ID 10, 7B): Multi-Target Workload Generalization on W1_short_bursty (42.8 QPS)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from f9_rsi.baselines import run_default, run_random, run_tpe
from f9_rsi.evaluator import MockEvaluator, VLLMAscendEvaluator
from f9_rsi.inner_loop import run_evolutionary_search, run_zero_llm_code_search
from f9_rsi.llm_client import build_llm_client
from f9_rsi.metrics import summarize_trajectory
from f9_rsi.outer_rsi import load_ranker_from_file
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
    parser.add_argument("--mode", choices=["mock", "real"], default="real")
    parser.add_argument("--model-path", type=str, default="/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--workloads-dir", type=str, default="data/workloads")
    parser.add_argument("--rsi-dir", type=str, default="results/real_910c_v3/rsi_generations")
    parser.add_argument("--out-dir", type=str, default="results/ext1b_w1_target")
    parser.add_argument("--port", type=int, default=18010)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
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
            served_model_name="qwen2.5-7b",
            cache_path=cache_path,
            log_dir=str(out_dir / "server_logs"),
            startup_timeout_s=210,
            warmup_requests=6,
            max_model_len=8192,
        )
        llm = build_llm_client(use_mock=False)

    wid = "W1_short_bursty"
    _, prof = load_workload(args.workloads_dir, wid, split="dev")
    prof_d = prof.to_dict()

    rsi_dir = Path(args.rsi_dir)
    v0_fn = load_ranker_from_file(rsi_dir / "rank_and_filter_v0.py")
    v4_fn = load_ranker_from_file(rsi_dir / "rank_and_filter_v4.py")
    v4_kb = json.loads((rsi_dir / "experience_kb_v4.json").read_text(encoding="utf-8"))

    print("=== EXTENSION 1B: Multi-Target Workload Generalization on W1_short_bursty (42.8 QPS, 7B) ===", flush=True)
    runs_map: Dict[str, List[List[EvalResult]]] = {
        "Default": [run_default(ev, wid, split="dev")],
        "Random": [run_random(ev, wid, budget=args.budget, seed=s) for s in range(args.seeds)],
        "Optuna_TPE": [run_tpe(ev, wid, budget=args.budget, seed=s) for s in range(args.seeds)],
        "ColdEvo_v0": [
            run_evolutionary_search(ev, wid, prof_d, v0_fn, [], llm, budget=args.budget, num_candidates=8, seed=s, use_experience_in_prompt=False)
            for s in range(args.seeds)
        ],
        "Ours_v4_M8": [
            run_evolutionary_search(ev, wid, prof_d, v4_fn, v4_kb, llm, budget=args.budget, num_candidates=8, seed=s, use_experience_in_prompt=True)
            for s in range(args.seeds)
        ],
        "Ours_v4_M100": [
            run_evolutionary_search(ev, wid, prof_d, v4_fn, v4_kb, llm, budget=args.budget, num_candidates=100, seed=s, use_experience_in_prompt=True)
            for s in range(args.seeds)
        ],
        "Ours_v4_ZeroLLM": [
            run_zero_llm_code_search(ev, wid, prof_d, v4_fn, budget=args.budget, seed=s)
            for s in range(args.seeds)
        ],
    }

    summaries = {}
    print(f"\n  {'Method':20s} | {'Feasible Tput':>13s} | {'1st SLO Step':>12s} | {'SLO Rate':>8s} | {'Crashes':>7s}", flush=True)
    print("  " + "-" * 72, flush=True)
    for name, runs in runs_map.items():
        agg = _agg(runs)
        summaries[name] = agg
        step_s = f"{agg['mean_first_slo_step']:.2f}" if agg["mean_first_slo_step"] is not None else "N/A"
        print(
            f"  {name:20s} | {agg['mean_best_feasible_tput']:13.2f} | {step_s:>12s} | "
            f"{agg['slo_success_rate']*100:7.1f}% | {agg['mean_crashes']:7.2f}",
            flush=True,
        )

    print("\n=== SEALED VERIFICATION (W1 sealed) ===", flush=True)
    sealed = {}
    for name, agg in summaries.items():
        if agg["best_config"] is None:
            continue
        sr = ev.evaluate(agg["best_config"], wid, split="sealed", bypass_cache=True)
        sealed[name] = sr.to_dict()
        print(
            f"  {name:20s} | slo={str(sr.slo_met):5s} | tput={sr.throughput_tok_s:7.1f} | "
            f"ttft={sr.p95_ttft_ms:6.1f}ms | tpot={sr.p95_tpot_ms:5.1f}ms",
            flush=True,
        )

    report = {"workload": wid, "budget": args.budget, "seeds": args.seeds, "comparison": summaries, "sealed": sealed}
    rp = out_dir / "ext1b_w1_summary.json"
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Extension 1B report to {rp}", flush=True)


if __name__ == "__main__":
    main()
