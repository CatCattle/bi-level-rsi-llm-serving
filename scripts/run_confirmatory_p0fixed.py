"""P0-Fixed Confirmatory Evaluation Runner (910C 7B):
Directly implements GPT-6.3-Astra's Phase 1 & Phase 2 confirmatory audit protocol:
  - Strict hierarchical fitness: Feasible (>0) > Infeasible Running (-1, 0) > Crash (-2.0)
  - Official Optuna TPESampler (require_optuna=True, zero silent fallback)
  - Strong constraint-aware baselines: Official_Safe_TPE + Static_2Rule_Safe
  - 2x2 Cross-Ablation: (KB v2/v4) x (Ranker v0/v2/v4) + Hybrid M=100 + ZeroLLM (v2 vs v4)
  - Fresh unseen traces (W5_confirmatory & W6_unseen_decode) with ZERO old calibration cache reuse
  - Exact +10% realized QPS sealed stress test with 3 independent repeats per finalist
  - Saves full step-level decision trajectories (`search_trajectories.jsonl`) + offline feasible-only tau & hard-reject crash precision/recall.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from f9_rsi.baselines import run_default, run_random, run_static_rules_search, run_tpe
from f9_rsi.evaluator import MockEvaluator, VLLMAscendEvaluator
from f9_rsi.inner_loop import run_evolutionary_search, run_zero_llm_code_search
from f9_rsi.llm_client import build_llm_client
from f9_rsi.metrics import evaluate_ranker_offline, summarize_trajectory
from f9_rsi.outer_rsi import load_ranker_from_file
from f9_rsi.schema import EvalResult
from f9_rsi.workloads import generate_all_workloads, load_workload


def _agg(runs: List[List[EvalResult]]) -> Dict[str, Any]:
    sums = [summarize_trajectory(r) for r in runs]
    n = max(1, len(sums))
    feas_tputs = [s["best_feasible_tput"] for s in sums if s["slo_achieved"]]
    steps = [s["first_slo_step"] for s in sums if s["first_slo_step"] is not None]
    best_run = max(sums, key=lambda s: s["best_fitness"])
    return {
        "seeds": len(runs),
        "slo_success_rate": round(len(steps) / n, 3),
        "expected_feasible_tput": round(sum(s["best_feasible_tput"] for s in sums) / n, 2),
        "conditional_feasible_tput": round(sum(feas_tputs) / len(feas_tputs), 2) if feas_tputs else 0.0,
        "mean_first_slo_step": round(sum(steps) / len(steps), 2) if steps else None,
        "mean_crashes": round(sum(s["crashes"] for s in sums) / n, 2),
        "best_config": best_run["best_config"],
        "per_seed": sums,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=["W5_confirmatory", "W6_unseen_decode"], required=True)
    parser.add_argument("--mode", choices=["mock", "real"], default="real")
    parser.add_argument("--model-path", type=str, default="/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--workloads-dir", type=str, default="data/workloads")
    parser.add_argument("--rsi-dir", type=str, default="results/real_910c_v3/rsi_generations")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--port", type=int, default=18008)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--sealed-repeats", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = str(out_dir / "eval_cache.jsonl")

    if not (Path(args.workloads_dir) / "dev" / "profiles.json").exists():
        generate_all_workloads(args.workloads_dir, base_seed=2026)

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
        llm = build_llm_client(use_mock=False, require_real=True)

    wid = args.workload
    _, dev_prof = load_workload(args.workloads_dir, wid, split="dev")
    _, sealed_prof = load_workload(args.workloads_dir, wid, split="sealed")
    prof_d = dev_prof.to_dict()

    print(
        f"=== CONFIRMATORY SUITE ON {wid} ===\n"
        f"  Dev:    {dev_prof.num_requests} reqs, QPS={dev_prof.arrival_qps:.3f}, SLO=({dev_prof.slo_ttft_ms}ms, {dev_prof.slo_tpot_ms}ms)\n"
        f"  Sealed: {sealed_prof.num_requests} reqs, QPS={sealed_prof.arrival_qps:.3f} "
        f"({(sealed_prof.arrival_qps/dev_prof.arrival_qps - 1)*100:+.1f}% vs dev)",
        flush=True,
    )

    rsi_dir = Path(args.rsi_dir)
    v0_fn = load_ranker_from_file(rsi_dir / "rank_and_filter_v0.py")
    v2_fn = load_ranker_from_file(rsi_dir / "rank_and_filter_v2.py")
    v4_fn = load_ranker_from_file(rsi_dir / "rank_and_filter_v4.py")
    v2_kb = json.loads((rsi_dir / "experience_kb_v2.json").read_text(encoding="utf-8"))
    v4_kb = json.loads((rsi_dir / "experience_kb_v4.json").read_text(encoding="utf-8"))

    runs_map: Dict[str, List[List[EvalResult]]] = {}

    runs_map["Default"] = [run_default(ev, wid, split="dev")]
    runs_map["Random_Safe"] = [run_random(ev, wid, budget=args.budget, seed=s, static_safe=True) for s in range(args.seeds)]
    runs_map["Static_2Rule_Safe"] = [run_static_rules_search(ev, wid, budget=args.budget, seed=s) for s in range(args.seeds)]
    runs_map["Official_Optuna_TPE"] = [
        run_tpe(ev, wid, budget=args.budget, seed=s, require_optuna=True, static_safe=False)
        for s in range(args.seeds)
    ]
    runs_map["Official_Safe_TPE"] = [
        run_tpe(ev, wid, budget=args.budget, seed=s, require_optuna=True, static_safe=True)
        for s in range(args.seeds)
    ]

    # 2x2 Cross-Ablation isolating KB update vs Ranker code update
    runs_map["CrossAbl_KBv2_Rankerv2"] = [
        run_evolutionary_search(ev, wid, prof_d, v2_fn, v2_kb, llm, budget=args.budget, num_candidates=8, seed=s)
        for s in range(args.seeds)
    ]
    runs_map["CrossAbl_KBv4_Rankerv0_ExpOnly"] = [
        run_evolutionary_search(ev, wid, prof_d, v0_fn, v4_kb, llm, budget=args.budget, num_candidates=8, seed=s)
        for s in range(args.seeds)
    ]
    runs_map["CrossAbl_KBv2_Rankerv4"] = [
        run_evolutionary_search(ev, wid, prof_d, v4_fn, v2_kb, llm, budget=args.budget, num_candidates=8, seed=s)
        for s in range(args.seeds)
    ]
    runs_map["FullRSI_v4_M8"] = [
        run_evolutionary_search(ev, wid, prof_d, v4_fn, v4_kb, llm, budget=args.budget, num_candidates=8, seed=s)
        for s in range(args.seeds)
    ]
    runs_map["FullRSI_v4_M100_Hybrid"] = [
        run_evolutionary_search(ev, wid, prof_d, v4_fn, v4_kb, llm, budget=args.budget, num_candidates=100, seed=s)
        for s in range(args.seeds)
    ]
    runs_map["ZeroLLM_v2"] = [
        run_zero_llm_code_search(ev, wid, prof_d, v2_fn, budget=args.budget, seed=s)
        for s in range(args.seeds)
    ]
    runs_map["ZeroLLM_v4"] = [
        run_zero_llm_code_search(ev, wid, prof_d, v4_fn, budget=args.budget, seed=s)
        for s in range(args.seeds)
    ]

    # Persist full step-level decision trajectories (fixes P2-6.4)
    traj_path = out_dir / "search_trajectories.jsonl"
    with traj_path.open("w", encoding="utf-8") as tf:
        for m_name, runs in runs_map.items():
            for s_idx, run in enumerate(runs):
                for step_i, rec in enumerate(run, start=1):
                    tf.write(
                        json.dumps(
                            {"method": m_name, "seed": s_idx, "step": step_i, "result": rec.to_dict()},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    summaries: Dict[str, Any] = {}
    print(
        f"\n  {'Method':32s} | {'SLO%':>6s} | {'ExpTput':>8s} | {'CondTput':>8s} | {'1stStep':>7s} | {'Crash':>5s}",
        flush=True,
    )
    print("  " + "-" * 80, flush=True)
    for name, runs in runs_map.items():
        agg = _agg(runs)
        summaries[name] = agg
        step_s = f"{agg['mean_first_slo_step']:.2f}" if agg["mean_first_slo_step"] is not None else "N/A"
        print(
            f"  {name:32s} | {agg['slo_success_rate']*100:5.1f}% | {agg['expected_feasible_tput']:8.1f} | "
            f"{agg['conditional_feasible_tput']:8.1f} | {step_s:>7s} | {agg['mean_crashes']:5.2f}",
            flush=True,
        )

    # Offline audit on pooled unique real evaluations (Overall tau, Feasible-only tau, Hard-Reject Crash Prec/Rec)
    pool_map: Dict[str, EvalResult] = {}
    for runs in runs_map.values():
        for run in runs:
            for rec in run:
                pool_map[rec.config_hash] = rec
    pool = list(pool_map.values())

    offline_audit = {
        "v0": evaluate_ranker_offline(v0_fn, pool, {wid: prof_d}),
        "v2": evaluate_ranker_offline(v2_fn, pool, {wid: prof_d}),
        "v4": evaluate_ranker_offline(v4_fn, pool, {wid: prof_d}),
    }
    print(f"\n=== OFFLINE RANKER AUDIT ON {wid} (pool={len(pool)} unique configs) ===", flush=True)
    for g, m in offline_audit.items():
        print(
            f"  {g:4s} | tau={m['mean_kendall_tau']:+.4f} | feas_tau={m['feasible_kendall_tau']:+.4f} | "
            f"hard_crash_rec={m['crash_filter_recall']:.3f} | hard_crash_prec={m['crash_filter_precision']:.3f} | "
            f"ok_false_rej={m['ok_false_reject_rate']:.3f} | top1_feas={m['top1_feasible_rate']:.2f} | top3_feas={m['top3_feasible_rate']:.2f}",
            flush=True,
        )

    # Multi-repeat interleaved Sealed Verification (+10% exact QPS stress!)
    finalist_methods = [
        "Default",
        "Official_Optuna_TPE",
        "Official_Safe_TPE",
        "CrossAbl_KBv4_Rankerv0_ExpOnly",
        "FullRSI_v4_M8",
        "FullRSI_v4_M100_Hybrid",
        "ZeroLLM_v4",
    ]
    print(f"\n=== SEALED VERIFICATION ({wid} sealed, {args.sealed_repeats} interleaved repeats) ===", flush=True)
    sealed_raw: Dict[str, List[Dict[str, Any]]] = {m: [] for m in finalist_methods}
    for rep in range(args.sealed_repeats):
        order = finalist_methods if rep % 2 == 0 else list(reversed(finalist_methods))  # ABBA alternation
        for m in order:
            cfg = summaries[m]["best_config"]
            if cfg is None:
                continue
            sr = ev.evaluate(cfg, wid, split="sealed", bypass_cache=True)
            sealed_raw[m].append(sr.to_dict())

    sealed_summary: Dict[str, Any] = {}
    for m, reps in sealed_raw.items():
        if not reps:
            continue
        pass_cnt = sum(1 for r in reps if r["slo_met"])
        mean_tput = sum(r["throughput_tok_s"] for r in reps) / len(reps)
        mean_ttft = sum(r["p95_ttft_ms"] for r in reps) / len(reps)
        mean_tpot = sum(r["p95_tpot_ms"] for r in reps) / len(reps)
        sealed_summary[m] = {
            "repeats": len(reps),
            "slo_pass_count": pass_cnt,
            "mean_tput": round(mean_tput, 2),
            "mean_p95_ttft_ms": round(mean_ttft, 2),
            "mean_p95_tpot_ms": round(mean_tpot, 2),
            "raw": reps,
        }
        print(
            f"  {m:32s} | pass={pass_cnt}/{len(reps)} | tput={mean_tput:7.1f} | "
            f"ttft={mean_ttft:6.1f}ms | tpot={mean_tpot:5.1f}ms",
            flush=True,
        )

    report = {
        "workload": wid,
        "dev_profile": dev_prof.to_dict(),
        "sealed_profile": sealed_prof.to_dict(),
        "budget": args.budget,
        "seeds": args.seeds,
        "comparison": summaries,
        "offline_audit": offline_audit,
        "sealed_verification": sealed_summary,
    }
    rp = out_dir / f"confirmatory_{wid}_summary.json"
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved confirmatory report to: {rp}", flush=True)


if __name__ == "__main__":
    main()
