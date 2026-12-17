"""Day 3 Outer RSI Loop: Trajectory Critic, Experience KB Scope Refinement,
Self-Rewriting `rank_and_filter_v{k}.py`, and Monotonic Replay Gate.
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from f9_rsi.llm_client import BaseLLMClient
from f9_rsi.metrics import evaluate_ranker_offline
from f9_rsi.schema import EvalResult, canonical_config_hash


RankerFn = Callable[
    [List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]],
    List[Tuple[Dict[str, Any], float, str]],
]


def load_ranker_from_file(py_path: Path) -> RankerFn:
    """Dynamically load `rank_and_filter` from a generated Python module."""
    spec = importlib.util.spec_from_file_location(f"f9_dyn_{py_path.stem}_{int(time.time()*1000)}", str(py_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module spec from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "rank_and_filter", None)
    if not callable(fn):
        raise RuntimeError(f"{py_path} does not define callable `rank_and_filter`")
    return fn


def find_misranked_examples(
    ranker_fn: RankerFn,
    trajectory: List[EvalResult],
    workload_profile: Dict[str, Any],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Identify biggest surprises where ranker prediction disagreed with real evaluation."""
    if not trajectory:
        return []
    cands = [r.config for r in trajectory]
    ranked = ranker_fn(cands, workload_profile, [])
    pred_map = {canonical_config_hash(cfg): float(sc) for cfg, sc, _ in ranked}

    # Rank by predicted score vs true fitness
    pred_order = sorted(range(len(trajectory)), key=lambda i: pred_map.get(trajectory[i].config_hash, -1e9), reverse=True)
    true_order = sorted(range(len(trajectory)), key=lambda i: trajectory[i].fitness, reverse=True)
    pred_pos = {idx: pos for pos, idx in enumerate(pred_order)}
    true_pos = {idx: pos for pos, idx in enumerate(true_order)}

    surprises = []
    for i, rec in enumerate(trajectory):
        gap = abs(pred_pos[i] - true_pos[i])
        surprise_type = "rank_mismatch"
        if rec.status != "OK" and pred_pos[i] < max(1, len(trajectory) // 2):
            surprise_type = "missed_crash_high_pred"
            gap += 5
        elif rec.slo_met and true_pos[i] == 0 and pred_pos[i] > 2:
            surprise_type = "undervalued_best_config"
            gap += 4
        surprises.append(
            {
                "surprise_type": surprise_type,
                "rank_gap": gap,
                "pred_rank": pred_pos[i],
                "true_rank": true_pos[i],
                "pred_score": pred_map.get(rec.config_hash, -1e9),
                "true_fitness": rec.fitness,
                "status": rec.status,
                "slo_met": rec.slo_met,
                "config": rec.config,
            }
        )
    surprises.sort(key=lambda x: x["rank_gap"], reverse=True)
    return surprises[:top_k]


def verify_ranker_replay_gate(
    candidate_code: str,
    tmp_path: Path,
    old_metrics: Dict[str, float],
    all_history: List[EvalResult],
    profiles_by_wid: Dict[str, Dict[str, Any]],
) -> Tuple[bool, str, Dict[str, float], RankerFn | None]:
    """Monotonic Replay Gate: candidate code must pass syntax, latency, crash recall, and tau checks."""
    tmp_path.write_text(candidate_code, encoding="utf-8")
    try:
        t0 = time.perf_counter()
        fn = load_ranker_from_file(tmp_path)
        new_metrics = evaluate_ranker_offline(fn, all_history, profiles_by_wid)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as e:
        return False, f"Execution error in Replay Gate: {type(e).__name__}: {e}", {}, None

    if elapsed_ms > 250.0:
        return False, f"Too slow in Replay Gate ({elapsed_ms:.1f}ms > 250ms)", new_metrics, None

    if new_metrics["crash_filter_recall"] + 1e-6 < old_metrics["crash_filter_recall"] - 0.01:
        return (
            False,
            f"Crash recall regressed: {new_metrics['crash_filter_recall']} < {old_metrics['crash_filter_recall']}",
            new_metrics,
            None,
        )

    if new_metrics["mean_kendall_tau"] + 1e-6 < old_metrics["mean_kendall_tau"] - 0.01:
        return (
            False,
            f"Kendall tau regressed: {new_metrics['mean_kendall_tau']} < {old_metrics['mean_kendall_tau']}",
            new_metrics,
            None,
        )

    return True, f"PASSED (tau {old_metrics['mean_kendall_tau']} -> {new_metrics['mean_kendall_tau']}, crash_recall={new_metrics['crash_filter_recall']}, {elapsed_ms:.1f}ms)", new_metrics, fn


def evolve_outer_rsi(
    generation: int,
    workload_profile: Dict[str, Any],
    latest_trajectory: List[EvalResult],
    all_history: List[EvalResult],
    profiles_by_wid: Dict[str, Dict[str, Any]],
    current_rules: List[Dict[str, Any]],
    current_ranker_path: Path,
    artifacts_dir: Path,
    llm_client: BaseLLMClient,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Run one Outer-Loop RSI step after completing workload `W_k`.

    Produces frozen snapshots:
      - `artifacts_dir/experience_kb_v{generation}.json`
      - `artifacts_dir/rank_and_filter_v{generation}.py`
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    current_code = current_ranker_path.read_text(encoding="utf-8")
    current_fn = load_ranker_from_file(current_ranker_path)

    old_metrics = evaluate_ranker_offline(current_fn, all_history, profiles_by_wid)
    misranked = find_misranked_examples(current_fn, latest_trajectory, workload_profile, top_k=3)

    accepted = False
    feedback = ""
    final_rules = list(current_rules)
    final_code = current_code
    final_metrics = old_metrics
    final_rationale = "Retained previous generation (Replay Gate rejected candidate)."

    tmp_candidate_path = artifacts_dir / f"_tmp_ranker_v{generation}.py"

    for attempt in range(1, max_retries + 1):
        proposal = llm_client.evolve_experience_and_ranker(
            workload_profile=workload_profile,
            trajectory=[r.to_dict() for r in latest_trajectory],
            current_rules=current_rules,
            current_ranker_code=current_code,
            misranked_examples=misranked,
            generation=generation,
            feedback=feedback,
        )
        cand_code = proposal.get("ranker_code", "").strip()
        cand_rules = proposal.get("rules", current_rules)
        rationale = proposal.get("rationale", "")

        if not cand_code or cand_code == current_code.strip():
            feedback = (
                f"Attempt {attempt} produced empty or unchanged code ({rationale}). "
                "You MUST output a ```json``` block and a NEW ```python``` block implementing `def rank_and_filter(...)`."
            )
            continue

        ok, msg, new_metrics, _ = verify_ranker_replay_gate(
            candidate_code=cand_code,
            tmp_path=tmp_candidate_path,
            old_metrics=old_metrics,
            all_history=all_history,
            profiles_by_wid=profiles_by_wid,
        )
        if ok and old_metrics["mean_kendall_tau"] <= 0.0 and new_metrics["mean_kendall_tau"] <= 0.02:
            ok = False
            msg = f"No meaningful ranking improvement over flat Gen-0 (tau={new_metrics['mean_kendall_tau']})"
        if ok:
            accepted = True
            final_rules = cand_rules
            final_code = cand_code
            final_metrics = new_metrics
            final_rationale = f"{rationale} | Gate: {msg}"
            break
        feedback = f"Attempt {attempt} failed Replay Gate: {msg}. Please fix and improve ranking accuracy."

    if tmp_candidate_path.exists():
        tmp_candidate_path.unlink()

    next_kb_path = artifacts_dir / f"experience_kb_v{generation}.json"
    next_ranker_path = artifacts_dir / f"rank_and_filter_v{generation}.py"

    next_kb_path.write_text(json.dumps(final_rules, indent=2, ensure_ascii=False), encoding="utf-8")
    next_ranker_path.write_text(final_code, encoding="utf-8")

    record = {
        "generation": generation,
        "trigger_workload": workload_profile.get("workload_id"),
        "accepted": accepted,
        "old_metrics": old_metrics,
        "new_metrics": final_metrics,
        "num_rules": len(final_rules),
        "rationale": final_rationale,
        "kb_path": str(next_kb_path),
        "ranker_path": str(next_ranker_path),
    }
    with (artifacts_dir / "evolution_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
