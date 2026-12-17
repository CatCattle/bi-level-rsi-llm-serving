"""Pure-Python evaluation metrics: Kendall's tau-b, OOM/crash recall, and trajectory summaries."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Tuple

from f9_rsi.schema import EvalResult


def kendall_tau_b(xs: List[float], ys: List[float]) -> float:
    """Exact Kendall's tau-b rank correlation coefficient in [-1.0, 1.0]."""
    n = len(xs)
    if n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom <= 0.0:
        return 0.0
    return (concordant - discordant) / denom


def evaluate_ranker_offline(
    ranker_fn: Callable[[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]], List[Tuple[Dict[str, Any], float, str]]],
    eval_records: List[EvalResult],
    profiles_by_wid: Dict[str, Dict[str, Any]],
) -> Dict[str, float]:
    """Evaluate a `rank_and_filter` function offline across a pool of real EvalResult records.

    Fixes P1-3:
      - Uses TRUE hard-rejection crash precision & recall (`score <= -1e8` or `fallback:` tag)
        so a blank Gen-0 ranker truthfully gets 0.00 recall instead of inflated q25 tie recall.
      - Separates overall Kendall's tau-b from feasible-only Kendall's tau-b (`feasible_kendall_tau`)
        to expose coarse crash-filtering vs. fine-grained feasible throughput ranking.
    """
    from f9_rsi.schema import canonical_config_hash

    by_wid: Dict[str, List[EvalResult]] = {}
    for rec in eval_records:
        by_wid.setdefault(rec.workload_id, []).append(rec)

    taus: List[float] = []
    feas_taus: List[float] = []
    crash_total = 0
    crash_hard_rejected = 0
    ok_hard_rejected = 0
    ok_total = 0
    top1_hits = 0
    top3_hits = 0
    top_total = 0

    for wid, recs in by_wid.items():
        if len(recs) < 2:
            continue
        prof = profiles_by_wid.get(wid, {})
        cands = [r.config for r in recs]
        ranked = ranker_fn(cands, prof, [])

        score_map: Dict[str, float] = {}
        rejected_hashes = set()
        for cfg, sc, reason in ranked:
            h = canonical_config_hash(cfg)
            score_map[h] = float(sc)
            if float(sc) <= -500.0 or str(reason).startswith("fallback:"):
                rejected_hashes.add(h)

        # Any config dropped completely from `ranked` is also hard-rejected
        for r in recs:
            if r.config_hash not in score_map:
                rejected_hashes.add(r.config_hash)

        pred_scores = [score_map.get(r.config_hash, -1e9) for r in recs]
        true_scores = [float(r.fitness) for r in recs]

        if len(recs) >= 3:
            taus.append(kendall_tau_b(pred_scores, true_scores))

        # Feasible-only Kendall's tau-b (tests throughput ranking among SLO-compliant configs)
        feas_pairs = [(ps, float(r.throughput_tok_s)) for r, ps in zip(recs, pred_scores) if r.slo_met]
        if len(feas_pairs) >= 3:
            feas_taus.append(kendall_tau_b([p[0] for p in feas_pairs], [p[1] for p in feas_pairs]))

        for r in recs:
            is_rej = r.config_hash in rejected_hashes
            if r.status != "OK":
                crash_total += 1
                if is_rej:
                    crash_hard_rejected += 1
            else:
                ok_total += 1
                if is_rej:
                    ok_hard_rejected += 1

        # Top-1 and Top-3 feasibility check (breaking exact ties deterministically by index)
        order = sorted(range(len(recs)), key=lambda i: pred_scores[i], reverse=True)
        top_total += 1
        if recs[order[0]].slo_met:
            top1_hits += 1
        if any(recs[idx].slo_met for idx in order[: min(3, len(order))]):
            top3_hits += 1

    total_rejected = crash_hard_rejected + ok_hard_rejected
    return {
        "mean_kendall_tau": round(sum(taus) / max(1, len(taus)), 4) if taus else 0.0,
        "feasible_kendall_tau": round(sum(feas_taus) / max(1, len(feas_taus)), 4) if feas_taus else 0.0,
        "crash_filter_recall": round(crash_hard_rejected / crash_total, 4) if crash_total > 0 else 0.0,
        "crash_filter_precision": round(crash_hard_rejected / total_rejected, 4) if total_rejected > 0 else 0.0,
        "ok_false_reject_rate": round(ok_hard_rejected / ok_total, 4) if ok_total > 0 else 0.0,
        "top1_feasible_rate": round(top1_hits / max(1, top_total), 4),
        "top3_feasible_rate": round(top3_hits / max(1, top_total), 4),
        "num_records": len(eval_records),
    }


def summarize_trajectory(results: List[EvalResult]) -> Dict[str, Any]:
    """Compute core convergence & reliability stats for one search trajectory."""
    best_fitness = -1e9
    best_feasible_tput = 0.0
    best_config = None
    first_slo_step = None
    crashes = 0
    curve_best_feasible_tput: List[float] = []

    for step_idx, r in enumerate(results, start=1):
        if r.status != "OK":
            crashes += 1
        if r.fitness > best_fitness:
            best_fitness = r.fitness
            best_config = r.config
        if r.slo_met:
            if first_slo_step is None:
                first_slo_step = step_idx
            if r.throughput_tok_s > best_feasible_tput:
                best_feasible_tput = r.throughput_tok_s
        curve_best_feasible_tput.append(round(best_feasible_tput, 2))

    return {
        "steps": len(results),
        "best_fitness": round(best_fitness, 2),
        "best_feasible_tput": round(best_feasible_tput, 2),
        "first_slo_step": first_slo_step,
        "crashes": crashes,
        "slo_achieved": first_slo_step is not None,
        "curve_best_feasible_tput": curve_best_feasible_tput,
        "best_config": best_config,
    }
