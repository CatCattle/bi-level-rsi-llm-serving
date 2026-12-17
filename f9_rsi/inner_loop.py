"""Day 2 Inner Loop: Evolutionary Configuration Search powered by LLM mutator + mutable rank_and_filter."""

from __future__ import annotations

import itertools
import random
from typing import Any, Callable, Dict, List, Tuple

from f9_rsi.evaluator import BaseEvaluator
from f9_rsi.llm_client import BaseLLMClient
from f9_rsi.schema import DEFAULT_CONFIG, EvalResult, SEARCH_SPACE, canonical_config_hash


def all_discrete_configs() -> List[Dict[str, Any]]:
    """Enumerate all 5,760 legal discrete configurations in SEARCH_SPACE."""
    keys = list(SEARCH_SPACE.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*(SEARCH_SPACE[k] for k in keys))]


def run_zero_llm_code_search(
    evaluator: BaseEvaluator,
    workload_id: str,
    workload_profile: Dict[str, Any],
    ranker_fn: Callable[[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]], List[Tuple[Dict[str, Any], float, str]]],
    budget: int = 12,
    seed: int = 0,
    split: str = "dev",
    tie_break_jitter: float = 1e-4,
) -> List[EvalResult]:
    """Zero-LLM-Call deployment mode: score ALL 5,760 configs locally in milliseconds via
    the self-evolved `rank_and_filter.py` and evaluate Top-1..budget directly on hardware.

    Uses tiny deterministic tie-break jitter per seed to measure stability across seeds
    when multiple configs share identical surrogate score.
    """
    rng = random.Random(seed)
    all_cfgs = all_discrete_configs()
    ranked = ranker_fn(all_cfgs, workload_profile, [])
    # Apply tiny deterministic jitter only to break exact ties across seeds
    jittered = sorted(
        ranked,
        key=lambda item: float(item[1]) + rng.uniform(-tie_break_jitter, tie_break_jitter),
        reverse=True,
    )

    results: List[EvalResult] = []
    seen = set()
    for cfg, pred_score, pred_reason in jittered:
        if len(results) >= budget:
            break
        h = canonical_config_hash(cfg)
        if h in seen:
            continue
        seen.add(h)
        res = evaluator.evaluate(cfg, workload_id, split=split)
        res.extra["pred_score"] = round(float(pred_score), 4)
        res.extra["pred_reason"] = f"zero_llm|{pred_reason}"
        results.append(res)
        print(
            f"    [{workload_id}][ZeroLLM] step {len(results):2d}/{budget} | status={res.status:11s} | "
            f"slo={str(res.slo_met):5s} | tput={res.throughput_tok_s:6.1f} | "
            f"ttft={res.p95_ttft_ms:6.1f}ms | tpot={res.p95_tpot_ms:5.1f}ms | "
            f"fit={res.fitness:7.1f} | cache={res.from_cache}",
            flush=True,
        )
    return results


def run_evolutionary_search(
    evaluator: BaseEvaluator,
    workload_id: str,
    workload_profile: Dict[str, Any],
    ranker_fn: Callable[[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]], List[Tuple[Dict[str, Any], float, str]]],
    experience_rules: List[Dict[str, Any]],
    llm_client: BaseLLMClient,
    budget: int = 12,
    num_candidates: int = 8,
    seed: int = 0,
    split: str = "dev",
    use_experience_in_prompt: bool = True,
) -> List[EvalResult]:
    """Inner-loop evolutionary search with exact real-evaluation budget `budget`.

    At each step:
      1. Propose `num_candidates` mutations via LLM (guided by archive + optional experience rules).
      2. Pass unseen candidates through `ranker_fn` (the mutable RSI code module) to filter crashes & rank.
      3. Evaluate only Top-1 on the real/mock `evaluator`.
    """
    rng = random.Random(seed)
    results: List[EvalResult] = []
    seen = set()
    prompt_rules = experience_rules if use_experience_in_prompt else []

    for step in range(budget):
        if step == 0 and not prompt_rules:
            # Cold-start: always anchor Step 0 on Default config.
            chosen_cfg = dict(DEFAULT_CONFIG)
            pred_score = 0.0
            pred_reason = "step0_default"
        else:
            hist_dicts = [r.to_dict() for r in results]
            # Hybrid pool design (P1-7.2 fix): cap LLM proposal size to 8 so max_tokens never truncates;
            # when num_candidates > 8 (e.g. M=100), explicitly augment with random unseen candidates for code screening.
            llm_request_k = min(8, num_candidates)
            raw_cands = llm_client.propose_candidates(
                workload_profile=workload_profile,
                history=hist_dicts,
                experience_rules=prompt_rules,
                num_candidates=llm_request_k,
                seed=seed * 100 + step,
            )
            # Deduplicate against already-evaluated configs
            unseen: List[Dict[str, Any]] = []
            local_seen = set(seen)
            for c in raw_cands:
                h = canonical_config_hash(c)
                if h not in local_seen:
                    local_seen.add(h)
                    unseen.append(c)
            llm_unseen_cnt = len(unseen)

            # Top up with random unseen configs so large-pool screening (e.g. M=100) explores broadly
            attempts = 0
            while len(unseen) < num_candidates and attempts < max(60, num_candidates * 4):
                attempts += 1
                rc = {k: rng.choice(v) for k, v in SEARCH_SPACE.items()}
                h = canonical_config_hash(rc)
                if h not in local_seen:
                    local_seen.add(h)
                    unseen.append(rc)
            rand_added_cnt = len(unseen) - llm_unseen_cnt

            ranked = ranker_fn(unseen, workload_profile, hist_dicts)
            if ranked:
                chosen_cfg, pred_score, pred_reason = ranked[0]
            else:
                chosen_cfg = unseen[0]
                pred_score = -999.0
                pred_reason = "fallback_all_filtered"

        seen.add(canonical_config_hash(chosen_cfg))
        res = evaluator.evaluate(chosen_cfg, workload_id, split=split)
        res.extra["pred_score"] = round(float(pred_score), 4)
        res.extra["pred_reason"] = str(pred_reason)
        if step > 0 or prompt_rules:
            res.extra["pool_llm_cnt"] = llm_unseen_cnt
            res.extra["pool_rand_cnt"] = rand_added_cnt
            res.extra["pool_ranked_cnt"] = len(ranked)
        results.append(res)
        print(
            f"    [{workload_id}] step {step+1:2d}/{budget} | status={res.status:11s} | "
            f"slo={str(res.slo_met):5s} | tput={res.throughput_tok_s:6.1f} | "
            f"ttft={res.p95_ttft_ms:6.1f}ms | tpot={res.p95_tpot_ms:5.1f}ms | "
            f"fit={res.fitness:7.1f} | cache={res.from_cache}",
            flush=True,
        )

    return results
