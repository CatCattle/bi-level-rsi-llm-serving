"""Day 2 Baselines: Default, Random Search, Optuna/TPE (with pure-Python fallback), and Best-Config Warm Start."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

from f9_rsi.evaluator import BaseEvaluator
from f9_rsi.schema import (
    DEFAULT_CONFIG,
    EvalResult,
    SEARCH_SPACE,
    canonical_config_hash,
    is_static_valid_vllm_v1,
)


def _sample_random_config(rng: random.Random, static_safe: bool = False) -> Dict[str, Any]:
    for _ in range(200):
        cfg = {k: rng.choice(vals) for k, vals in SEARCH_SPACE.items()}
        if not static_safe or is_static_valid_vllm_v1(cfg)[0]:
            return cfg
    return dict(DEFAULT_CONFIG)


def run_default(evaluator: BaseEvaluator, workload_id: str, split: str = "dev") -> List[EvalResult]:
    return [evaluator.evaluate(dict(DEFAULT_CONFIG), workload_id, split=split)]


def run_random(
    evaluator: BaseEvaluator,
    workload_id: str,
    budget: int = 12,
    seed: int = 0,
    split: str = "dev",
    static_safe: bool = False,
) -> List[EvalResult]:
    rng = random.Random(seed)
    seen = set()
    results: List[EvalResult] = []
    for _ in range(budget):
        cfg = _sample_random_config(rng, static_safe=static_safe)
        for _retry in range(40):
            h = canonical_config_hash(cfg)
            if h not in seen:
                seen.add(h)
                break
            cfg = _sample_random_config(rng, static_safe=static_safe)
        results.append(evaluator.evaluate(cfg, workload_id, split=split))
    return results


def run_static_rules_search(
    evaluator: BaseEvaluator,
    workload_id: str,
    budget: int = 12,
    seed: int = 0,
    split: str = "dev",
) -> List[EvalResult]:
    """Simple 2-rule static safety baseline: (1) static-valid chunked/btok, (2) gmu <= 0.90."""
    rng = random.Random(seed)
    seen = set()
    results: List[EvalResult] = []
    for _ in range(budget):
        chosen = None
        for _retry in range(200):
            cfg = _sample_random_config(rng, static_safe=True)
            if float(cfg["gpu_memory_utilization"]) > 0.90:
                continue
            h = canonical_config_hash(cfg)
            if h not in seen:
                seen.add(h)
                chosen = cfg
                break
        if chosen is None:
            chosen = _sample_random_config(rng, static_safe=True)
        results.append(evaluator.evaluate(chosen, workload_id, split=split))
    return results


def _pure_python_tpe_suggest(
    history: List[EvalResult],
    rng: random.Random,
    seen_hashes: set,
    n_startup: int = 4,
    gamma: float = 0.25,
    n_candidates: int = 64,
) -> Dict[str, Any]:
    """Faithful discrete Tree-structured Parzen Estimator maximizing l(x)/g(x)."""
    if len(history) < n_startup:
        for _ in range(30):
            cfg = _sample_random_config(rng)
            if canonical_config_hash(cfg) not in seen_hashes:
                return cfg
        return _sample_random_config(rng)

    ordered = sorted(history, key=lambda r: r.fitness, reverse=True)
    n_good = max(1, int(math.ceil(len(ordered) * gamma)))
    good = ordered[:n_good]
    bad = ordered[n_good:] if len(ordered) > n_good else ordered[-1:]

    # Build Laplace-smoothed categorical densities l(x_k) and g(x_k).
    l_probs: Dict[str, Dict[Any, float]] = {}
    g_probs: Dict[str, Dict[Any, float]] = {}
    for k, vals in SEARCH_SPACE.items():
        v_cnt = len(vals)
        l_counts = {v: 1.0 for v in vals}
        g_counts = {v: 1.0 for v in vals}
        for r in good:
            if r.config.get(k) in l_counts:
                l_counts[r.config[k]] += 1.0
        for r in bad:
            if r.config.get(k) in g_counts:
                g_counts[r.config[k]] += 1.0
        l_tot = sum(l_counts.values())
        g_tot = sum(g_counts.values())
        l_probs[k] = {v: c / l_tot for v, c in l_counts.items()}
        g_probs[k] = {v: c / g_tot for v, c in g_counts.items()}

    best_cfg: Optional[Dict[str, Any]] = None
    best_ei = -1e9
    for _ in range(n_candidates):
        # Draw candidate from l(x)
        cfg = {}
        log_ratio = 0.0
        for k, vals in SEARCH_SPACE.items():
            weights = [l_probs[k][v] for v in vals]
            chosen = rng.choices(vals, weights=weights, k=1)[0]
            cfg[k] = chosen
            log_ratio += math.log(max(1e-9, l_probs[k][chosen])) - math.log(max(1e-9, g_probs[k][chosen]))
        if canonical_config_hash(cfg) in seen_hashes:
            continue
        if log_ratio > best_ei:
            best_ei = log_ratio
            best_cfg = cfg

    return best_cfg if best_cfg is not None else _sample_random_config(rng)


def run_tpe(
    evaluator: BaseEvaluator,
    workload_id: str,
    budget: int = 12,
    seed: int = 0,
    split: str = "dev",
    initial_configs: Optional[List[Dict[str, Any]]] = None,
    require_optuna: bool = True,
    static_safe: bool = False,
) -> List[EvalResult]:
    """Official Optuna TPESampler (P0-1 fix: fails loudly when `require_optuna=True` and optuna is absent).

    When `static_safe=True`, restricts Optuna's search space to static-valid vLLM V1 configs
    (`enable_chunked_prefill=True` or `max_num_batched_tokens >= 8192`) with deduplication.
    """
    try:
        import optuna
    except ImportError as exc:
        if require_optuna:
            raise RuntimeError(
                "Official `optuna` is required for Optuna_TPE baseline (silent fallback disabled). "
                "Install optuna or pass PYTHONPATH=/pylibs."
            ) from exc
        optuna = None

    if optuna is not None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        if initial_configs:
            for ic in initial_configs:
                study.enqueue_trial(ic)

        seen = set()
        results: List[EvalResult] = []
        guard = 0
        while len(results) < budget and guard < budget * 15:
            guard += 1
            trial = study.ask()
            cfg = {k: trial.suggest_categorical(k, vals) for k, vals in SEARCH_SPACE.items()}
            h = canonical_config_hash(cfg)
            if static_safe and not is_static_valid_vllm_v1(cfg)[0]:
                study.tell(trial, -2.0)
                continue
            if h in seen:
                # Avoid wasting real budget on exact duplicates; tell existing fitness
                prev = next((r.fitness for r in results if r.config_hash == h), -2.0)
                study.tell(trial, prev)
                continue
            seen.add(h)
            res = evaluator.evaluate(cfg, workload_id, split=split)
            res.extra["tpe_backend"] = f"optuna-{optuna.__version__}"
            res.extra["static_safe"] = static_safe
            study.tell(trial, res.fitness)
            results.append(res)
        return results

    rng = random.Random(seed)
    results = []
    seen = set()
    queue = list(initial_configs or [])
    for _ in range(budget):
        if queue:
            cfg = queue.pop(0)
        else:
            cfg = _pure_python_tpe_suggest(results, rng, seen)
        seen.add(canonical_config_hash(cfg))
        res = evaluator.evaluate(cfg, workload_id, split=split)
        res.extra["tpe_backend"] = "custom_python_fallback"
        results.append(res)
    return results


def _profile_distance(p1: Dict[str, Any], p2: Dict[str, Any]) -> float:
    feats = [
        ("arrival_qps", 15.0),
        ("mean_in_tokens", 3000.0),
        ("p95_in_tokens", 4000.0),
        ("mean_out_tokens", 400.0),
        ("prefix_share_ratio", 1.0),
    ]
    return math.sqrt(
        sum(((float(p1.get(k, 0.0)) - float(p2.get(k, 0.0))) / scale) ** 2 for k, scale in feats)
    )


def run_best_config_warm_start(
    evaluator: BaseEvaluator,
    workload_id: str,
    target_profile: Dict[str, Any],
    prior_best_by_wid: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]],
    budget: int = 12,
    seed: int = 0,
    split: str = "dev",
) -> List[EvalResult]:
    """Warm-Start Baseline: enqueues nearest-neighbor prior workload's best config, then runs TPE.

    `prior_best_by_wid` maps `wid -> (profile_dict, best_config_dict)`.
    """
    ranked_priors = sorted(
        prior_best_by_wid.items(),
        key=lambda kv: _profile_distance(target_profile, kv[1][0]),
    )
    init_cfgs: List[Dict[str, Any]] = []
    seen = set()
    for _, (_, cfg) in ranked_priors[:2]:
        h = canonical_config_hash(cfg)
        if h not in seen:
            seen.add(h)
            init_cfgs.append(dict(cfg))

    return run_tpe(
        evaluator=evaluator,
        workload_id=workload_id,
        budget=budget,
        seed=seed,
        split=split,
        initial_configs=init_cfgs,
    )
