"""Gen-2 RSI ranker for long-input / short-output RAG workloads (W2 family).

Design contract:
  * stdlib + f9_rsi.schema.validate_config only.
  * Deterministic, exception-safe per-candidate (never raises to caller).
  * Strict two-tier filter: hard crash filters first, syntactic fallback second.
  * Score is additive, monotone in evidence-supported knobs.
  * Runtime: O(len(candidates)) with fixed work per candidate -> well under 50ms
    for the ~10-50 candidate batches the outer loop proposes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from f9_rsi.schema import validate_config


# ---------------------------------------------------------------------------
# Workload shape detection
# ---------------------------------------------------------------------------

_LONG_MEAN_IN = 1500.0
_LONG_P95_IN = 2000.0
_SHARED_PREFIX = 0.5


def _fnum(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _inum(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _is_long_input(profile: Dict[str, Any]) -> bool:
    return (
        _fnum(profile.get("mean_in_tokens")) >= _LONG_MEAN_IN
        or _fnum(profile.get("p95_in_tokens")) >= _LONG_P95_IN
    )


# ---------------------------------------------------------------------------
# Hard crash filters (return "" if safe, else an opaque reason tag)
# ---------------------------------------------------------------------------

def _hard_crash_reason(cfg: Dict[str, Any],
                       profile: Dict[str, Any],
                       long_input: bool) -> str:
    gmu = _fnum(cfg.get("gpu_memory_utilization"), 0.9)
    mnbt = _inum(cfg.get("max_num_batched_tokens"), 0)
    mns = _inum(cfg.get("max_num_seqs"), 0)
    block = _inum(cfg.get("block_size"), 16)
    chunked = bool(cfg.get("enable_chunked_prefill", False))
    p95_in = _fnum(profile.get("p95_in_tokens"), 0.0)

    # R1: OOM observed at gmu=0.93 on 61.27GiB NPU for long-prefix configs.
    if long_input and gmu > 0.905:
        return "reject_oom_gmu_long_input"

    # R2: universal NPU headroom ceiling.
    if gmu > 0.92:
        return "reject_oom_gmu_global"

    # R3: chunked prefill disabled + long p95 input -> max_model_len value_error.
    if long_input and not chunked and mnbt < 8192:
        return "reject_value_error_no_chunked_prefill"

    # Defensive: chunked prefill disabled AND p95 exceeds batched-token cap.
    if not chunked and mnbt > 0 and p95_in > 0.0 and mnbt < p95_in:
        return "reject_value_error_max_len_exceeded"

    # Defensive: pathological shapes.
    if mnbt <= 0 or mns <= 0:
        return "reject_degenerate_batch"
    if block not in (8, 16, 32, 64, 128):
        return "reject_block_size"

    return ""


# ---------------------------------------------------------------------------
# Additive scoring (higher = better)
# ---------------------------------------------------------------------------

def _rank_score(cfg: Dict[str, Any],
                profile: Dict[str, Any],
                long_input: bool,
                prefix_share: float) -> float:
    score = 0.0

    mnbt = _inum(cfg.get("max_num_batched_tokens"), 2048)
    mns = _inum(cfg.get("max_num_seqs"), 128)
    gmu = _fnum(cfg.get("gpu_memory_utilization"), 0.9)
    chunked = bool(cfg.get("enable_chunked_prefill", False))
    pcache = bool(cfg.get("enable_prefix_caching", False))
    p95_in = _fnum(profile.get("p95_in_tokens"), 0.0)

    # R4: batched-token sweet spot for long-input workloads.
    if long_input:
        if mnbt == 2048:
            score += 3.0
        elif mnbt == 4096:
            score += 0.5
        elif mnbt == 1024:
            score -= 2.5
        elif mnbt >= 8192:
            score -= 1.0
        else:
            score -= 0.5
        # Reward batched-token cap that comfortably covers p95 input when
        # chunked prefill is on (no value_error, no wasted headroom).
        if chunked and p95_in > 0.0 and 2048 <= mnbt <= 4096:
            score += 0.3
    else:
        # Generic: prefer 2048-4096 band, penalize extremes.
        if 2048 <= mnbt <= 4096:
            score += 1.0
        elif mnbt < 1024:
            score -= 1.5
        elif mnbt > 8192:
            score -= 0.5

    # R5: max_num_seqs scaling. Short-output + high prefix share -> cheap to
    # raise concurrency because per-seq KV is bounded by the batched-token cap.
    if mns >= 512:
        score += 2.0
    elif mns >= 256:
        score += 1.5
    elif mns >= 128:
        score += 0.5
    elif mns >= 64:
        score += 0.0
    elif mns >= 32:
        score -= 1.0
    else:
        score -= 2.5

    # R6: gmu jitter preference - stay off the OOM cliff.
    if 0.80 <= gmu <= 0.84:
        score += 1.0
    elif gmu <= 0.88:
        score += 0.5
    elif gmu <= 0.90:
        score += 0.0
    else:
        # Should be filtered by R1/R2, but keep scoring monotone.
        score -= 3.0

    # R7: prefix caching is near-free upside at high prefix share.
    if pcache:
        score += 0.5
    elif prefix_share >= 0.6:
        score -= 0.5

    # Chunked prefill: strongly preferred for long inputs.
    if chunked:
        score += 0.8
    elif long_input:
        score -= 4.0  # hard-filter should already catch this

    return score


def _reason(cfg: Dict[str, Any], score: float) -> str:
    parts = ["gen2"]
    parts.append("mnbt=%d" % _inum(cfg.get("max_num_batched_tokens"), 0))
    parts.append("mns=%d" % _inum(cfg.get("max_num_seqs"), 0))
    parts.append("gmu=%.2f" % _fnum(cfg.get("gpu_memory_utilization"), 0.9))
    if cfg.get("enable_chunked_prefill"):
        parts.append("chunked")
    if cfg.get("enable_prefix_caching"):
        parts.append("pcache")
    parts.append("score=%.2f" % score)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def rank_and_filter(
    candidates: List[Dict[str, Any]],
    workload_profile: Dict[str, Any],
    history: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], float, str]]:
    """Rank candidate vLLM-Ascend configs; filter crash-prone shapes.

    Returns a list of ``(cfg, score, reason)`` sorted by score descending.
    Never raises; if every candidate is hard-rejected, falls back to
    syntactically-valid configs with a large negative score so the outer
    RSI loop still has something to explore.
    """
    _ = history  # reserved for future regret-weighted priors

    profile = workload_profile if isinstance(workload_profile, dict) else {}
    long_input = _is_long_input(profile)
    prefix_share = _fnum(profile.get("prefix_share_ratio"), 0.0)

    safe: List[Tuple[Dict[str, Any], float, str]] = []
    syntactic_only: List[Tuple[Dict[str, Any], float, str]] = []

    for cfg in candidates or []:
        if not isinstance(cfg, dict):
            continue

        # 1) syntactic validity (never trust the caller)
        try:
            ok, vreason = validate_config(cfg, allow_default_mem=True)
        except Exception:
            ok, vreason = False, "validate_exception"
        if not ok:
            continue

        # 2) hard crash filters
        try:
            crash = _hard_crash_reason(cfg, profile, long_input)
        except Exception:
            crash = "reject_internal"

        # 3) score + reason
        try:
            score = _rank_score(cfg, profile, long_input, prefix_share)
        except Exception:
            score = -10.0

        if crash:
            # Keep for fallback only; not promoted unless safe set is empty.
            syntactic_only.append(
                (cfg, score - 1000.0, "fallback:%s %s" % (crash, _reason(cfg, score)))
            )
            continue

        safe.append((cfg, score, _reason(cfg, score)))

    ranked = safe if safe else syntactic_only
    # Stable descending sort by score; cfg dicts may be unhashable so no set().
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked