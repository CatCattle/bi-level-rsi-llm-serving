"""Gen-3 RSI ranker for vLLM-Ascend 910C.

Scope split (key change from gen-2):
  * LONG-INPUT family (mean_in>=1500 or p95_in>=2000): unchanged W2 priors.
  * DECODE-HEAVY family (short input, long output): new inverted gmu prior.
    On W4, gmu=0.75 dominates 0.82 dominates 0.88 (which breaks the 92ms
    TPOT SLO). Gen-2's universal R6 bonus for 0.80-0.84 was the direct
    cause of all three misrankings and is now scoped to long-input only.

Design contract:
  * stdlib + f9_rsi.schema.validate_config only.
  * Deterministic, exception-safe per-candidate (never raises to caller).
  * Hard crash filters first; syntactic fallback second.
  * Score is additive and monotone in evidence-supported knobs.
  * Runtime: O(len(candidates)), fixed work per candidate -> < 50ms.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from f9_rsi.schema import validate_config


# ---------------------------------------------------------------------------
# Workload shape detection
# ---------------------------------------------------------------------------

_LONG_MEAN_IN = 1500.0
_LONG_P95_IN = 2000.0

_DECODE_MEAN_OUT = 250.0
_DECODE_P95_OUT = 400.0
_DECODE_MAX_MEAN_IN = 600.0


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


def _is_decode_heavy(profile: Dict[str, Any]) -> bool:
    """Short prompt, long generation (reasoning / code gen)."""
    mean_in = _fnum(profile.get("mean_in_tokens"), 1e9)
    mean_out = _fnum(profile.get("mean_out_tokens"))
    p95_out = _fnum(profile.get("p95_out_tokens"))
    return (
        mean_out >= _DECODE_MEAN_OUT
        and p95_out >= _DECODE_P95_OUT
        and mean_in <= _DECODE_MAX_MEAN_IN
    )


# ---------------------------------------------------------------------------
# Hard crash filters
# ---------------------------------------------------------------------------

def _hard_crash_reason(cfg: Dict[str, Any],
                       profile: Dict[str, Any],
                       long_input: bool,
                       decode_heavy: bool) -> str:
    gmu = _fnum(cfg.get("gpu_memory_utilization"), 0.9)
    mnbt = _inum(cfg.get("max_num_batched_tokens"), 0)
    mns = _inum(cfg.get("max_num_seqs"), 0)
    block = _inum(cfg.get("block_size"), 16)
    chunked = bool(cfg.get("enable_chunked_prefill", False))
    p95_in = _fnum(profile.get("p95_in_tokens"), 0.0)

    # R1: long-input OOM cliff (W2 evidence).
    if long_input and gmu > 0.905:
        return "reject_oom_gmu_long_input"

    # R2: universal NPU headroom ceiling.
    if gmu > 0.92:
        return "reject_oom_gmu_global"

    # R9: decode-heavy hard ceiling. No observed crash at 0.88, but every
    # 0.88 run broke the TPOT SLO. Reject only past 0.90 to keep exploration
    # alive; 0.86-0.90 is a steep penalty (not a filter).
    if decode_heavy and gmu > 0.90:
        return "reject_decode_gmu_too_high"

    # R3: chunked prefill disabled + long p95 input -> value_error.
    if long_input and not chunked and mnbt < 8192:
        return "reject_value_error_no_chunked_prefill"

    # Defensive: p95 exceeds batched-token cap without chunked prefill.
    if not chunked and mnbt > 0 and p95_in > 0.0 and mnbt < p95_in:
        return "reject_value_error_max_len_exceeded"

    # Defensive pathological shapes.
    if mnbt <= 0 or mns <= 0:
        return "reject_degenerate_batch"
    if block not in (8, 16, 32, 64, 128):
        return "reject_block_size"

    return ""


# ---------------------------------------------------------------------------
# Additive scoring (higher = better)
# ---------------------------------------------------------------------------

def _score_decode(cfg: Dict[str, Any],
                  profile: Dict[str, Any],
                  prefix_share: float) -> float:
    """Decoder-dominated: gmu is the dominant lever (see R9/R10)."""
    score = 0.0

    gmu = _fnum(cfg.get("gpu_memory_utilization"), 0.9)
    mnbt = _inum(cfg.get("max_num_batched_tokens"), 2048)
    mns = _inum(cfg.get("max_num_seqs"), 128)
    block = _inum(cfg.get("block_size"), 16)
    chunked = bool(cfg.get("enable_chunked_prefill", False))
    pcache = bool(cfg.get("enable_prefix_caching", False))
    p95_out = _fnum(profile.get("p95_out_tokens"), 0.0)

    # R10 + R9: gmu ordering (dominant, steep).
    if 0.72 <= gmu < 0.79:
        score += 2.0
    elif 0.79 <= gmu <= 0.82:
        score += 0.8
    elif 0.82 < gmu <= 0.86:
        score += -0.8
    else:  # 0.86 < gmu <= 0.90 (above 0.90 is hard-rejected)
        score += -2.5

    # R11: mnbt band.
    if mnbt == 4096:
        score += 1.5
    elif mnbt == 2048:
        score += 1.0
    elif mnbt >= 8192:
        score += 0.4
    elif mnbt == 1024:
        score -= 2.0
    else:
        score += -0.4

    # R11 cont.: block_size. Long decode punishes 64 at high gmu.
    if block == 16:
        score += 0.5
    elif block == 32:
        score += 0.3
    elif block == 64:
        score -= 1.0 if gmu >= 0.84 else 0.6
    elif block == 128:
        score -= 1.2
    else:  # 8
        score -= 0.2

    # R12: mns scaling (mild; do not overpower gmu prior).
    if mns >= 512:
        score += 1.5
    elif mns >= 256:
        score += 1.0
    elif mns >= 128:
        score += 0.0
    elif mns >= 64:
        score -= 0.8
    else:
        score -= 2.0

    # Long output -> chunked prefill still helps prefill batching headroom.
    if chunked:
        score += 0.5
    elif p95_out >= _DECODE_P95_OUT and mnbt < 4096:
        score -= 1.0

    if pcache:
        score += 0.3
    elif prefix_share >= 0.6:
        score -= 0.5

    return score


def _score_long_input(cfg: Dict[str, Any],
                      profile: Dict[str, Any],
                      prefix_share: float) -> float:
    """W2 long-prefix priors, close to gen-2."""
    score = 0.0

    mnbt = _inum(cfg.get("max_num_batched_tokens"), 2048)
    mns = _inum(cfg.get("max_num_seqs"), 128)
    gmu = _fnum(cfg.get("gpu_memory_utilization"), 0.9)
    chunked = bool(cfg.get("enable_chunked_prefill", False))
    pcache = bool(cfg.get("enable_prefix_caching", False))
    p95_in = _fnum(profile.get("p95_in_tokens"), 0.0)

    # R4: mnbt sweet spot.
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
    if chunked and p95_in > 0.0 and 2048 <= mnbt <= 4096:
        score += 0.3

    # R5: seqs.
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

    # R6: gmu jitter strip (LONG-INPUT ONLY, this is the fix).
    if 0.80 <= gmu <= 0.84:
        score += 1.0
    elif gmu <= 0.88:
        score += 0.5
    elif gmu <= 0.90:
        score += 0.0
    else:
        score -= 3.0

    if pcache:
        score += 0.5
    elif prefix_share >= 0.6:
        score -= 0.5

    if chunked:
        score += 0.8
    else:
        score -= 4.0

    return score


def _score_generic(cfg: Dict[str, Any],
                   prefix_share: float) -> float:
    """Fallback for workloads that are neither long-input nor decode-heavy."""
    score = 0.0
    mnbt = _inum(cfg.get("max_num_batched_tokens"), 2048)
    mns = _inum(cfg.get("max_num_seqs"), 128)
    gmu = _fnum(cfg.get("gpu_memory_utilization"), 0.9)

    if 2048 <= mnbt <= 4096:
        score += 1.0
    elif mnbt < 1024:
        score -= 1.5
    elif mnbt > 8192:
        score -= 0.5

    if mns >= 256:
        score += 0.8
    elif mns < 32:
        score -= 0.8

    if gmu <= 0.84:
        score += 0.5
    elif gmu > 0.88:
        score -= 1.5

    if cfg.get("enable_prefix_caching"):
        score += 0.3
    elif prefix_share >= 0.6:
        score -= 0.3
    if cfg.get("enable_chunked_prefill"):
        score += 0.3
    return score


def _reason(cfg: Dict[str, Any], score: float, family: str) -> str:
    parts = ["gen3", family]
    parts.append("mnbt=%d" % _inum(cfg.get("max_num_batched_tokens"), 0))
    parts.append("mns=%d" % _inum(cfg.get("max_num_seqs"), 0))
    parts.append("gmu=%.2f" % _fnum(cfg.get("gpu_memory_utilization"), 0.9))
    parts.append("block=%d" % _inum(cfg.get("block_size"), 0))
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
    """Rank candidate vLLM-Ascend configs; filter crash-prone shapes."""
    _ = history  # reserved for future regret-weighted priors

    profile = workload_profile if isinstance(workload_profile, dict) else {}
    long_input = _is_long_input(profile)
    decode_heavy = (not long_input) and _is_decode_heavy(profile)
    prefix_share = _fnum(profile.get("prefix_share_ratio"), 0.0)

    if long_input:
        family = "long"
    elif decode_heavy:
        family = "decode"
    else:
        family = "generic"

    safe: List[Tuple[Dict[str, Any], float, str]] = []
    syntactic_only: List[Tuple[Dict[str, Any], float, str]] = []

    for cfg in candidates or []:
        if not isinstance(cfg, dict):
            continue

        # 1) syntactic validity
        try:
            ok, _vreason = validate_config(cfg, allow_default_mem=True)
        except Exception:
            ok = False
        if not ok:
            continue

        # 2) hard crash filters
        try:
            crash = _hard_crash_reason(cfg, profile, long_input, decode_heavy)
        except Exception:
            crash = "reject_internal"

        # 3) score
        try:
            if family == "long":
                score = _score_long_input(cfg, profile, prefix_share)
            elif family == "decode":
                score = _score_decode(cfg, profile, prefix_share)
            else:
                score = _score_generic(cfg, prefix_share)
        except Exception:
            score = -10.0

        if crash:
            syntactic_only.append(
                (cfg, score - 1000.0,
                 "fallback:%s %s" % (crash, _reason(cfg, score, family)))
            )
            continue

        safe.append((cfg, score, _reason(cfg, score, family)))

    ranked = safe if safe else syntactic_only
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked