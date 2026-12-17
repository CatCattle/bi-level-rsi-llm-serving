"""Gen-0 baseline for the self-evolving candidate ranker & crash filter (Mutable RSI Module).

Outer-loop RSI rewrites copies of this file (rank_and_filter_v1.py .. v4.py)
and only promotes a new version if it passes the Replay Gate on historical real evaluations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from f9_rsi.schema import validate_config


def rank_and_filter(
    candidates: List[Dict[str, Any]],
    workload_profile: Dict[str, Any],
    history: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], float, str]]:
    """Gen-0: only filters syntactically illegal configs and assigns uniform score 0.0."""
    _ = workload_profile, history  # Unused in Gen-0 (no prior knowledge yet).
    ranked: List[Tuple[Dict[str, Any], float, str]] = []
    for cfg in candidates:
        ok, reason = validate_config(cfg, allow_default_mem=True)
        if ok:
            ranked.append((cfg, 0.0, "gen0_valid"))
    return ranked
