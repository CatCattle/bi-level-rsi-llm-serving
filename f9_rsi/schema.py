"""Frozen data contracts & search space shared by Line A (Evaluator) and Line B (RSI Agent).

DO NOT mutate keys casually once Day 1 starts—both lines depend on this exact schema.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# 7 discrete, strongly-coupled knobs tuned for vLLM-Ascend (v0.30.0 / 910C 64GB HBM).
# Note: adjust `speculative_config` or `block_size` only if the Phy-ID 6 smoke test flags an unsupported CLI option.
SEARCH_SPACE: Dict[str, List[Any]] = {
    "max_num_batched_tokens": [512, 1024, 2048, 4096, 8192, 16384],
    "max_num_seqs": [16, 32, 64, 128, 256, 512],
    "gpu_memory_utilization": [0.75, 0.82, 0.88, 0.93, 0.96],
    "block_size": [16, 32, 64, 128],
    "enable_prefix_caching": [True, False],
    "enable_chunked_prefill": [True, False],
    "enforce_eager": [True, False],
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "max_num_batched_tokens": 2048,
    "max_num_seqs": 128,
    "gpu_memory_utilization": 0.90,
    "block_size": 16,
    "enable_prefix_caching": True,
    "enable_chunked_prefill": True,
    "enforce_eager": False,
}


def validate_config(cfg: Dict[str, Any], allow_default_mem: bool = False) -> Tuple[bool, str]:
    """Check that `cfg` contains all required keys and legal discrete values."""
    missing = [k for k in SEARCH_SPACE if k not in cfg]
    if missing:
        return False, f"Missing keys: {missing}"
    extra = [k for k in cfg if k not in SEARCH_SPACE]
    if extra:
        return False, f"Unexpected keys: {extra}"
    for k, allowed in SEARCH_SPACE.items():
        val = cfg[k]
        if allow_default_mem and k == "gpu_memory_utilization" and val == DEFAULT_CONFIG[k]:
            continue
        if val not in allowed:
            return False, f"Illegal value for {k}: {val!r} not in {allowed}"
    return True, "OK"


def canonical_config_hash(cfg: Dict[str, Any]) -> str:
    """Stable short hash for caching and deduplication."""
    ordered = {k: cfg[k] for k in sorted(SEARCH_SPACE.keys())}
    payload = json.dumps(ordered, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class WorkloadRequest:
    request_id: int
    arrival_offset_s: float
    prompt: str
    prompt_tokens_est: int
    max_tokens: int
    shared_prefix_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WorkloadRequest":
        return cls(**d)


@dataclass
class WorkloadProfile:
    workload_id: str
    description: str
    split: str  # "dev" or "sealed"
    num_requests: int
    duration_s: float
    arrival_qps: float
    mean_in_tokens: float
    p95_in_tokens: float
    mean_out_tokens: float
    p95_out_tokens: float
    prefix_share_ratio: float
    slo_ttft_ms: float
    slo_tpot_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WorkloadProfile":
        return cls(**d)


@dataclass
class EvalResult:
    workload_id: str
    split: str
    config: Dict[str, Any]
    config_hash: str
    status: str  # "OK", "CRASH_OOM", "CRASH_ERROR", "TIMEOUT"
    throughput_tok_s: float
    goodput_tok_s: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p50_tpot_ms: float
    p95_tpot_ms: float
    slo_met: bool
    fitness: float
    startup_s: float
    elapsed_s: float
    completed_requests: int
    failed_requests: int
    from_cache: bool = False
    error_msg: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EvalResult":
        return cls(**d)


def is_static_valid_vllm_v1(cfg: Dict[str, Any], max_model_len: int = 8192) -> Tuple[bool, str]:
    """Static engine compatibility check (shared by Safe-TPE / Static-Rules baselines)."""
    ok, msg = validate_config(cfg, allow_default_mem=True)
    if not ok:
        return False, msg
    if (not bool(cfg["enable_chunked_prefill"])) and int(cfg["max_num_batched_tokens"]) < max_model_len:
        return False, f"vLLM V1 requires max_num_batched_tokens >= {max_model_len} when enable_chunked_prefill=False"
    return True, "OK"


def compute_fitness(
    throughput_tok_s: float,
    p95_ttft_ms: float,
    p95_tpot_ms: float,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    status: str,
) -> Tuple[bool, float]:
    """Strictly hierarchical constrained objective:
        Feasible (> 0.0)  >  Infeasible Running (-1.0, 0.0)  >  Crash / Timeout (-2.0).

    Fixes P0-2: an OK-running config with high latency violation NEVER scores below a crash!
    """
    if status != "OK":
        return False, -2.0

    ttft_over = max(0.0, (p95_ttft_ms / max(slo_ttft_ms, 1e-6)) - 1.0)
    tpot_over = max(0.0, (p95_tpot_ms / max(slo_tpot_ms, 1e-6)) - 1.0)
    violation = ttft_over + tpot_over
    slo_met = violation == 0.0

    if slo_met:
        return True, round(float(throughput_tok_s), 4)

    # Strictly bounded in (-1.0, 0.0): preserves monotone gradient toward feasibility while staying > -2.0 (crash).
    bounded_penalty = -violation / (1.0 + violation)
    return False, round(bounded_penalty, 6)
