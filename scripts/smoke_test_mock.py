"""Day 1 end-to-end local verification (zero GPU/NPU required)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from f9_rsi.evaluator import MockEvaluator
from f9_rsi.rank_and_filter_v0 import rank_and_filter
from f9_rsi.schema import DEFAULT_CONFIG
from f9_rsi.workloads import generate_all_workloads, load_workload


def main() -> None:
    wl_dir = str(ROOT / "data" / "workloads")
    cache_path = str(ROOT / "results" / "mock_eval_cache.jsonl")
    if os.path.exists(cache_path):
        os.remove(cache_path)

    print("1. Generating W1..W5 (dev + sealed)...")
    generate_all_workloads(wl_dir, base_seed=2026)

    ev = MockEvaluator(workloads_dir=wl_dir, cache_path=cache_path)
    _, prof = load_workload(wl_dir, "W5_mixed_target", split="dev")

    candidates = [
        dict(DEFAULT_CONFIG),
        {
            "max_num_batched_tokens": 512,
            "max_num_seqs": 64,
            "gpu_memory_utilization": 0.88,
            "block_size": 16,
            "enable_prefix_caching": True,
            "enable_chunked_prefill": True,
            "enforce_eager": False,
        },
        {
            "max_num_batched_tokens": 16384,
            "max_num_seqs": 512,
            "gpu_memory_utilization": 0.96,
            "block_size": 128,
            "enable_prefix_caching": False,
            "enable_chunked_prefill": False,
            "enforce_eager": False,
        },
    ]

    print("\n2. Testing Gen-0 rank_and_filter...")
    ranked = rank_and_filter(candidates, prof.to_dict(), history=[])
    assert len(ranked) == 3, f"Expected 3 valid candidates, got {len(ranked)}"

    print("\n3. Evaluating 3 contrasting configs on W5_mixed_target (dev):")
    for idx, (cfg, score, tag) in enumerate(ranked):
        res = ev.evaluate(cfg, "W5_mixed_target", split="dev")
        print(
            f"   [{idx}] status={res.status:10s} | slo_met={str(res.slo_met):5s} | "
            f"tput={res.throughput_tok_s:7.1f} tok/s | p95_ttft={res.p95_ttft_ms:6.1f}ms | "
            f"p95_tpot={res.p95_tpot_ms:5.1f}ms | fitness={res.fitness:8.2f}"
        )

    # Verify cache hit
    cached = ev.evaluate(candidates[0], "W5_mixed_target", split="dev")
    assert cached.from_cache, "Expected cache hit on repeat dev evaluation!"
    print("\n4. Cache hit verified successfully. Day 1 skeleton is ready!")


if __name__ == "__main__":
    main()
