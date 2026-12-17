"""Deterministic generator for W1..W5 heterogeneous serving workloads (dev + sealed).

Usage:
    python3 -m f9_rsi.workloads --out-dir data/workloads
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

from f9_rsi.schema import WorkloadProfile, WorkloadRequest


# Deterministic token-like vocabulary so prompt token counts stay predictable across tokenizers.
_VOCAB = [
    "system", "latency", "throughput", "memory", "cache", "schedule", "batch",
    "prefill", "decode", "context", "attention", "tensor", "matrix", "stream",
    "pipeline", "request", "serving", "cluster", "compute", "bandwidth", "kernel",
    "vector", "block", "prefix", "routing", "window", "budget", "metric", "trace",
]


def _make_text(rng: random.Random, approx_tokens: int, prefix_tag: str = "") -> str:
    words = [rng.choice(_VOCAB) for _ in range(max(4, approx_tokens))]
    body = " ".join(words)
    return f"{prefix_tag}{body}\nAnswer concisely:"


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(math.ceil(p / 100.0 * len(xs))) - 1))
    return float(xs[idx])


# Five heterogeneous workload specs pressurized to the real Ascend 910C (Qwen2.5-7B-Instruct BF16) saturation knee:
# W1..W4 for outer-loop RSI evolution, W5 as held-out target.
WORKLOAD_SPECS: Dict[str, Dict] = {
    "W1_short_bursty": {
        "description": "Short-input, short-output high-QPS bursty chat traffic (Host/batch-bound)",
        "dev_duration_s": 22.0,
        "sealed_duration_s": 45.0,
        "qps": 36.0,
        "burst_factor": 1.6,
        "in_range": (48, 192),
        "out_range": (32, 96),
        "prefix_share_ratio": 0.10,
        "num_shared_prefixes": 2,
        "shared_prefix_tokens": 32,
        "slo_ttft_ms": 1000.0,
        "slo_tpot_ms": 130.0,
    },
    "W2_long_rag_prefix": {
        "description": "Long-input, short-output RAG/Agent traffic with heavy shared system prefix",
        "dev_duration_s": 24.0,
        "sealed_duration_s": 48.0,
        "qps": 8.0,
        "burst_factor": 1.1,
        "in_range": (1500, 3200),
        "out_range": (48, 128),
        "prefix_share_ratio": 0.80,
        "num_shared_prefixes": 4,
        "shared_prefix_tokens": 1400,
        "slo_ttft_ms": 4500.0,
        "slo_tpot_ms": 230.0,
    },
    "W3_long_isolated": {
        "description": "Long-input, short-output independent document summarization (no shared prefix)",
        "dev_duration_s": 24.0,
        "sealed_duration_s": 48.0,
        "qps": 6.0,
        "burst_factor": 1.0,
        "in_range": (1800, 4096),
        "out_range": (64, 160),
        "prefix_share_ratio": 0.0,
        "num_shared_prefixes": 0,
        "shared_prefix_tokens": 0,
        "slo_ttft_ms": 9000.0,
        "slo_tpot_ms": 310.0,
    },
    "W4_decode_heavy": {
        "description": "Short-input, long-output decode-heavy reasoning/code generation",
        "dev_duration_s": 24.0,
        "sealed_duration_s": 48.0,
        "qps": 5.5,
        "burst_factor": 1.0,
        "in_range": (96, 384),
        "out_range": (256, 512),
        "prefix_share_ratio": 0.25,
        "num_shared_prefixes": 2,
        "shared_prefix_tokens": 96,
        "slo_ttft_ms": 500.0,
        "slo_tpot_ms": 92.0,
    },
    "W5_mixed_target": {
        "description": "Held-out mixed production workload (bimodal short+long, high QPS knee, partial prefix)",
        "dev_duration_s": 24.0,
        "sealed_duration_s": 48.0,
        "qps": 9.0,
        "burst_factor": 1.3,
        "in_range": (128, 2800),
        "out_range": (48, 220),
        "prefix_share_ratio": 0.45,
        "num_shared_prefixes": 4,
        "shared_prefix_tokens": 600,
        "bimodal": True,
        "slo_ttft_ms": 1200.0,
        "slo_tpot_ms": 152.0,
    },
    # Cross-model scale workloads calibrated for Qwen2.5-14B-Instruct BF16 (~28GB weights on 64GB 910C)
    "W4_14b_decode": {
        "description": "14B adaptation decode-heavy workload (short input, long output, 3.0 QPS)",
        "dev_duration_s": 24.0,
        "sealed_duration_s": 48.0,
        "qps": 3.0,
        "burst_factor": 1.0,
        "in_range": (96, 384),
        "out_range": (256, 512),
        "prefix_share_ratio": 0.25,
        "num_shared_prefixes": 2,
        "shared_prefix_tokens": 96,
        "slo_ttft_ms": 900.0,
        "slo_tpot_ms": 180.0,
    },
    "W5_14b_mixed": {
        "description": "14B held-out mixed target workload (bimodal short+long, 5.0 QPS knee)",
        "dev_duration_s": 24.0,
        "sealed_duration_s": 48.0,
        "qps": 5.0,
        "burst_factor": 1.3,
        "in_range": (128, 2800),
        "out_range": (48, 220),
        "prefix_share_ratio": 0.45,
        "num_shared_prefixes": 4,
        "shared_prefix_tokens": 600,
        "bimodal": True,
        "slo_ttft_ms": 2200.0,
        "slo_tpot_ms": 260.0,
    },
    # Confirmatory unseen workloads (never used for SLO calibration or Phase-1 training)
    # exact_rate=True guarantees sealed split actually achieves +10% higher realized QPS than dev!
    "W5_confirmatory": {
        "description": "Pre-registered confirmatory mixed workload (fresh independent trace, exact +10% sealed stress)",
        "dev_duration_s": 24.0,
        "sealed_duration_s": 48.0,
        "qps": 9.8,
        "burst_factor": 1.25,
        "in_range": (128, 2800),
        "out_range": (48, 220),
        "prefix_share_ratio": 0.45,
        "num_shared_prefixes": 4,
        "shared_prefix_tokens": 600,
        "bimodal": True,
        "exact_rate": True,
        "slo_ttft_ms": 1200.0,
        "slo_tpot_ms": 152.0,
    },
    "W6_unseen_decode": {
        "description": "Truly unseen decode-heavy workload (triggers v4 decode branch where v4 != v2)",
        "dev_duration_s": 24.0,
        "sealed_duration_s": 48.0,
        "qps": 5.8,
        "burst_factor": 1.0,
        "in_range": (120, 420),
        "out_range": (280, 512),
        "prefix_share_ratio": 0.20,
        "num_shared_prefixes": 2,
        "shared_prefix_tokens": 96,
        "exact_rate": True,
        "slo_ttft_ms": 600.0,
        "slo_tpot_ms": 96.0,
    },
}


def generate_split(
    workload_id: str,
    spec: Dict,
    split: str,
    seed: int,
) -> Tuple[List[WorkloadRequest], WorkloadProfile]:
    rng = random.Random(seed)
    duration_s = float(spec["dev_duration_s"] if split == "dev" else spec["sealed_duration_s"])
    # Sealed split adds +10% target QPS stress (for exact_rate=True, request count is fixed so realized QPS is exact).
    target_qps = float(spec["qps"]) * (1.10 if split == "sealed" else 1.0)
    qps = target_qps

    shared_prefixes: List[Tuple[str, str, int]] = []
    for pid in range(spec["num_shared_prefixes"]):
        ptok = int(spec["shared_prefix_tokens"])
        ptxt = _make_text(rng, ptok, prefix_tag=f"[SHARED_DOC_{workload_id}_{pid}] ")
        shared_prefixes.append((f"pfx_{pid}", ptxt, ptok))

    requests: List[WorkloadRequest] = []
    burst_factor = float(spec.get("burst_factor", 1.0))

    if spec.get("exact_rate", False):
        # P0-7 fix: generate exact target count N = round(target_qps * duration_s) with Poisson-modulated
        # arrival offsets rescaled cleanly into [0, duration_s), guaranteeing realized sealed QPS == +10% dev QPS!
        n_target = max(10, int(round(target_qps * duration_s)))
        raw_offsets: List[float] = []
        t = 0.0
        for i in range(n_target):
            phase_mult = burst_factor if ((i // max(1, n_target // 6)) % 2 == 0) else (1.0 / burst_factor)
            t += rng.expovariate(max(0.2, target_qps * phase_mult))
            raw_offsets.append(t)
        scale = (duration_s * 0.995) / max(raw_offsets[-1], 1e-6)
        offsets = [round(x * scale, 4) for x in raw_offsets]
    else:
        offsets = []
        t = 0.0
        while t < duration_s:
            phase_mult = burst_factor if (int(t // 5.0) % 2 == 0) else (1.0 / burst_factor)
            rate = max(0.2, qps * phase_mult)
            t += rng.expovariate(rate)
            if t >= duration_s:
                break
            offsets.append(round(t, 4))

    for req_id, arrival_t in enumerate(offsets):
        if spec.get("bimodal", False):
            if rng.random() < 0.65:
                in_tok = rng.randint(64, 256)
                out_tok = rng.randint(48, 128)
            else:
                in_tok = rng.randint(1200, 2800)
                out_tok = rng.randint(96, 220)
        else:
            in_tok = rng.randint(*spec["in_range"])
            out_tok = rng.randint(*spec["out_range"])

        use_prefix = (
            shared_prefixes
            and rng.random() < float(spec["prefix_share_ratio"])
            and in_tok > int(spec["shared_prefix_tokens"])
        )
        if use_prefix:
            pfx_id, pfx_text, pfx_tok = rng.choice(shared_prefixes)
            rem = max(16, in_tok - pfx_tok)
            prompt = pfx_text + "\n" + _make_text(rng, rem, prefix_tag=f"[Q{req_id}] ")
        else:
            pfx_id = None
            prompt = _make_text(rng, in_tok, prefix_tag=f"[Q{req_id}] ")

        requests.append(
            WorkloadRequest(
                request_id=req_id,
                arrival_offset_s=arrival_t,
                prompt=prompt,
                prompt_tokens_est=in_tok,
                max_tokens=out_tok,
                shared_prefix_id=pfx_id,
            )
        )

    in_lens = [float(r.prompt_tokens_est) for r in requests]
    out_lens = [float(r.max_tokens) for r in requests]
    share_actual = (
        sum(1 for r in requests if r.shared_prefix_id is not None) / max(1, len(requests))
    )

    profile = WorkloadProfile(
        workload_id=workload_id,
        description=spec["description"],
        split=split,
        num_requests=len(requests),
        duration_s=duration_s,
        arrival_qps=round(len(requests) / max(duration_s, 1e-6), 3),
        mean_in_tokens=round(sum(in_lens) / max(1, len(in_lens)), 1),
        p95_in_tokens=round(_percentile(in_lens, 95.0), 1),
        mean_out_tokens=round(sum(out_lens) / max(1, len(out_lens)), 1),
        p95_out_tokens=round(_percentile(out_lens, 95.0), 1),
        prefix_share_ratio=round(share_actual, 3),
        slo_ttft_ms=float(spec["slo_ttft_ms"]),
        slo_tpot_ms=float(spec["slo_tpot_ms"]),
    )
    return requests, profile


def generate_all_workloads(out_dir: str, base_seed: int = 2026) -> Dict[str, Dict[str, WorkloadProfile]]:
    root = Path(out_dir)
    (root / "dev").mkdir(parents=True, exist_ok=True)
    (root / "sealed").mkdir(parents=True, exist_ok=True)

    profiles_summary: Dict[str, Dict[str, Dict]] = {"dev": {}, "sealed": {}}
    result: Dict[str, Dict[str, WorkloadProfile]] = {"dev": {}, "sealed": {}}

    for idx, (wid, spec) in enumerate(WORKLOAD_SPECS.items()):
        for split, offset in (("dev", 100), ("sealed", 9000)):
            reqs, prof = generate_split(wid, spec, split, seed=base_seed + idx * 31 + offset)
            trace_path = root / split / f"{wid}.jsonl"
            with trace_path.open("w", encoding="utf-8") as f:
                for r in reqs:
                    f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
            profiles_summary[split][wid] = prof.to_dict()
            result[split][wid] = prof

    for split in ("dev", "sealed"):
        prof_path = root / split / "profiles.json"
        with prof_path.open("w", encoding="utf-8") as f:
            json.dump(profiles_summary[split], f, indent=2, ensure_ascii=False)

    return result


def load_workload(workloads_dir: str, workload_id: str, split: str = "dev") -> Tuple[List[WorkloadRequest], WorkloadProfile]:
    root = Path(workloads_dir) / split
    with (root / "profiles.json").open("r", encoding="utf-8") as f:
        profiles = json.load(f)
    profile = WorkloadProfile.from_dict(profiles[workload_id])
    requests: List[WorkloadRequest] = []
    with (root / f"{workload_id}.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                requests.append(WorkloadRequest.from_dict(json.loads(line)))
    return requests, profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate W1..W5 dev and sealed workloads.")
    parser.add_argument("--out-dir", type=str, default="data/workloads")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    res = generate_all_workloads(args.out_dir, base_seed=args.seed)
    print(f"Generated workloads in {os.path.abspath(args.out_dir)}:")
    for wid, prof in res["dev"].items():
        s_prof = res["sealed"][wid]
        print(
            f"  - {wid:20s} | dev: {prof.num_requests:4d} reqs ({prof.arrival_qps:5.2f} qps, "
            f"in={prof.mean_in_tokens:6.1f}, out={prof.mean_out_tokens:5.1f}, pfx={prof.prefix_share_ratio:.2f}) "
            f"| sealed: {s_prof.num_requests:4d} reqs"
        )


if __name__ == "__main__":
    main()
