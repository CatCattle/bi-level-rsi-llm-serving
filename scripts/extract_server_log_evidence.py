"""Extract and verify sanitized server-log evidence for public reproducibility.

Because raw `results/**/server_logs/` files are excluded from version control,
this script supports two modes:
  - Default (extract): parses the local raw server logs (if present), validates
    completeness (57 A100 W5 OK graph logs; 4 Ascend 14B sealed logs), and
    writes `results/extracted_server_log_evidence.json`.
  - `--verify`: validates the committed/distributed JSON extract directly
    without requiring excluded raw server logs.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "results" / "extracted_server_log_evidence.json"


def extract_a100_graph_memory() -> Dict[str, Any]:
    cache_path = ROOT / "results" / "ext3_a100" / "eval_cache.jsonl"
    log_dir = ROOT / "results" / "ext3_a100" / "server_logs"
    recs = [
        json.loads(ln)
        for ln in cache_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    w5_graph_ok = [
        r
        for r in recs
        if r["workload_id"] == "W5_confirmatory"
        and r["status"] == "OK"
        and not r["config"]["enforce_eager"]
    ]
    samples: List[Dict[str, Any]] = []
    for r in w5_graph_ok:
        h = r["config_hash"]
        exact_log = log_dir / f"W5_confirmatory_dev_{h}.log"
        if not exact_log.exists():
            continue
        txt = exact_log.read_text(errors="ignore")
        m = re.search(r"Graph capturing finished in [0-9.]+ secs, took ([0-9.]+) GiB", txt)
        if m:
            samples.append(
                {
                    "config_hash": h,
                    "gmu": r["config"]["gpu_memory_utilization"],
                    "graph_mem_gib": float(m.group(1)),
                }
            )
    vals = [s["graph_mem_gib"] for s in samples]
    return {
        "n_ok_graph_w5_runs": len(w5_graph_ok),
        "n_logs_with_graph_mem": len(vals),
        "min_gib": min(vals) if vals else None,
        "median_gib": round(statistics.median(vals), 4) if vals else None,
        "max_gib": max(vals) if vals else None,
        "samples": samples,
    }


def extract_14b_sealed_kv() -> Dict[str, Any]:
    summary_path = ROOT / "results" / "conf_14b" / "baselines" / "ext1a_14b_baselines_summary.json"
    log_dir = ROOT / "results" / "conf_14b" / "baselines" / "server_logs"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sealed_map = summary.get("sealed", summary.get("sealed_verification", {}))

    hash_to_methods: Dict[str, List[str]] = {}
    for method, rec in sealed_map.items():
        h = rec.get("config_hash") or rec.get("best_config_hash")
        if not h and isinstance(rec.get("raw"), list) and rec["raw"]:
            h = rec["raw"][0].get("config_hash")
        if h:
            hash_to_methods.setdefault(h, []).append(method)

    entries: List[Dict[str, Any]] = []
    for lf in sorted(log_dir.glob("W5_14b_mixed_sealed_*.log")):
        txt = lf.read_text(errors="ignore")
        h = lf.stem.split("_")[-1]
        ckpt_m = re.search(r"Checkpoint size:\s*([0-9.]+)\s*GiB", txt)
        wt_gib_m = re.search(r"Actual usage:\s*([0-9.]+)\s*GiB\s+for weights", txt)
        kv_gib_m = re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", txt)
        kv_tok_m = re.search(r"NPU KV cache size:\s*([0-9,]+)\s*tokens", txt)
        gmu_m = re.search(r"Desired GPU memory utilization is \(([0-9.]+),", txt)
        waits = [int(x) for x in re.findall(r"Waiting:\s*(\d+)", txt)]
        entries.append(
            {
                "config_hash": h,
                "methods": hash_to_methods.get(h, []),
                "gmu": float(gmu_m.group(1)) if gmu_m else None,
                "checkpoint_size_gib": float(ckpt_m.group(1)) if ckpt_m else None,
                "actual_weights_usage_gib": float(wt_gib_m.group(1)) if wt_gib_m else None,
                "available_kv_cache_gib": float(kv_gib_m.group(1)) if kv_gib_m else None,
                "npu_kv_cache_tokens": int(kv_tok_m.group(1).replace(",", "")) if kv_tok_m else None,
                "max_waiting_requests": max(waits) if waits else None,
            }
        )
    return {"sealed_14b_entries": entries}


def verify_payload(payload: Dict[str, Any]) -> None:
    a100 = payload.get("a100_w5_cuda_graph_memory", {})
    samples = a100.get("samples", [])
    if not isinstance(samples, list) or len(samples) != 57:
        raise ValueError(f"Expected 57 A100 graph samples, got {len(samples) if isinstance(samples, list) else type(samples)}")
    hashes = {s.get("config_hash") for s in samples if s.get("config_hash")}
    if len(hashes) != 57:
        raise ValueError(f"Expected 57 unique A100 config hashes, got {len(hashes)}")
    values = [float(s["graph_mem_gib"]) for s in samples]
    observed = (min(values), round(statistics.median(values), 4), max(values))
    if observed != (0.09, 0.46, 0.53):
        raise ValueError(f"Recomputed A100 graph-memory stats {observed} != (0.09, 0.46, 0.53)")
    if (
        a100.get("n_logs_with_graph_mem") != 57
        or a100.get("min_gib") != observed[0]
        or a100.get("median_gib") != observed[1]
        or a100.get("max_gib") != observed[2]
    ):
        raise ValueError("Stored A100 summary fields do not match recomputed sample statistics")

    e14 = payload.get("ascend_14b_w5_sealed_kv", {}).get("sealed_14b_entries", [])
    if not isinstance(e14, list) or len(e14) != 4:
        raise ValueError(f"Expected 4 14B sealed entries, got {len(e14) if isinstance(e14, list) else type(e14)}")
    hashes14 = {e.get("config_hash") for e in e14 if e.get("config_hash")}
    if len(hashes14) != 4:
        raise ValueError(f"Expected 4 unique 14B config hashes, got {len(hashes14)}")
    for e in e14:
        for req in ("gmu", "checkpoint_size_gib", "actual_weights_usage_gib", "npu_kv_cache_tokens", "max_waiting_requests"):
            if e.get(req) is None:
                raise ValueError(f"Missing required field {req} in 14B entry {e.get('config_hash')}")
    by_method = {m: e for e in e14 for m in e.get("methods", [])}
    if by_method.get("14B_Default", {}).get("npu_kv_cache_tokens") != 149248:
        raise ValueError("Unexpected 14B_Default KV cache token count")
    if by_method.get("14B_Default", {}).get("max_waiting_requests") != 32:
        raise ValueError("Unexpected 14B_Default max waiting requests")
    if by_method.get("14B_Default", {}).get("actual_weights_usage_gib") != 27.54:
        raise ValueError("Unexpected 14B_Default actual weights usage GiB")
    if by_method.get("14B_Transfer7B_v4_ZeroLLM", {}).get("npu_kv_cache_tokens") != 98816:
        raise ValueError("Unexpected 14B_Transfer7B_v4_ZeroLLM KV cache token count")
    if by_method.get("14B_Transfer7B_v4_ZeroLLM", {}).get("max_waiting_requests") != 52:
        raise ValueError("Unexpected 14B_Transfer7B_v4_ZeroLLM max waiting requests")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract or verify sanitized server-log evidence.")
    parser.add_argument("--verify", action="store_true", help="Verify existing extracted JSON without requiring raw server logs.")
    args = parser.parse_args()

    if args.verify:
        if not OUT_PATH.exists():
            print(f"ERROR: Missing evidence file: {OUT_PATH}", file=sys.stderr)
            sys.exit(1)
        payload = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        try:
            verify_payload(payload)
        except (ValueError, KeyError, TypeError) as exc:
            print(f"ERROR: Evidence verification failed ({exc})", file=sys.stderr)
            sys.exit(1)
        print(f"VERIFIED OK: {OUT_PATH} (57 A100 graph samples [0.09, 0.46, 0.53] GiB; 4 14B sealed logs)")
        return

    payload = {
        "a100_w5_cuda_graph_memory": extract_a100_graph_memory(),
        "ascend_14b_w5_sealed_kv": extract_14b_sealed_kv(),
    }
    try:
        verify_payload(payload)
    except (ValueError, KeyError, TypeError) as exc:
        print(
            f"ERROR: Incomplete raw server logs ({exc}). Refusing to overwrite {OUT_PATH}. "
            f"Use `--verify` on public checkouts without raw server_logs/.",
            file=sys.stderr,
        )
        sys.exit(1)

    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote & verified sanitized server-log evidence to {OUT_PATH}")


if __name__ == "__main__":
    main()
