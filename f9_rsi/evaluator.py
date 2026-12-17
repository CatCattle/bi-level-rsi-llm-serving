"""Immutable Evaluator Layer: EvalCache, MockEvaluator (local dev), and VLLMAscendEvaluator (910C).

Architecture rule: the RSI Agent NEVER edits this file.
"""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import math
import os
import random
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from f9_rsi.schema import (
    EvalResult,
    WorkloadProfile,
    WorkloadRequest,
    canonical_config_hash,
    compute_fitness,
    validate_config,
)
from f9_rsi.workloads import load_workload


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(math.ceil(p / 100.0 * len(xs))) - 1))
    return float(xs[idx])


class EvalCache:
    """Append-only JSONL cache keyed by (workload_id, split, config_hash)."""

    def __init__(self, cache_path: str) -> None:
        self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._store: Dict[Tuple[str, str, str], EvalResult] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        rec = EvalResult.from_dict(json.loads(line))
                        self._store[(rec.workload_id, rec.split, rec.config_hash)] = rec
                    except Exception:
                        continue

    def get(self, workload_id: str, split: str, config_hash: str) -> Optional[EvalResult]:
        rec = self._store.get((workload_id, split, config_hash))
        if rec is None:
            return None
        cloned = EvalResult.from_dict(rec.to_dict())
        cloned.from_cache = True
        return cloned

    def put(self, result: EvalResult) -> None:
        key = (result.workload_id, result.split, result.config_hash)
        self._store[key] = result
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")


class BaseEvaluator:
    def evaluate(
        self,
        config: Dict[str, Any],
        workload_id: str,
        split: str = "dev",
        bypass_cache: bool = False,
    ) -> EvalResult:
        raise NotImplementedError


class MockEvaluator(BaseEvaluator):
    """Fast local physics-inspired simulator for Line B to develop & test RSI loops without NPU."""

    def __init__(
        self,
        workloads_dir: str,
        cache_path: Optional[str] = None,
        noise_std: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.workloads_dir = workloads_dir
        self.cache = EvalCache(cache_path) if cache_path else None
        self.noise_std = noise_std
        self.rng = random.Random(seed)

    def evaluate(
        self,
        config: Dict[str, Any],
        workload_id: str,
        split: str = "dev",
        bypass_cache: bool = False,
    ) -> EvalResult:
        ok, msg = validate_config(config, allow_default_mem=True)
        chash = canonical_config_hash(config)
        if not ok:
            return EvalResult(
                workload_id=workload_id,
                split=split,
                config=dict(config),
                config_hash=chash,
                status="CRASH_ERROR",
                throughput_tok_s=0.0,
                goodput_tok_s=0.0,
                p50_ttft_ms=0.0,
                p95_ttft_ms=0.0,
                p50_tpot_ms=0.0,
                p95_tpot_ms=0.0,
                slo_met=False,
                fitness=-2.0,
                startup_s=0.0,
                elapsed_s=0.01,
                completed_requests=0,
                failed_requests=0,
                error_msg=msg,
            )

        if self.cache and not bypass_cache and split == "dev":
            cached = self.cache.get(workload_id, split, chash)
            if cached is not None:
                _, prof = load_workload(self.workloads_dir, workload_id, split=split)
                slo_met, fitness = compute_fitness(
                    throughput_tok_s=cached.throughput_tok_s,
                    p95_ttft_ms=cached.p95_ttft_ms,
                    p95_tpot_ms=cached.p95_tpot_ms,
                    slo_ttft_ms=prof.slo_ttft_ms,
                    slo_tpot_ms=prof.slo_tpot_ms,
                    status=cached.status,
                )
                cached.slo_met = slo_met
                cached.fitness = fitness
                return cached

        reqs, prof = load_workload(self.workloads_dir, workload_id, split=split)

        # Simulate realistic 910C memory & graph-mode failure boundaries.
        mem_u = float(config["gpu_memory_utilization"])
        seqs = int(config["max_num_seqs"])
        btok = int(config["max_num_batched_tokens"])
        eager = bool(config["enforce_eager"])
        pfx = bool(config["enable_prefix_caching"])
        chunked = bool(config["enable_chunked_prefill"])
        bsize = int(config["block_size"])

        # OOM boundary: aggressive mem_u + large batch/graph capture + long context (tighter on sealed).
        sealed_pressure = 1.12 if split == "sealed" else 1.0
        oom_risk = (
            (mem_u - 0.85) * 8.0
            + (btok / 16384.0) * 0.45
            + (seqs / 512.0) * 0.35
            + (0.25 if not eager else -0.15)
            + (prof.p95_in_tokens / 4096.0) * 0.30
        ) * sealed_pressure
        if mem_u >= 0.96 and oom_risk > 1.35:
            res = EvalResult(
                workload_id=workload_id,
                split=split,
                config=dict(config),
                config_hash=chash,
                status="CRASH_OOM",
                throughput_tok_s=0.0,
                goodput_tok_s=0.0,
                p50_ttft_ms=0.0,
                p95_ttft_ms=0.0,
                p50_tpot_ms=0.0,
                p95_tpot_ms=0.0,
                slo_met=False,
                fitness=-2.0,
                startup_s=12.0,
                elapsed_s=15.0,
                completed_requests=0,
                failed_requests=len(reqs),
                error_msg="Simulated HBM OOM / ACLGraph capture memory overflow",
            )
            if self.cache and split == "dev":
                self.cache.put(res)
            return res

        # Simulate latency/throughput trade-offs across workloads.
        noise = 1.0 + self.rng.gauss(0.0, self.noise_std)
        kv_headroom = max(0.25, (mem_u - 0.60) / 0.35)

        # Prefix caching helps strongly when prefix_share_ratio > 0.3, slight overhead otherwise.
        pfx_ttft_mult = (1.0 - 0.55 * prof.prefix_share_ratio) if pfx else 1.0
        pfx_tput_mult = (1.0 + 0.35 * prof.prefix_share_ratio) if pfx else 1.0
        if pfx and prof.prefix_share_ratio < 0.05:
            pfx_tput_mult = 0.94

        # Graph mode (enforce_eager=False) cuts decode overhead in low/mid concurrency, hurts dynamic long bursts.
        eager_tpot_mult = 1.22 if eager else (0.86 if prof.arrival_qps < 10 else 0.96)
        chunk_ttft_mult = 0.78 if (chunked and prof.p95_in_tokens > 1000) else (1.15 if not chunked and prof.p95_in_tokens > 1000 else 1.0)
        bsize_mult = 1.0 if bsize in (16, 32) else (0.95 if prof.mean_in_tokens < 400 else 1.04)

        p95_ttft_ms = (
            (80.0 + 0.14 * prof.p95_in_tokens + 0.022 * btok)
            * pfx_ttft_mult
            * chunk_ttft_mult
            * (1.0 + 0.25 * max(0.0, prof.arrival_qps / max(1.0, seqs / 16.0) - 1.0))
            / max(0.65, kv_headroom)
            * noise
        )
        p95_tpot_ms = (
            (13.0 + 0.032 * seqs + 0.0012 * btok)
            * eager_tpot_mult
            / max(0.65, kv_headroom)
            * noise
        )
        throughput = (
            (420.0 + 260.0 * math.log2(max(2, seqs) / 8.0) + 120.0 * math.log2(max(512, btok) / 256.0))
            * kv_headroom
            * pfx_tput_mult
            * bsize_mult
            * (0.88 if eager else 1.05)
            * noise
        )

        slo_met, fitness = compute_fitness(
            throughput_tok_s=throughput,
            p95_ttft_ms=p95_ttft_ms,
            p95_tpot_ms=p95_tpot_ms,
            slo_ttft_ms=prof.slo_ttft_ms,
            slo_tpot_ms=prof.slo_tpot_ms,
            status="OK",
        )
        res = EvalResult(
            workload_id=workload_id,
            split=split,
            config=dict(config),
            config_hash=chash,
            status="OK",
            throughput_tok_s=round(throughput, 2),
            goodput_tok_s=round(throughput if slo_met else throughput * 0.4, 2),
            p50_ttft_ms=round(p95_ttft_ms * 0.62, 2),
            p95_ttft_ms=round(p95_ttft_ms, 2),
            p50_tpot_ms=round(p95_tpot_ms * 0.75, 2),
            p95_tpot_ms=round(p95_tpot_ms, 2),
            slo_met=slo_met,
            fitness=fitness,
            startup_s=0.01,
            elapsed_s=0.02,
            completed_requests=len(reqs),
            failed_requests=0,
        )
        if self.cache and split == "dev":
            self.cache.put(res)
        return res


class VLLMAscendEvaluator(BaseEvaluator):
    """Real vLLM-Ascend evaluator meant to run inside the vllm-ascend container on 910C.

    Guarantees:
    - Process-group isolation (`start_new_session=True` + `os.killpg` in `finally`).
    - Zero third-party HTTP dependencies (uses stdlib `http.client` streaming SSE).
    - Fast failure detection on OOM / startup crash / timeout.
    """

    def __init__(
        self,
        model_path: str,
        workloads_dir: str,
        port: int = 18006,
        served_model_name: str = "llama3-8b",
        cache_path: Optional[str] = "results/eval_cache.jsonl",
        log_dir: str = "results/server_logs",
        startup_timeout_s: int = 180,
        warmup_requests: int = 8,
        max_model_len: int = 8192,
    ) -> None:
        self.model_path = model_path
        self.workloads_dir = workloads_dir
        self.port = port
        self.served_model_name = served_model_name
        self.cache = EvalCache(cache_path) if cache_path else None
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.startup_timeout_s = startup_timeout_s
        self.warmup_requests = warmup_requests
        self.max_model_len = max_model_len
        self._no_prefix_flag, self._no_chunked_flag = self._detect_bool_neg_flags()

    @staticmethod
    def _detect_bool_neg_flags() -> Tuple[str, str]:
        """Auto-detect vLLM boolean negation CLI flags across v0.30 (--no-enable-*) and v0.35+ (--disable-*)."""
        no_prefix = "--no-enable-prefix-caching"
        no_chunked = "--no-enable-chunked-prefill"
        try:
            out = subprocess.run(
                ["vllm", "serve", "--help=all"],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
            if "--disable-prefix-caching" in out and "--no-enable-prefix-caching" not in out:
                no_prefix = "--disable-prefix-caching"
            if "--disable-chunked-prefill" in out and "--no-enable-chunked-prefill" not in out:
                no_chunked = "--disable-chunked-prefill"
        except Exception:
            pass
        return no_prefix, no_chunked

    def _build_cmd(self, config: Dict[str, Any]) -> List[str]:
        cmd = [
            "vllm",
            "serve",
            self.model_path,
            "--served-model-name",
            self.served_model_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--max-model-len",
            str(self.max_model_len),
            "--max-num-batched-tokens",
            str(config["max_num_batched_tokens"]),
            "--max-num-seqs",
            str(config["max_num_seqs"]),
            "--gpu-memory-utilization",
            str(config["gpu_memory_utilization"]),
            "--block-size",
            str(config["block_size"]),
        ]
        if config["enable_prefix_caching"]:
            cmd.append("--enable-prefix-caching")
        else:
            cmd.append(self._no_prefix_flag)

        if config["enable_chunked_prefill"]:
            cmd.append("--enable-chunked-prefill")
        else:
            cmd.append(self._no_chunked_flag)

        if config["enforce_eager"]:
            cmd.append("--enforce-eager")
        return cmd

    def _kill_proc_group(self, proc: Optional[subprocess.Popen]) -> None:
        if proc is None:
            return
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGKILL)
                proc.wait(timeout=5)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _health_ok(self) -> bool:
        conn = None
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            return resp.status == 200
        except Exception:
            return False
        finally:
            if conn:
                conn.close()

    def _send_streaming_request(self, req: WorkloadRequest, scheduled_t: Optional[float] = None) -> Dict[str, Any]:
        payload = json.dumps(
            {
                "model": self.served_model_name,
                "prompt": req.prompt,
                "max_tokens": req.max_tokens,
                "temperature": 0.0,
                "ignore_eos": True,
                "stream": True,
            }
        )
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120.0)
        t_dispatch = time.perf_counter()
        dispatch_lag_ms = max(0.0, (t_dispatch - scheduled_t) * 1000.0) if scheduled_t is not None else 0.0
        t_first: Optional[float] = None
        n_valid_tokens = 0
        saw_done = False
        try:
            conn.request(
                "POST",
                "/v1/completions",
                body=payload,
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                body = resp.read().decode("utf-8", errors="ignore")
                return {"ok": False, "error": f"HTTP {resp.status}: {body[:200]}"}
            while True:
                line = resp.readline()
                if not line:
                    break
                if line.startswith(b"data: "):
                    data = line[6:].strip()
                    if data == b"[DONE]":
                        saw_done = True
                        break
                    # P1-5 fix: parse SSE JSON payload to verify non-empty generated text before counting tokens
                    try:
                        evt = json.loads(data.decode("utf-8", errors="ignore"))
                        choices = evt.get("choices") or []
                        txt = choices[0].get("text", "") if choices else ""
                    except Exception:
                        txt = ""
                    if txt:
                        if t_first is None:
                            t_first = time.perf_counter()
                        n_valid_tokens += 1
            t_end = time.perf_counter()
            if t_first is None or not saw_done:
                return {"ok": False, "error": f"Incomplete SSE stream (tokens={n_valid_tokens}, done={saw_done})"}
            ttft_service_ms = (t_first - t_dispatch) * 1000.0
            ttft_e2e_ms = ttft_service_ms + dispatch_lag_ms
            decode_tokens = max(1, n_valid_tokens - 1)
            tpot_ms = ((t_end - t_first) * 1000.0) / decode_tokens if n_valid_tokens > 1 else 0.0
            return {
                "ok": True,
                "ttft_ms": ttft_e2e_ms,
                "ttft_service_ms": ttft_service_ms,
                "dispatch_lag_ms": dispatch_lag_ms,
                "tpot_ms": tpot_ms,
                "output_tokens": max(1, n_valid_tokens),
                "total_s": t_end - t_dispatch,
            }
        except Exception as e:
            return {"ok": False, "error": str(e)}
        finally:
            conn.close()

    def _classify_crash(self, log_path: Path) -> Tuple[str, str]:
        if not log_path.exists():
            return "CRASH_ERROR", "Server exited without log output"
        text = log_path.read_text(encoding="utf-8", errors="ignore")[-24000:]
        low = text.lower()
        if any(k in low for k in ("out of memory", "outofmemory", "oom", "alloc failed", "207008", "npugraph_memory")):
            # Extract the most informative OOM line if present
            for line in reversed(text.splitlines()):
                if "out of memory" in line.lower() or "outofmemory" in line.lower():
                    return "CRASH_OOM", line[-500:]
            return "CRASH_OOM", text[-500:]
        return "CRASH_ERROR", text[-500:]

    def evaluate(
        self,
        config: Dict[str, Any],
        workload_id: str,
        split: str = "dev",
        bypass_cache: bool = False,
    ) -> EvalResult:
        ok, msg = validate_config(config, allow_default_mem=True)
        chash = canonical_config_hash(config)
        if not ok:
            return EvalResult(
                workload_id=workload_id,
                split=split,
                config=dict(config),
                config_hash=chash,
                status="CRASH_ERROR",
                throughput_tok_s=0.0,
                goodput_tok_s=0.0,
                p50_ttft_ms=0.0,
                p95_ttft_ms=0.0,
                p50_tpot_ms=0.0,
                p95_tpot_ms=0.0,
                slo_met=False,
                fitness=-2.0,
                startup_s=0.0,
                elapsed_s=0.0,
                completed_requests=0,
                failed_requests=0,
                error_msg=msg,
            )

        if self.cache and not bypass_cache and split == "dev":
            cached = self.cache.get(workload_id, split, chash)
            if cached is not None:
                _, prof = load_workload(self.workloads_dir, workload_id, split=split)
                slo_met, fitness = compute_fitness(
                    throughput_tok_s=cached.throughput_tok_s,
                    p95_ttft_ms=cached.p95_ttft_ms,
                    p95_tpot_ms=cached.p95_tpot_ms,
                    slo_ttft_ms=prof.slo_ttft_ms,
                    slo_tpot_ms=prof.slo_tpot_ms,
                    status=cached.status,
                )
                cached.slo_met = slo_met
                cached.fitness = fitness
                return cached

        reqs, prof = load_workload(self.workloads_dir, workload_id, split=split)
        log_path = self.log_dir / f"{workload_id}_{split}_{chash}.log"
        cmd = self._build_cmd(config)

        t0 = time.perf_counter()
        proc: Optional[subprocess.Popen] = None
        try:
            with log_path.open("w", encoding="utf-8") as log_f:
                proc = subprocess.Popen(
                    cmd,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

                # Wait for /health
                ready = False
                while time.perf_counter() - t0 < self.startup_timeout_s:
                    if proc.poll() is not None:
                        status, err = self._classify_crash(log_path)
                        res = EvalResult(
                            workload_id=workload_id,
                            split=split,
                            config=dict(config),
                            config_hash=chash,
                            status=status,
                            throughput_tok_s=0.0,
                            goodput_tok_s=0.0,
                            p50_ttft_ms=0.0,
                            p95_ttft_ms=0.0,
                            p50_tpot_ms=0.0,
                            p95_tpot_ms=0.0,
                            slo_met=False,
                            fitness=-2.0,
                            startup_s=round(time.perf_counter() - t0, 2),
                            elapsed_s=round(time.perf_counter() - t0, 2),
                            completed_requests=0,
                            failed_requests=len(reqs),
                            error_msg=err,
                        )
                        if self.cache and split == "dev":
                            self.cache.put(res)
                        return res
                    if self._health_ok():
                        ready = True
                        break
                    time.sleep(1.0)

                startup_s = time.perf_counter() - t0
                if not ready:
                    res = EvalResult(
                        workload_id=workload_id,
                        split=split,
                        config=dict(config),
                        config_hash=chash,
                        status="TIMEOUT",
                        throughput_tok_s=0.0,
                        goodput_tok_s=0.0,
                        p50_ttft_ms=0.0,
                        p95_ttft_ms=0.0,
                        p50_tpot_ms=0.0,
                        p95_tpot_ms=0.0,
                        slo_met=False,
                        fitness=-2.0,
                        startup_s=round(startup_s, 2),
                        elapsed_s=round(startup_s, 2),
                        completed_requests=0,
                        failed_requests=len(reqs),
                        error_msg=f"Startup exceeded {self.startup_timeout_s}s",
                    )
                    if self.cache and split == "dev":
                        self.cache.put(res)
                    return res

                # P1-5 fix: independent synthetic warmup prompts (never reuse formal test requests or shared prefixes)
                for wi in range(self.warmup_requests):
                    wreq = WorkloadRequest(
                        request_id=-1 - wi,
                        arrival_offset_s=0.0,
                        prompt=f"[INDEPENDENT_WARMUP_{wi}] Warmup engine execution path briefly. Reply:",
                        prompt_tokens_est=16,
                        max_tokens=16,
                        shared_prefix_id=None,
                    )
                    self._send_streaming_request(wreq)

                # Timed trace replay using a high-cap thread pool with dispatch-lag tracking
                t_bench_start = time.perf_counter()
                futures = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(512, max(64, len(reqs)))) as ex:
                    for req in reqs:
                        target_t = t_bench_start + req.arrival_offset_s
                        sleep_s = target_t - time.perf_counter()
                        if sleep_s > 0:
                            time.sleep(sleep_s)
                        futures.append(ex.submit(self._send_streaming_request, req, target_t))
                    outcomes = [f.result() for f in futures]
                bench_elapsed_s = max(1e-3, time.perf_counter() - t_bench_start)

                ok_runs = [o for o in outcomes if o.get("ok")]
                failed = len(outcomes) - len(ok_runs)
                # P1-6 fix: require >= 99% request completion rate for OK status (no 20% silent failure masking)
                if not ok_runs or failed > max(1, int(len(outcomes) * 0.01)):
                    status, err = self._classify_crash(log_path)
                    res = EvalResult(
                        workload_id=workload_id,
                        split=split,
                        config=dict(config),
                        config_hash=chash,
                        status=status if failed == len(outcomes) else "CRASH_ERROR",
                        throughput_tok_s=0.0,
                        goodput_tok_s=0.0,
                        p50_ttft_ms=0.0,
                        p95_ttft_ms=0.0,
                        p50_tpot_ms=0.0,
                        p95_tpot_ms=0.0,
                        slo_met=False,
                        fitness=-2.0,
                        startup_s=round(startup_s, 2),
                        elapsed_s=round(time.perf_counter() - t0, 2),
                        completed_requests=len(ok_runs),
                        failed_requests=failed,
                        error_msg=err,
                    )
                else:
                    ttfts = [o["ttft_ms"] for o in ok_runs]
                    tpots = [o["tpot_ms"] for o in ok_runs]
                    total_out_toks = sum(o["output_tokens"] for o in ok_runs)
                    throughput = total_out_toks / bench_elapsed_s
                    good_toks = sum(
                        o["output_tokens"]
                        for o in ok_runs
                        if o["ttft_ms"] <= prof.slo_ttft_ms and o["tpot_ms"] <= prof.slo_tpot_ms
                    )
                    goodput = good_toks / bench_elapsed_s
                    p50_ttft = _percentile(ttfts, 50.0)
                    p95_ttft = _percentile(ttfts, 95.0)
                    p50_tpot = _percentile(tpots, 50.0)
                    p95_tpot = _percentile(tpots, 95.0)

                    slo_met, fitness = compute_fitness(
                        throughput_tok_s=throughput,
                        p95_ttft_ms=p95_ttft,
                        p95_tpot_ms=p95_tpot,
                        slo_ttft_ms=prof.slo_ttft_ms,
                        slo_tpot_ms=prof.slo_tpot_ms,
                        status="OK",
                    )
                    res = EvalResult(
                        workload_id=workload_id,
                        split=split,
                        config=dict(config),
                        config_hash=chash,
                        status="OK",
                        throughput_tok_s=round(throughput, 2),
                        goodput_tok_s=round(goodput, 2),
                        p50_ttft_ms=round(p50_ttft, 2),
                        p95_ttft_ms=round(p95_ttft, 2),
                        p50_tpot_ms=round(p50_tpot, 2),
                        p95_tpot_ms=round(p95_tpot, 2),
                        slo_met=slo_met,
                        fitness=fitness,
                        startup_s=round(startup_s, 2),
                        elapsed_s=round(time.perf_counter() - t0, 2),
                        completed_requests=len(ok_runs),
                        failed_requests=failed,
                    )

                if self.cache and split == "dev":
                    self.cache.put(res)
                return res
        finally:
            self._kill_proc_group(proc)
            # Brief cooldown so Ascend driver releases HBM cleanly before the next launch.
            time.sleep(3.0)
