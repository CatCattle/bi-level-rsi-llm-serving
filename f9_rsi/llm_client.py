"""Stdlib OpenAI-compatible LLM client + deterministic MockLLM for zero-cost local dry runs.

Set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`, `F9_LLM_MODEL`) to use a real LLM.
Without `OPENAI_API_KEY`, falls back cleanly to `MockLLMClient`.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.request
from typing import Any, Dict, List, Optional

from f9_rsi.schema import SEARCH_SPACE, validate_config


class BaseLLMClient:
    def propose_candidates(
        self,
        workload_profile: Dict[str, Any],
        history: List[Dict[str, Any]],
        experience_rules: List[Dict[str, Any]],
        num_candidates: int,
        seed: int = 0,
    ) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def evolve_experience_and_ranker(
        self,
        workload_profile: Dict[str, Any],
        trajectory: List[Dict[str, Any]],
        current_rules: List[Dict[str, Any]],
        current_ranker_code: str,
        misranked_examples: List[Dict[str, Any]],
        generation: int,
        feedback: str = "",
    ) -> Dict[str, Any]:
        """Return `{"rules": [...], "ranker_code": "python source...", "rationale": "..."}`."""
        raise NotImplementedError


def _extract_json_block(text: str) -> Any:
    # 1. Try fenced ```json ... ``` or ``` ... ``` blocks (case-insensitive)
    for pat in (
        r"```json\s*([\[{].*?[\]}])\s*```",
        r"```\s*([\[{].*?[\]}])\s*```",
    ):
        for m in re.finditer(pat, text, flags=re.DOTALL | re.IGNORECASE):
            try:
                return json.loads(m.group(1).strip())
            except Exception:
                continue

    # 2. Fallback: scan text with JSONDecoder for the first valid JSON object/array
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text, idx)
                if isinstance(obj, (dict, list)):
                    return obj
            except Exception:
                continue
    raise ValueError(f"No valid JSON found in LLM output (len={len(text)}, head={text[:120]!r})")


def _extract_python_block(text: str) -> str:
    # Prefer fenced python blocks containing `def rank_and_filter`
    candidates: List[str] = []
    for m in re.finditer(r"```(?:python|py)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
        body = m.group(1).strip()
        if "def rank_and_filter" in body:
            candidates.append(body)
    if candidates:
        return max(candidates, key=len)
    m = re.search(r"```(?:python|py)\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    if "def rank_and_filter" in text:
        return text[text.find("def rank_and_filter") :].strip()
    return ""


class OpenAICompatClient(BaseLLMClient):
    """Zero-dependency OpenAI-compatible Chat Completions client via `urllib.request`."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: int = 90,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.environ.get("F9_LLM_MODEL", "gpt-4o-mini")
        self.timeout_s = timeout_s

    def _chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.4, max_tokens: int = 4096) -> str:
        url = f"{self.base_url}/chat/completions"
        body: Dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        # DeepSeek-V4.1-Flash supports reasoning_effort ("low"/"high"/"max"); keep low for fast structured JSON/code.
        if "deepseek" in self.model.lower():
            body["reasoning_effort"] = "low"
        payload = json.dumps(body).encode("utf-8")
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                msg = data["choices"][0]["message"]
                return msg.get("content") or msg.get("reasoning_content") or ""
            except Exception as e:
                last_err = e
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"LLM API failed after 3 attempts: {last_err}")

    def propose_candidates(
        self,
        workload_profile: Dict[str, Any],
        history: List[Dict[str, Any]],
        experience_rules: List[Dict[str, Any]],
        num_candidates: int,
        seed: int = 0,
    ) -> List[Dict[str, Any]]:
        hw = workload_profile.get("hardware", "Ascend 910C (vLLM-Ascend)")
        sys_prompt = (
            f"You are an expert vLLM systems optimizer targeting {hw}. Propose diverse, valid vLLM "
            "configuration dicts strictly from the allowed discrete SEARCH_SPACE. "
            "Respond ONLY with a ```json``` list of config dicts."
        )
        compact_hist = [
            {
                "config": h["config"],
                "status": h["status"],
                "slo_met": h["slo_met"],
                "tput": h["throughput_tok_s"],
                "p95_ttft": h["p95_ttft_ms"],
                "p95_tpot": h["p95_tpot_ms"],
                "fitness": h["fitness"],
                "error_msg": h.get("error_msg", "")[:160],
            }
            for h in history[-10:]
        ]
        user_prompt = json.dumps(
            {
                "search_space": SEARCH_SPACE,
                "workload_profile": workload_profile,
                "experience_rules": experience_rules,
                "recent_history": compact_hist,
                "num_candidates": num_candidates,
            },
            indent=2,
        )
        try:
            raw = self._chat(sys_prompt, user_prompt, temperature=0.5)
            parsed = _extract_json_block(raw)
            if isinstance(parsed, dict) and "candidates" in parsed:
                parsed = parsed["candidates"]
            valid = [c for c in parsed if isinstance(c, dict) and validate_config(c)[0]]
            return valid
        except Exception as e:
            print(f"  [WARN] LLM propose_candidates parse/network fallback: {e}", flush=True)
            return []

    def evolve_experience_and_ranker(
        self,
        workload_profile: Dict[str, Any],
        trajectory: List[Dict[str, Any]],
        current_rules: List[Dict[str, Any]],
        current_ranker_code: str,
        misranked_examples: List[Dict[str, Any]],
        generation: int,
        feedback: str = "",
    ) -> Dict[str, Any]:
        hw = workload_profile.get("hardware", "Ascend 910C (vLLM-Ascend)")
        sys_prompt = (
            f"You are a Recursive Self-Improvement (RSI) Meta-Optimizer for vLLM serving on {hw}.\n"
            "Given a completed workload trajectory and misranked predictions, you must:\n"
            "1. Refine the structured conditional experience rules (add new rules or tighten scope of rules that caused negative transfer).\n"
            "2. Rewrite the Python module defining `rank_and_filter(candidates, workload_profile, history) -> List[Tuple[Dict, float, str]]`.\n"
            "Requirements for `rank_and_filter`:\n"
            "- Must ONLY use Python stdlib + `f9_rsi.schema.validate_config`.\n"
            "- Must return a list of `(cfg, score, reason)` sorted descending by `score`, filtering out high-risk crash configs.\n"
            "- Must run in < 50ms with zero exceptions.\n"
            "Output a ```json``` block with keys `rules` and `rationale`, followed by a ```python``` block with the full module source."
        )
        user_prompt = json.dumps(
            {
                "generation": generation,
                "workload_profile": workload_profile,
                "trajectory_summary": [
                    {
                        "config": t["config"],
                        "status": t["status"],
                        "slo_met": t["slo_met"],
                        "tput": t["throughput_tok_s"],
                        "p95_ttft": t["p95_ttft_ms"],
                        "p95_tpot": t["p95_tpot_ms"],
                        "fitness": t["fitness"],
                        "error_msg": t.get("error_msg", "")[:200],
                    }
                    for t in trajectory
                ],
                "misranked_examples": misranked_examples,
                "current_rules": current_rules,
                "current_ranker_code": current_ranker_code,
                "replay_gate_feedback": feedback,
            },
            indent=2,
        )
        try:
            raw = self._chat(sys_prompt, user_prompt, temperature=0.3, max_tokens=8192)
            code = _extract_python_block(raw)
            try:
                meta = _extract_json_block(raw)
                if not isinstance(meta, dict):
                    meta = {}
            except Exception:
                meta = {}
            if not code or "def rank_and_filter" not in code:
                raise ValueError(f"Missing `def rank_and_filter` in output (len={len(raw)})")
            return {
                "rules": meta.get("rules", current_rules),
                "rationale": meta.get("rationale", "Evolved rank_and_filter code."),
                "ranker_code": code,
            }
        except Exception as e:
            print(f"  [WARN] LLM evolve_experience_and_ranker parse/network error: {e}", flush=True)
            return {
                "rules": current_rules,
                "rationale": f"LLM parse error: {e}",
                "ranker_code": "",
            }


class MockLLMClient(BaseLLMClient):
    """Deterministic offline LLM surrogate for testing the full Day 2 + Day 3 RSI loop locally."""

    def propose_candidates(
        self,
        workload_profile: Dict[str, Any],
        history: List[Dict[str, Any]],
        experience_rules: List[Dict[str, Any]],
        num_candidates: int,
        seed: int = 0,
    ) -> List[Dict[str, Any]]:
        rng = random.Random(seed + len(history) * 97 + len(experience_rules) * 13)
        keys = list(SEARCH_SPACE.keys())

        # Select top-2 parents from history if available.
        parents = sorted(history, key=lambda h: h["fitness"], reverse=True)[:2]
        out: List[Dict[str, Any]] = []

        for i in range(num_candidates):
            if parents and i < int(num_candidates * 0.7):
                base = dict(parents[i % len(parents)]["config"])
                # Mutate 1 to 3 knobs
                n_mut = rng.randint(1, 3)
                for k in rng.sample(keys, n_mut):
                    base[k] = rng.choice(SEARCH_SPACE[k])
                cfg = base
            else:
                cfg = {k: rng.choice(SEARCH_SPACE[k]) for k in keys}

            # If experience rules exist, bias half the mutations toward bottleneck-aware directions.
            if experience_rules and i % 2 == 0:
                if workload_profile.get("prefix_share_ratio", 0.0) >= 0.3:
                    cfg["enable_prefix_caching"] = True
                if workload_profile.get("p95_in_tokens", 0.0) >= 1000:
                    cfg["enable_chunked_prefill"] = True
                if cfg["gpu_memory_utilization"] >= 0.96 and rng.random() < 0.7:
                    cfg["gpu_memory_utilization"] = rng.choice([0.88, 0.93])
            out.append(cfg)
        return out

    def evolve_experience_and_ranker(
        self,
        workload_profile: Dict[str, Any],
        trajectory: List[Dict[str, Any]],
        current_rules: List[Dict[str, Any]],
        current_ranker_code: str,
        misranked_examples: List[Dict[str, Any]],
        generation: int,
        feedback: str = "",
    ) -> Dict[str, Any]:
        _ = trajectory, current_ranker_code, misranked_examples, feedback
        rules = list(current_rules)

        # Progressively refine rules and synthesize progressively smarter `rank_and_filter` code across gen 1..4.
        if generation == 1:
            rules.append(
                {
                    "rule_id": "R1_oom_guard",
                    "trigger_condition": "gpu_memory_utilization >= 0.96 and (max_num_batched_tokens >= 8192 or max_num_seqs >= 256)",
                    "bottleneck_signal": "CRASH_OOM",
                    "action_rule": "Keep gpu_memory_utilization <= 0.93 when pairing large batch or graph mode",
                    "anti_pattern": "gpu_memory_utilization=0.96 with enforce_eager=False under high batch",
                    "support_count": 3,
                    "contra_count": 0,
                    "status": "active",
                }
            )
            code = _GEN1_RANKER_CODE
            rationale = "Gen-1: Added OOM boundary filter + basic concurrency/memory headroom score."
        elif generation == 2:
            rules.append(
                {
                    "rule_id": "R2_prefix_and_chunked",
                    "trigger_condition": "prefix_share_ratio >= 0.25 or p95_in_tokens >= 1000",
                    "bottleneck_signal": "P95_TTFT_VIOLATION",
                    "action_rule": "Enable prefix caching when prefix_share_ratio >= 0.25; enable chunked prefill for long inputs",
                    "anti_pattern": "Disabling chunked prefill on long-context workloads (>1000 tokens)",
                    "support_count": 5,
                    "contra_count": 0,
                    "status": "active",
                }
            )
            code = _GEN2_RANKER_CODE
            rationale = "Gen-2: Encoded prefix-caching & chunked-prefill conditional scoring for long-context workloads."
        elif generation == 3:
            rules.append(
                {
                    "rule_id": "R3_prefix_scope_refine",
                    "trigger_condition": "prefix_share_ratio < 0.10",
                    "bottleneck_signal": "NEGATIVE_TRANSFER",
                    "action_rule": "Disable prefix caching when requests have no shared prefix to avoid cache management overhead",
                    "anti_pattern": "Blindly enabling prefix caching on isolated summarization traces",
                    "support_count": 4,
                    "contra_count": 1,
                    "status": "refined",
                }
            )
            code = _GEN3_RANKER_CODE
            rationale = "Gen-3: Refined prefix caching scope (penalize when prefix_share_ratio < 0.05) + TTFT batch-size cap."
        else:
            rules.append(
                {
                    "rule_id": "R4_graph_and_tpot_balance",
                    "trigger_condition": "all workloads",
                    "bottleneck_signal": "P95_TPOT_VIOLATION",
                    "action_rule": "Prefer ACLGraph (enforce_eager=False) with balanced max_num_seqs and mem_util=0.93; penalize excessive seqs when TPOT SLO is tight",
                    "anti_pattern": "enforce_eager=True on decode-heavy tight-TPOT workloads",
                    "support_count": 7,
                    "contra_count": 0,
                    "status": "active",
                }
            )
            code = _GEN4_RANKER_CODE
            rationale = "Gen-4: Full analytical surrogate combining OOM guard, workload-conditioned TTFT/TPOT SLO margins, and throughput scaling."

        return {"rules": rules, "rationale": rationale, "ranker_code": code}


_GEN1_RANKER_CODE = '''"""Gen-1 RSI Ranker: OOM guard + basic KV headroom & concurrency prior."""
from typing import Any, Dict, List, Tuple
import math
from f9_rsi.schema import validate_config

def rank_and_filter(
    candidates: List[Dict[str, Any]],
    workload_profile: Dict[str, Any],
    history: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], float, str]]:
    _ = history
    p95_in = float(workload_profile.get("p95_in_tokens", 512.0))
    ranked: List[Tuple[Dict[str, Any], float, str]] = []
    for cfg in candidates:
        if not validate_config(cfg, allow_default_mem=True)[0]:
            continue
        mem_u = float(cfg["gpu_memory_utilization"])
        seqs = int(cfg["max_num_seqs"])
        btok = int(cfg["max_num_batched_tokens"])
        eager = bool(cfg["enforce_eager"])
        oom_risk = (mem_u - 0.85) * 8.0 + (btok / 16384.0) * 0.45 + (seqs / 512.0) * 0.35 + (0.25 if not eager else -0.15) + (p95_in / 4096.0) * 0.3
        if mem_u >= 0.96 and oom_risk > 1.25:
            continue
        score = math.log2(max(2, seqs)) * 20.0 + mem_u * 40.0
        ranked.append((cfg, round(score, 4), "gen1_oom_guarded"))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked
'''

_GEN2_RANKER_CODE = '''"""Gen-2 RSI Ranker: OOM guard + prefix caching & chunked prefill awareness."""
from typing import Any, Dict, List, Tuple
import math
from f9_rsi.schema import validate_config

def rank_and_filter(
    candidates: List[Dict[str, Any]],
    workload_profile: Dict[str, Any],
    history: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], float, str]]:
    _ = history
    p95_in = float(workload_profile.get("p95_in_tokens", 512.0))
    pfx_ratio = float(workload_profile.get("prefix_share_ratio", 0.0))
    ranked: List[Tuple[Dict[str, Any], float, str]] = []
    for cfg in candidates:
        if not validate_config(cfg, allow_default_mem=True)[0]:
            continue
        mem_u = float(cfg["gpu_memory_utilization"])
        seqs = int(cfg["max_num_seqs"])
        btok = int(cfg["max_num_batched_tokens"])
        eager = bool(cfg["enforce_eager"])
        oom_risk = (mem_u - 0.85) * 8.0 + (btok / 16384.0) * 0.45 + (seqs / 512.0) * 0.35 + (0.25 if not eager else -0.15) + (p95_in / 4096.0) * 0.3
        if mem_u >= 0.96 and oom_risk > 1.25:
            continue
        score = math.log2(max(2, seqs)) * 28.0 + math.log2(max(512, btok)) * 12.0 + (mem_u - 0.6) * 180.0
        if pfx_ratio >= 0.25 and cfg["enable_prefix_caching"]:
            score += 65.0 * pfx_ratio
        if p95_in >= 1000:
            score += 45.0 if cfg["enable_chunked_prefill"] else -55.0
        ranked.append((cfg, round(score, 4), "gen2_prefix_chunked"))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked
'''

_GEN3_RANKER_CODE = '''"""Gen-3 RSI Ranker: Refined prefix scope + TTFT batch-size SLO margin."""
from typing import Any, Dict, List, Tuple
import math
from f9_rsi.schema import validate_config

def rank_and_filter(
    candidates: List[Dict[str, Any]],
    workload_profile: Dict[str, Any],
    history: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], float, str]]:
    _ = history
    p95_in = float(workload_profile.get("p95_in_tokens", 512.0))
    qps = float(workload_profile.get("arrival_qps", 5.0))
    pfx_ratio = float(workload_profile.get("prefix_share_ratio", 0.0))
    slo_ttft = float(workload_profile.get("slo_ttft_ms", 500.0))
    ranked: List[Tuple[Dict[str, Any], float, str]] = []
    for cfg in candidates:
        if not validate_config(cfg, allow_default_mem=True)[0]:
            continue
        mem_u = float(cfg["gpu_memory_utilization"])
        seqs = int(cfg["max_num_seqs"])
        btok = int(cfg["max_num_batched_tokens"])
        eager = bool(cfg["enforce_eager"])
        pfx = bool(cfg["enable_prefix_caching"])
        chunked = bool(cfg["enable_chunked_prefill"])

        oom_risk = (mem_u - 0.85) * 8.0 + (btok / 16384.0) * 0.45 + (seqs / 512.0) * 0.35 + (0.25 if not eager else -0.15) + (p95_in / 4096.0) * 0.3
        if mem_u >= 0.96 and oom_risk > 1.25:
            continue

        kv_head = max(0.25, (mem_u - 0.60) / 0.35)
        pfx_mult = (1.0 - 0.50 * pfx_ratio) if pfx else 1.0
        chunk_mult = 0.80 if (chunked and p95_in > 1000) else (1.15 if (not chunked and p95_in > 1000) else 1.0)
        est_ttft = (80.0 + 0.14 * p95_in + 0.022 * btok) * pfx_mult * chunk_mult * (1.0 + 0.25 * max(0.0, qps / max(1.0, seqs / 16.0) - 1.0)) / max(0.65, kv_head)
        ttft_over = max(0.0, est_ttft / max(1.0, slo_ttft) - 1.0)

        tput_est = (420.0 + 250.0 * math.log2(max(2, seqs) / 8.0) + 110.0 * math.log2(max(512, btok) / 256.0)) * kv_head
        if pfx and pfx_ratio < 0.05:
            tput_est *= 0.93
        elif pfx:
            tput_est *= (1.0 + 0.32 * pfx_ratio)

        score = tput_est if ttft_over == 0.0 else (-120.0 * ttft_over - 1.0)
        ranked.append((cfg, round(score, 4), "gen3_ttft_margin"))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked
'''

_GEN4_RANKER_CODE = '''"""Gen-4 RSI Ranker: Full workload-conditioned analytical surrogate (OOM + TTFT/TPOT SLO + graph mode)."""
from typing import Any, Dict, List, Tuple
import math
from f9_rsi.schema import validate_config

def rank_and_filter(
    candidates: List[Dict[str, Any]],
    workload_profile: Dict[str, Any],
    history: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], float, str]]:
    _ = history
    p95_in = float(workload_profile.get("p95_in_tokens", 512.0))
    mean_in = float(workload_profile.get("mean_in_tokens", 256.0))
    qps = float(workload_profile.get("arrival_qps", 5.0))
    pfx_ratio = float(workload_profile.get("prefix_share_ratio", 0.0))
    slo_ttft = float(workload_profile.get("slo_ttft_ms", 500.0))
    slo_tpot = float(workload_profile.get("slo_tpot_ms", 32.0))

    ranked: List[Tuple[Dict[str, Any], float, str]] = []
    for cfg in candidates:
        if not validate_config(cfg, allow_default_mem=True)[0]:
            continue
        mem_u = float(cfg["gpu_memory_utilization"])
        seqs = int(cfg["max_num_seqs"])
        btok = int(cfg["max_num_batched_tokens"])
        eager = bool(cfg["enforce_eager"])
        pfx = bool(cfg["enable_prefix_caching"])
        chunked = bool(cfg["enable_chunked_prefill"])
        bsize = int(cfg["block_size"])

        oom_risk = (mem_u - 0.85) * 8.0 + (btok / 16384.0) * 0.45 + (seqs / 512.0) * 0.35 + (0.25 if not eager else -0.15) + (p95_in / 4096.0) * 0.3
        if mem_u >= 0.96 and oom_risk > 1.25:
            continue

        kv_head = max(0.25, (mem_u - 0.60) / 0.35)
        pfx_ttft = (1.0 - 0.55 * pfx_ratio) if pfx else 1.0
        pfx_tput = (0.94 if pfx_ratio < 0.05 else 1.0 + 0.35 * pfx_ratio) if pfx else 1.0
        chunk_ttft = 0.78 if (chunked and p95_in > 1000) else (1.15 if (not chunked and p95_in > 1000) else 1.0)
        eager_tpot = 1.22 if eager else (0.86 if qps < 10 else 0.96)
        bsize_mult = 1.0 if bsize in (16, 32) else (0.95 if mean_in < 400 else 1.04)

        est_ttft = (80.0 + 0.14 * p95_in + 0.022 * btok) * pfx_ttft * chunk_ttft * (1.0 + 0.25 * max(0.0, qps / max(1.0, seqs / 16.0) - 1.0)) / max(0.65, kv_head)
        est_tpot = (13.0 + 0.032 * seqs + 0.0012 * btok) * eager_tpot / max(0.65, kv_head)
        est_tput = (420.0 + 260.0 * math.log2(max(2, seqs) / 8.0) + 120.0 * math.log2(max(512, btok) / 256.0)) * kv_head * pfx_tput * bsize_mult * (0.88 if eager else 1.05)

        ttft_over = max(0.0, est_ttft / max(1.0, slo_ttft) - 1.0)
        tpot_over = max(0.0, est_tpot / max(1.0, slo_tpot) - 1.0)
        if ttft_over == 0.0 and tpot_over == 0.0:
            score = est_tput
        else:
            score = -100.0 * (ttft_over + tpot_over) - 1.0 + 1e-4 * est_tput
        ranked.append((cfg, round(score, 4), "gen4_full_surrogate"))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked
'''


def build_llm_client(use_mock: bool = False, require_real: bool = False) -> BaseLLMClient:
    if use_mock:
        return MockLLMClient()
    if not os.environ.get("OPENAI_API_KEY"):
        if require_real:
            raise RuntimeError("OPENAI_API_KEY is missing while real LLM mode was requested (silent mock fallback disabled).")
        return MockLLMClient()
    return OpenAICompatClient()
