# Bi-Level Recursive Self-Improvement for Low-Budget LLM Serving Configuration Auto-Tuning

**Testbed A code, frozen evolved artifacts, real-hardware logs (960 runs across Huawei Ascend 910C 7B/14B and NVIDIA A100-SXM4-40GB 7B), plus the unified dual-testbed 6-page final report & A2 poster (1,438 runs total with Testbed B).**

- **Unified 6-Page Final Report**: [`report_latex/neurips_2024.pdf`](report_latex/neurips_2024.pdf) (6.0-page NeurIPS-style main body + 12-page disclosures & appendix)
- **A2 Presentation Poster**: [`F9_Final_Poster.pptx`](F9_Final_Poster.pptx) · [`F9_Final_Poster_Preview.png`](F9_Final_Poster_Preview.png)
- **Publication Figures (Vector PDF & 300 DPI PNG)**: [`report_latex/figures/`](report_latex/figures/) · [`results/unified_figures/`](results/unified_figures/) · [`results/final_figures/`](results/final_figures/)
- **Teammate Integration Note**: Testbed B (NVIDIA Tesla T4 3B, 478 runs, AST subprocess sandbox, speculative decoding sweep, and Search-Time Margin-Aware RSI) is maintained by Member 2 and ready to merge into this repository.

---

## Key Verified Results (Official `Optuna 5.1.0`, $B=12$ Logical Queries)

| Benchmark & Stack | `Official Optuna TPE` | Representative `Ours` Variant | Fixed `ZeroLLM_v4` (0 LLM calls) | Key Verified Finding |
| :--- | :--- | :--- | :--- | :--- |
| **`W5_confirmatory`** (910C, 7B, 3 seeds) | 1/3 SLO, 228.5 ExpTput, 7.0 queries, **5.33 crashes** | `FullRSI_v4_M8`: **3/3 SLO**, **677.5 Tput**, **3.33 queries**, **0.00 crashes** | **3/3 SLO**, 676.8 Tput, 9.67 queries, **0.00 crashes** | 52.4% fewer queries than Exp-Only (7.0); Sealed TTFT 13.6× lower than Default (joint Sealed SLO 0/3 for all methods) |
| **`W6_unseen_decode`** (910C, 7B, 3 seeds) | 2/3 SLO, 612.9 ExpTput, 5.0 queries, **4.67 crashes** | `FullRSI_v4_M100`: **3/3 SLO**, **911.0 Tput**, **1.00 query**, **0.33 crashes** | **3/3 SLO**, **904.4 Tput** (+52.7 vs. `v2`), **1.00 query**, 1.67 crashes | Pure code upgrade `v2 -> v4` flips `feasible_tau` `−0.519 -> +0.222`; Sealed TTFT 110.8× lower than Default (TPE retains 3/3 joint Sealed SLO) |
| **Cross-Model `W5_14b_mixed`** (910C, 14B, 2 seeds) | 2/2 SLO, 345.2 Tput, 1.5 queries, **4.00 crashes** | `14B_Transfer7B_v4_M100`: **2/2 SLO**, **345.1 Tput**, **1.0 query**, **0.00 crashes** | **2/2 SLO**, **344.9 Tput**, **1.0 query**, **0.00 crashes** | 1-step `v4 -> v5_14B` on `W4_14b_decode` lifts $\tau$ `+0.06 -> +0.75` & crash recall `0% -> 100%` (no extra Dev gain on `W5_14b_mixed`) |
| **Cross-Platform `W5_confirmatory`** (A100-40GB, 7B, 2 seeds) | 2/2 SLO, 1006.1 Tput, 3.5 queries, **3.00 crashes** | `Transfer_910C_v4_M8`: **2/2 SLO**, **1006.5 Tput**, **1.0 query**, **0.00 crashes** | **2/2 SLO**, **1006.5 Tput**, **2.0 queries**, **0.00 crashes** | `A100_Default` already feasible (1006.0); 100% Crash Recall zero-shot; 64 shared OK configs expose 910C vs. A100 sensitivity reversal |

---

## Exact Environment & Model Versions

| Component | Huawei Ascend 910C Environment | NVIDIA A100 Environment (Colab) | Local Analysis / Plotting |
| :--- | :--- | :--- | :--- |
| **Hardware** | Atlas 800T A3 (`Ascend 910C`, 64 GB HBM/Die, single-die `Phy-ID 8/10/12/14`, 16 pinned CPU cores) | `NVIDIA A100-SXM4-40GB` (40,960 MiB VRAM) | macOS (Apple Silicon) |
| **Driver / Runtime** | Ascend Driver `26.0.rc1`, Docker `quay.io/ascend/vllm-ascend:v0.30.0rc1-a3` | NVIDIA Driver `580.82.07`, CUDA `13.0` | `uv` + Python `3.12.3` |
| **Serving Engine** | `vLLM 0.30.0` (`max_model_len=8192`) | `vLLM 0.35.0` (`PyTorch 2.14.0+cu130`, `max_model_len=8192`) | — |
| **Target Models (BF16)** | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [`Qwen/Qwen2.5-14B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | — |
| **Optimizer & Meta-LLM** | `DeepSeek-V4.1-Flash` (`deepseek-flash`, OpenAI-compatible API) | `DeepSeek-V4.1-Flash` (`deepseek-flash`) | — |
| **HPO Baseline** | Official `optuna==5.1.0` (`TPESampler`) | Official `optuna==5.1.0` (`TPESampler`) | `optuna==5.1.0`, `matplotlib==3.11.2`, `numpy==2.5.5` |

---

## Repository Structure

```text
.
├── f9_rsi/
│   ├── schema.py          # 7-knob search space (5,760 configs), static v1 validator, bounded hierarchical fitness
│   ├── workloads.py       # Deterministic workload generator (exact_rate=True for W5_confirmatory & W6_unseen_decode)
│   ├── evaluator.py       # Fixed real vLLM evaluator (SSE JSON parser, warmup isolation, v0.30/v0.35 flag auto-detect)
│   ├── baselines.py       # Default, Static-Safe Random, Static 2-Rule, Official Optuna TPE / Safe TPE, Warm Start
│   ├── inner_loop.py      # Hybrid LLM+random inner loop & deterministic Zero-LLM 5,760-config code search
│   ├── outer_rsi.py       # Trajectory Critic, scoped experience KB refinement, Meta-LLM code rewrite, tolerance Replay Gate
│   ├── llm_client.py      # OpenAI-compatible stdlib LLM client (DeepSeek reasoning-safe parser) + Mock client
│   └── metrics.py         # Exact Kendall's tau-b, Feasible-Subset tau-b, Hard-Reject Crash Recall/Precision/FPR
├── scripts/
│   ├── smoke_test_mock.py          # 2-second offline mock end-to-end verification
│   ├── run_experiment.py           # Phase-1 sequential outer RSI evolution (W1 -> W4 -> W5)
│   ├── run_confirmatory_p0fixed.py # Pre-specified confirmatory suite (W5_confirmatory / W6_unseen_decode, 3 interleaved sealed)
│   ├── run_ext_14b_transfer.py     # Cross-model 7B -> 14B transfer & 1-step Outer RSI (v4 -> v5_14B)
│   ├── run_ext_a100_colab.py       # Cross-platform Ascend 910C -> NVIDIA A100-40GB transfer suite
│   ├── plot_pipeline_diagram.py    # Generates Figure 1 architecture diagram (vector PDF + 300 DPI PNG)
│   ├── plot_final_figures.py       # Reproduces all 6 quantitative report figures (Figures 2–7, vector PDF + PNG)
│   └── extract_server_log_evidence.py # Extracts (from private logs) or verifies (`--verify`) sanitized server-log evidence
└── results/
    ├── real_910c_v3/rsi_generations/ # Frozen Phase-1 artifacts: experience_kb_v0..v4.json & rank_and_filter_v0..v4.py
    ├── conf_w5/                      # W5_confirmatory summary JSON + 148 cached 910C evals + run.log
    ├── conf_w6_decode/               # W6_unseen_decode summary JSON + 183 cached 910C evals + run.log
    ├── conf_14b/                     # Qwen2.5-14B baselines, v4 transfer, and v5_14B adaptation logs
    ├── ext3_a100/                    # NVIDIA A100-SXM4-40GB summary JSON + 112 cached A100 evals + run.log
    ├── extracted_server_log_evidence.json # Sanitized A100 graph-memory & 14B KV-cache server-log evidence
    └── final_figures/                # All 7 300-DPI figures (matching vector PDFs in report_latex/figures/)
```

---

## Quickstart & Exact Reproduction Commands

### 1. Local Setup (No GPU Required)
```bash
uv sync
```

### 2. Reproduce Unified & Supplementary Figures and Verify Sanitized Server-Log Evidence
```bash
uv run python scripts/plot_unified_figures.py
uv run python scripts/plot_final_figures.py
# Regenerates report_latex/figures/*.pdf, results/unified_figures/, and results/final_figures/

uv run python scripts/generate_poster_assets.py
uv run --with python-pptx --with pillow python scripts/build_poster_pptx.py
# Regenerates F9_Final_Poster.pptx from official template assets

uv run python scripts/extract_server_log_evidence.py --verify
# Verifies results/extracted_server_log_evidence.json without requiring excluded raw server_logs/
```

### 3. Run Fast Offline Mock Verification (~2 seconds)
```bash
uv run python scripts/smoke_test_mock.py
```

### 4. Generate Deterministic Evaluation Workloads (`base_seed=2026`)
All confirmatory and transfer workloads (`W5_confirmatory`, `W6_unseen_decode`, `W4_14b_decode`, `W5_14b_mixed`) are deterministically reproduced by the current generator:
```bash
uv run python -c "from f9_rsi.workloads import generate_all_workloads; generate_all_workloads('data/workloads_conf', base_seed=2026)"
```
*(Note: The historical Phase-1 evolution logs in `results/real_910c_v3/` were collected with an earlier generator ordering and older offline recall formula before our post-audit refactor; all frozen `v0..v4` rankers and KBs from Phase-1 are archived verbatim under `results/real_910c_v3/rsi_generations/` so Phase-2 confirmatory/transfer suites are directly reproducible.)*

### 5. Re-Run Real-Hardware Experiments
Because `f9_rsi/llm_client.py` reads credentials directly from `os.environ` (without auto-loading `.env`), export or `source` your local `.env` before invoking any real-hardware script (never commit `.env`):
```bash
cat <<'EOF' > .env
export OPENAI_API_KEY="<your-deepseek-api-key>"
export OPENAI_BASE_URL="https://api.deepseek.com/v1"
export F9_LLM_MODEL="deepseek-flash"
EOF
chmod 600 .env
source .env
```

- **Pre-Specified Confirmatory Suites (`W5_confirmatory` & `W6_unseen_decode`, Ascend 910C, 7B)**:
  ```bash
  python3 scripts/run_confirmatory_p0fixed.py --mode real --workload W5_confirmatory \
    --model-path /path/to/Qwen2.5-7B-Instruct --workloads-dir data/workloads_conf \
    --rsi-dir results/real_910c_v3/rsi_generations --out-dir results/repro_w5 --budget 12 --seeds 3

  python3 scripts/run_confirmatory_p0fixed.py --mode real --workload W6_unseen_decode \
    --model-path /path/to/Qwen2.5-7B-Instruct --workloads-dir data/workloads_conf \
    --rsi-dir results/real_910c_v3/rsi_generations --out-dir results/repro_w6 --budget 12 --seeds 3
  ```
- **Cross-Model Transfer (`Qwen2.5-7B -> 14B` on Ascend 910C)** *(requires `data/workloads_conf` generated in Step 4)*:
  ```bash
  for role in baselines rsi_adapt; do
    python3 scripts/run_ext_14b_transfer.py \
      --mode real \
      --role "$role" \
      --model-path /path/to/Qwen2.5-14B-Instruct \
      --workloads-dir data/workloads_conf \
      --rsi-dir results/real_910c_v3/rsi_generations \
      --out-dir results/repro_14b \
      --budget 12 \
      --seeds 2
  done
  ```
- **Cross-Platform Transfer (`Ascend 910C -> NVIDIA A100-40GB`)**:
  ```bash
  python3 scripts/run_ext_a100_colab.py --mode real --model-path Qwen/Qwen2.5-7B-Instruct \
    --workloads-dir data/workloads_a100 --rsi-910c-dir results/real_910c_v3/rsi_generations \
    --out-dir results/repro_a100 --target-wid W5_confirmatory --adapt-wid W6_unseen_decode \
    --budget 12 --seeds 2
  ```
- **Phase-1 Outer RSI Evolution (`W1 -> W4`, Ascend 910C, 7B)**:
  ```bash
  python3 scripts/run_experiment.py --mode real --model-path /path/to/Qwen2.5-7B-Instruct \
    --workloads-dir data/workloads_phase1 --out-dir results/repro_phase1 --budget 12 --seeds 3
  ```

---

## Citation & Acknowledgments

If you reuse our evolved rankers, workload specs, or cross-platform matched-pair measurements, please acknowledge this course project (`Project F9: Bi-Level Recursive Self-Improvement for Heterogeneous LLM Serving`).
