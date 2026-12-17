# Colab NVIDIA A100 一次性跑完跨硬件迁移实验指南（约 85–100 分钟）

> **目标**：在单次 Colab A100 会话中一次性跑完 **Ascend 910C (`v4`) $\to$ NVIDIA A100 跨芯片零样本迁移 + 1 轮外环自适应（`v4_910C -> v5_A100`）+ 离线审计 + Sealed 复测**。  
> **断点保护**：所有真实评估结果实时写入你的 Google Drive（`MyDrive/f9_a100_results/eval_cache.jsonl`），哪怕中途断线重连也能秒级断点续跑。

---

## 第一步：本地打包上传（在 Mac 终端跑 1 行，约 200 KB）
```bash
cd /Users/catcattle/projects/nlp-final
COPYFILE_DISABLE=1 tar -czf ~/Desktop/f9_colab_bundle.tar.gz \
  f9_rsi scripts results/real_910c_v3/rsi_generations
```
把桌面的 `f9_colab_bundle.tar.gz` 上传到你的 Google Drive 根目录（`MyDrive/f9_colab_bundle.tar.gz`）。

---

## 第二步：在 Colab（选择 A100 GPU 运行时）依次运行 3 个 Cell

### Cell 1：挂载 Google Drive、解压代码并装依赖（约 2–3 分钟）
```python
from google.colab import drive
drive.mount('/content/drive')

!nvidia-smi
!mkdir -p /content/f9_project /content/drive/MyDrive/f9_a100_results
!tar -xzf /content/drive/MyDrive/f9_colab_bundle.tar.gz -C /content/f9_project
!pip install -q vllm optuna
```

### Cell 2：配置 DeepSeek-V4.1 API 与模型下载缓存（约 1–2 分钟）
```python
import os
os.environ["OPENAI_BASE_URL"] = "https://api.deepseek.com/v1"
os.environ["OPENAI_API_KEY"] = "YOUR_DEEPSEEK_API_KEY"  # 填入你的 DeepSeek Key
os.environ["F9_LLM_MODEL"] = "deepseek-flash"
os.environ["VLLM_CACHE_ROOT"] = "/content/vllm_cache"

# 预下载 Qwen2.5-7B-Instruct 到本地高速 SSD，避免每次重启联网
from huggingface_hub import snapshot_download
model_dir = snapshot_download("Qwen/Qwen2.5-7B-Instruct", local_dir="/content/models/Qwen2.5-7B-Instruct")
print("Model ready at:", model_dir)
```

### Cell 3：一键跑完完整四阶段跨硬件实验（约 85–100 分钟，实时存盘到 Google Drive）
```python
%cd /content/f9_project
!python3 -u scripts/run_ext_a100_colab.py \
  --mode real \
  --model-path /content/models/Qwen2.5-7B-Instruct \
  --rsi-910c-dir results/real_910c_v3/rsi_generations \
  --out-dir /content/drive/MyDrive/f9_a100_results \
  --port 18020 \
  --seeds 2 \
  --budget 12 2>&1 | tee /content/drive/MyDrive/f9_a100_results/run.log
```

---

## 第三步：跑完后收官
跑完后直接从 Google Drive 下载 `MyDrive/f9_a100_results/` 放进本地 `/Users/catcattle/projects/nlp-final/results/ext3_a100/`，告诉我一声，我直接把 **昇腾 910C vs. NVIDIA A100 跨硬件迁移图与解耦分析** 写进终版 6 页报告！
