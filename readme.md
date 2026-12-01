# Medical VQA with QLoRA

https://github.com/Edinson-T/Medical_VQA_Project
Fine-tuning vision-language models for radiology Visual Question Answering using QLoRA.

---

## Model

| Model  | LM Params |
|---|---|
| Qwen3.5-2B  | 2.0B |

Qwen3.5-2B is fine-tuned on [VQA-RAD](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) using QLoRA (4-bit NF4, LoRA r=8, α=16).

---
## Key Results / 三种方法对比

The following results compare the original Qwen3.5-2B (zero-shot), the SFT
`epoch_1` adapter, and one epoch of GRPO initialized from that SFT adapter.
All three were evaluated in the same Linux environment using the corrected
`evaluate_vqa.py` loading path (explicit device placement and SDPA).

以下结果比较原始 Qwen3.5-2B 零样本基线、SFT `epoch_1`，以及从该 SFT
继续训练一轮的 GRPO。三者均在相同 Linux 环境中，使用修正后的评估代码
（显式设备放置和 SDPA）运行，并核对了全部 226 道题的图像、问题和标准答案一致。

| Method / 方法 | Closed accuracy / 闭合题准确率 | Open EM | Open Token F1 | Open BERTScore F1 | Open score / 开放题综合分 | Overall score / 总体综合分 |
|---|---:|---:|---:|---:|---:|---:|
| Base (zero-shot) | 70.07% | 15.73% | 28.57% | 87.68% | 54.91% | 64.10% |
| SFT epoch_1 | **75.18%** | **17.98%** | 32.00% | **89.63%** | 57.31% | **68.14%** |
| SFT → GRPO (1 epoch, final) | 73.72% | **17.98%** | **32.07%** | 89.62% | **57.32%** | 67.26% |

SFT improves the overall score by **4.04 percentage points** over the base.
GRPO remains **3.16 points** above the base but is **0.88 points** below SFT.
Compared with SFT, GRPO answers two fewer CLOSED questions correctly
(101/137 versus 103/137); OPEN composite scores are nearly unchanged.
This run does not demonstrate a GRPO improvement over SFT, and the small
observed difference alone does not establish significant degradation or overfitting.

SFT 总体综合分比基线提高 **4.04 个百分点**；GRPO 比基线提高 **3.16 个百分点**，
但比 SFT 低 **0.88 个百分点**。GRPO 闭合题答对 101/137，SFT 为 103/137，
开放题综合分基本持平。本次实验未观察到 GRPO 相对 SFT 的收益；小幅差异本身
不能证明显著退步或过拟合。表中差值使用未四舍五入的原始数值计算。

### Evaluation protocol / 评估设置

- **Data:** VQA-RAD official training split has 1,793 questions. The official
  451-question test split is shuffled with seed 42, then divided into 225
  validation questions and **226 test questions** (137 CLOSED, 89 OPEN).
  **数据：**官方训练集 1,793 题；官方测试集 451 题按 seed 42 打乱后，前 225 题
  用作验证集，后 226 题用作本表测试集，不是对全部 451 题评估。
- **Inputs and decoding:** image + question, no retrieval, thinking disabled,
  deterministic generation, visual-token budget 1024; yes/no CLOSED questions
  use a 10-token limit and other questions use 40 tokens.
  **输入和生成：**图像与问题直接输入，无检索、关闭思考、确定性生成；视觉预算 1024，
  二元闭合题最多生成 10 tokens，其余问题最多 40 tokens。
- **Metrics:** CLOSED uses normalized exact match. OPEN uses
  `0.50 × BERTScore F1 + 0.25 × EM + 0.25 × Token F1` (BERTScore bounded to
  [0, 1], roberta-large layer 17, no IDF or baseline rescaling). Overall score
  averages CLOSED EM and OPEN composite scores over all 226 questions.
  Evaluation applies no medical-conflict gate. These composite scores are
  **not strict accuracy**.
  **指标：**闭合题使用归一化精确匹配；开放题使用上述加权分，总体分对全部问题求平均。
  评估不使用训练奖励中的医学冲突门控；综合分不等于严格准确率。
- **Limitations:** 148 of 149 test images also occur in training, and 97 also
  occur in validation. This is a question split, not an unseen-image or
  patient-independent evaluation. Only one GRPO training seed was evaluated.
  **限制：**测试集 149 张图像中，148 张也出现在训练集，97 张也出现在验证集。
  本结果不能代表全新图像或独立患者上的泛化表现，且仅评估了一个 GRPO 训练种子。

### Saved results and reproduction / 结果文件与复现

| Method / 方法 | Adapter / 权重 | Evaluation JSON / 评估文件 |
|---|---|---|
| Base | Original Qwen3.5-2B; no adapter | [base_test_fixed.json](results/base_test_fixed.json) |
| SFT | `checkpoints/epoch_1` | [sft_epoch1_test_fixed.json](results/sft_epoch1_test_fixed.json) |
| GRPO | `checkpoints/grpo_epoch1/final` | [grpo_epoch1_test_fixed.json](results/grpo_epoch1_test_fixed.json) |

```bash
# Run from the project root in the project Python environment.
# 在项目目录和对应 Python 环境中执行；默认 seed=42，samples=0（完整选定划分）。
HF_HUB_DISABLE_XET=1 python -u evaluate_vqa.py --mode base --split test --bertscore-device cpu --output results/base_test_fixed.json
HF_HUB_DISABLE_XET=1 python -u evaluate_vqa.py --mode adapter --adapter checkpoints/epoch_1 --split test --bertscore-device cpu --output results/sft_epoch1_test_fixed.json
HF_HUB_DISABLE_XET=1 python -u evaluate_vqa.py --mode adapter --adapter checkpoints/grpo_epoch1/final --split test --bertscore-device cpu --output results/grpo_epoch1_test_fixed.json
```

Existing outputs are protected; use a new output name for another run, or
`--overwrite` to intentionally replace them. The original README's historical
accuracy figures used different scoring and are superseded here by this
matched three-method comparison; they must not be mixed with these scores.

已有输出默认不会覆盖；再次评估请换文件名，或明确使用 `--overwrite`。
本节替换原 README 中旧评分口径的历史结果，旧准确率不可与当前综合分混用。

## Repository Structure

```text
├── train.py                        # Qwen3.5-2B QLoRA training
├── train_grpo.py                   # GRPO from the epoch_1 SFT adapter
├── evaluate_vqa.py                 # Base vs. fine-tuned evaluation
├── plot.py                         # Training and evaluation figures
├── checkpoints/                    # epoch_1/, epoch_2/, epoch_3/
├── results/                        # Metrics, figures/, merged_model/
├── serve/                          # Open WebUI setup and launcher
├── serve_api.py                    # OpenAI-compatible inference service
├── medical_vqa/                    # Imported modules, not command-line entry points
│   ├── __init__.py
│   ├── vqa_metrics.py              # Answer metrics shared by evaluation and GRPO
│   └── vlm_engine.py               # Model inference used by the API
├── tests/                          # Automated tests; not needed to run experiments
│   ├── test_vqa_metrics.py
│   ├── test_evaluate_vqa.py
│   └── test_grpo.py
├── merge.py                        # Merge adapter into base model
├── VQA_RAD_Dataset_Public.json      # Dataset metadata
├── requirements.txt
└── readme.md
```

Run the entry-point scripts from the project root using the commands below.
Shared components live in `medical_vqa/`; they are imported automatically.
Service launchers remain in `serve/`, and automated checks remain in `tests/`.

---

## Setup

**Requirements:** Python 3.10+, CUDA-capable GPU (≥ 8 GB VRAM recommended)

```bash
pip install -r requirements.txt
```

---

## Training

### Qwen3.5-2B (via Unsloth)

```bash
python train.py
```

Checkpoints are saved under `./checkpoints/`. Training stats (loss, accuracy, VRAM) are logged to `./results/training_stats.json`.


---

## GRPO after SFT

`train_grpo.py` continues training the existing `checkpoints/epoch_1` LoRA on
the official VQA-RAD training questions only. It uses PyTorch, Transformers and
PEFT directly; TRL and vLLM are not required. Run in the training Python
environment, not `.venv-openwebui`. A 32 GB BF16-capable CUDA GPU is recommended.

Defaults: 1 epoch, 4 sampled answers per question, 32 generated tokens, learning
rate `5e-7`, KL coefficient `0.04`, 4 informative question groups per update,
and the same 1024 visual-token cap as the evaluator. Thinking is disabled.
Only the existing LoRA weights are updated; a separate, frozen epoch_1 policy
provides the KL reference. Original SFT checkpoints remain intact.

```bash
# Check the complete training path and measure throughput on 32 questions
python train_grpo.py --max-samples 32 --gradient-accumulation 1 --output checkpoints/grpo_smoke32
# Pilot: 128 questions, 4 candidates per question, up to 32 optimizer steps
python train_grpo.py --max-samples 128 --output checkpoints/grpo_pilot128
# Full training set, one epoch
python train_grpo.py
# Offline mode when model and dataset are already cached
python train_grpo.py --offline --output checkpoints/grpo_epoch1_offline
```

Closed-question reward is normalized exact match (1 or 0). Open-question reward
is `0.50 * BERTScore F1 + 0.25 * Exact Match + 0.25 * Token F1`. BERTScore is
clipped to [0, 1]; empty answers and answers triggering the existing medical
conflict gate receive 0. The evaluation uses the same component weights but no medical-conflict gate;
its composite metric is called Overall Score. Nonbinary CLOSED answers such as `one` receive
a brief-answer prompt and exact-match reward.

The frozen roberta-large reward encoder is loaded once, on CUDA by default;
all candidates for an open question are scored in one batch. Use
`--bertscore-device cpu` if GPU memory is insufficient. Individual reward
components are saved in `rollouts.jsonl`. Equal-reward groups are skipped;
check `informative` counts for both question types before a full run. Summary
JSON includes seconds/question and an extrapolated full-epoch duration.
The implementation makes one on-policy update per rollout; PPO clipping is
included, but ratios start at 1 because samples are not reused across updates.
Candidate generation and loss forwards run sequentially to bound memory.

Outputs under `checkpoints/grpo_epoch1/`: `rollouts.jsonl`, `run_config.json`,
`summary.json`, intermediate adapters and `final/`. Reruns require a new output
directory. These saves contain adapters, not optimizer-resume state.

```bash
# Validate SFT and GRPO separately using the same evaluator settings
python evaluate_vqa.py --mode adapter --split val --adapter checkpoints/epoch_1 --output results/sft_epoch1_val.json
python evaluate_vqa.py --mode adapter --split val --adapter checkpoints/grpo_epoch1/final --output results/grpo_val.json
# Use the GRPO adapter in the existing Open WebUI service after restarting it
```

```powershell
.\serve\start_services.ps1 -Adapter "./checkpoints/grpo_epoch1/final"
```

The historical closed validation scores favor epoch_1 (67.91%) over epoch_3
(67.16%) by one correct answer out of 134. Epoch_3 has lower validation loss
(0.6779 vs 0.7054). This is weak evidence for choosing epoch_1, not proof it is
universally better or that epoch_3 overfits. Re-evaluate both using the corrected
metrics on validation questions before drawing conclusions. Select settings
using validation data; reserve test questions for the final comparison.

## Evaluation

Evaluation uses the image and question directly, without a retrieval knowledge base.
The matched current results and their saved JSON files are listed in Key Results above.

```bash
python evaluate_vqa.py
```

By default, compares the base model with `checkpoints/epoch_1` on the held-out
test questions, with thinking disabled and a fixed visual token budget of 1024.
Results are saved to `results/eval_results_weighted.json`; existing files are protected
unless `--overwrite` is specified. The three-method table above uses this
weighted scoring method; older historical metrics may use a different definition.

CLOSED accuracy uses normalized exact match, including nonbinary references
such as `one`. Only CLOSED questions with yes/no references receive a binary
prompt and contribute to Macro-F1, balanced accuracy, Yes/No recall, invalid
rate and the binary confusion matrix. Other CLOSED questions receive a brief
answer prompt. Invalid binary answers count as incorrect in recall denominators.
Open answers report EM, Token F1 and BERTScore F1 separately, plus a weighted
score: `0.50 * BERTScore F1 + 0.25 * EM + 0.25 * Token F1`. BERTScore is bounded
to [0, 1]. No correctness threshold or medical gate is applied to evaluation.
Open score is the mean open-question score; overall score is
`(closed exact-match correct count + open score sum) / total questions`.
Console output and JSON `percentages` display these scores as percentages;
core numeric metrics remain in [0, 1]. `overall_score` and `open_score` are the
canonical names; `overall_accuracy` and `open_accuracy` remain compatibility
aliases for plots, and denote composite scores rather than strict accuracy.
BERTScore uses roberta-large layer 17, no IDF and no baseline rescaling. Saved
BERTScore values with matching settings are reused when rescoring.

Image-cluster bootstrap 95% intervals, paired accuracy differences, subgroup
counts, raw answers, generation settings and package versions are saved.
Metadata fields with conflicting candidate matches are marked `unknown`.
The original question split is retained; an image-overlap audit is included,
so results do not imply generalization to unseen patients or images.

```bash
# Use validation questions for checkpoint selection and reward development
python evaluate_vqa.py --split val --output results/epoch1_val_v2.json
# Evaluate a GRPO adapter separately
python evaluate_vqa.py --mode adapter --adapter checkpoints/grpo/best --output results/grpo_test_v2.json
# Recompute all metrics from existing predictions, without VQA inference
python evaluate_vqa.py --rescore results/eval_results_v3.json --offline --output results/eval_results_weighted.json
# Smoke run (not a full evaluation)
python evaluate_vqa.py --samples 5 --bootstrap 0 --output results/smoke_v2.json
# Cached model and dataset only
python evaluate_vqa.py --offline
# Continue after interruption, using the same output path and generation settings
python evaluate_vqa.py --offline --resume
```

Raw predictions are saved after every question to adjacent
`*.zero_shot.progress.jsonl` and `*.finetuned.progress.jsonl` files. Resume
validates sample identities, settings and adapter file metadata before reuse.

To generate plots from the new comparison results:

```bash
python plot.py --eval-file results/eval_results_weighted.json
```

---

## Local Deployment

Open WebUI connects to `serve_api.py`, which runs inference through
`medical_vqa/vlm_engine.py` using PyTorch, Transformers and PEFT. This setup does not use
vLLM and does not require `merge.py`; the base model and LoRA adapter are loaded
separately.

### Open WebUI

```powershell
# one-time install (~1.5-2 GB, isolated in .venv-openwebui/)
powershell -ExecutionPolicy Bypass -File serve\setup_openwebui.ps1

# start the inference service (:8000) and Open WebUI (:1145)
powershell -ExecutionPolicy Bypass -File serve\start_services.ps1
powershell -ExecutionPolicy Bypass -File serve\start_services.ps1 -Stop
```

Open <http://127.0.0.1:1145>. See [`serve/README.md`](serve/README.md) for the
full setup, the API reference and the known limitations.

### Thinking control

The model's `chat_template.jinja` exposes **only** an `enable_thinking` boolean —
there is no `thinking_budget`, `/no_think` or `reasoning_effort` (verified against
the template source). Thinking is therefore **off by default**, and its length is
bounded in the generation loop instead, using two stages:

1. generate the reasoning only, hard-capped at `think_budget`, stopping at `</think>`
2. if the reasoning was truncated, append `</think>` manually and generate the answer

This guarantees a final answer no matter how long the model wants to reason.
Over the API, thinking is selected by model name (`medical-vqa` vs
`medical-vqa-think`) and the trace is returned in the OpenAI `reasoning_content`
field, which Open WebUI renders natively as a collapsible block.

---

## Dataset

We use the [VQA-RAD dataset](https://huggingface.co/datasets/flaviagiammarino/vqa-rad)
Additional metadata (organ, answer type, question type) is sourced from `VQA_RAD_Dataset_Public.json`, available from the [official VQA-RAD release](https://osf.io/89kps/).

Split used for Qwen experiments:
- Train: 1,793 pairs (official)
- Val: 225 pairs (first half of HF test set)
- Test: 226 pairs (second half of HF test set)

---
