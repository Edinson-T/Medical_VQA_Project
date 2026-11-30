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
## Key Results

The fine-tuned Qwen3.5-2B improves overall accuracy and "No" recall over the zero-shot baseline.
These results are reproduced from the original GitHub README.

| **Model** | **Method** | **Overall Accuracy** | **Closed-Ended Acc** | **"No" Recall** | **Open-Ended Acc** |
| --- | --- | --- | --- | --- | --- |
| **Qwen3.5-2B** | Zero-Shot | 57.5% | 65.7% | 57.4% | 44.9% |
| **Qwen3.5-2B** | **Fine-tuned** | **64.2%** (+6.6%) | 67.9% | **80.9%** (+23.5%) | **58.4%** |

Changes in parentheses are percentage-point gains as reported in the original README, before rounding displayed values.

<img width="320" height="240" alt="Qwen3.5-2B historical accuracy comparison" src="https://github.com/user-attachments/assets/2d6f4370-91aa-4628-8f5f-548ed5b45a62" />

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
conflict gate receive 0. This training reward does not change the evaluator's
Overall Accuracy definition. Nonbinary CLOSED answers such as `one` receive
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
Existing saved metrics are historical outputs; rerun evaluation for the current pipeline.

```bash
python evaluate_vqa.py
```

By default, compares the base model with `checkpoints/epoch_1` on the held-out
test questions, with thinking disabled and a fixed visual token budget of 1024.
Results are saved to `results/eval_results_weighted.json`; existing files are protected
unless `--overwrite` is specified. The historical results above use the old
scoring method and must not be directly compared with the new scores.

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
