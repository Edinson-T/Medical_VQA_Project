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
├── evaluate.py                     # Base vs. fine-tuned evaluation
├── plot.py                         # Training and evaluation figures
├── checkpoints/                    # epoch_1/, epoch_2/, epoch_3/
├── results/                        # Metrics, figures/, merged_model/
├── serve/                          # Open WebUI setup and launcher
├── serve_api.py                    # OpenAI-compatible inference service
├── vlm_engine.py                   # Shared model and generation engine
├── token_budget_curve.py           # Visual token budget sweep
├── merge.py                        # Merge adapter into base model
├── check_env.py                     # Environment check
├── dataset_check.py                 # Dataset inspection
├── VQA_RAD_Dataset_Public.json      # Dataset metadata
├── requirements.txt
└── readme.md
```

---

## Setup

**Requirements:** Python 3.10+, CUDA-capable GPU (≥ 8 GB VRAM recommended)

```bash
pip install -r requirements.txt
```

Verify your environment before training:

```bash
python check_env.py
```

---

## Training

### Qwen3.5-2B (via Unsloth)

```bash
python train.py
```

Checkpoints are saved under `./checkpoints/`. Training stats (loss, accuracy, VRAM) are logged to `./results/training_stats.json`.


---

## Evaluation

Evaluation uses the image and question directly, without a retrieval knowledge base.
Existing saved metrics are historical outputs; rerun evaluation for the current pipeline.

```bash
python evaluate.py
```

Results are saved to `./results/eval_results_2B.json`.
To generate plots from saved results:

```bash
python plot.py
```

---

## Local Deployment

Open WebUI connects to `serve_api.py`, which runs inference through
`vlm_engine.py` using PyTorch, Transformers and PEFT. This setup does not use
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

## Visual Token Budget

The budget is **fixed at 1024** (`vlm_engine.VISUAL_TOKEN_BUDGET`), i.e. a
`longest_edge` of 1024×1024 px. Because `MAX_PIXELS` never took effect during
training (see the note below), the model was trained at native resolution;
VQA-RAD images are mostly 512×512 ≈ 256 visual tokens. A 1024 cap therefore does
not crop anything the model saw during training, while still bounding memory on
an 8 GB card.

`token_budget_curve.py` sweeps the visual token budget and reports accuracy,
peak VRAM and latency per setting:

```bash
python token_budget_curve.py --dry-run        # print the pixel -> token mapping only
python token_budget_curve.py --samples 60     # quick sweep
python token_budget_curve.py                  # full sweep over all 226 test samples
```

Outputs `results/token_budget.{json,csv}` plus a figure under
`results/figures/`.

> **Note — `max_pixels` is silently ignored.** Passing `max_pixels=` to
> `processor(...)` has no effect on the `Qwen3VLProcessor` shipped with
> transformers 5.5.0 (verified across three image sizes and four values: a
> 1024×1024 image passes through unclamped even at `max_pixels=87808`).
> The effective knob is `processor.image_processor.size`; the shipped default is
> `longest_edge=16777216`, i.e. effectively unlimited.
>
> Consequently the `MAX_PIXELS` constant in the training scripts is inert, and
> the train-vs-eval "mismatch" between `112*28*28` and `144*28*28` has no effect.
> One visual token covers `patch_size(16) × merge_size(2) = 32px` squared,
> i.e. 1024 pixels — so a token budget of `T` maps to `longest_edge = T * 1024`.

---

## Dataset

We use the [VQA-RAD dataset](https://huggingface.co/datasets/flaviagiammarino/vqa-rad)
Additional metadata (organ, answer type, question type) is sourced from `VQA_RAD_Dataset_Public.json`, available from the [official VQA-RAD release](https://osf.io/89kps/).

Split used for Qwen experiments:
- Train: 1,793 pairs (official)
- Val: 225 pairs (first half of HF test set)
- Test: 226 pairs (second half of HF test set)

---
