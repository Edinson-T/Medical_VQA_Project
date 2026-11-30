"""Single-GPU, on-policy GRPO for Qwen3.5-2B, initialized from the SFT LoRA.

Uses Transformers generation and PEFT directly (no TRL/vLLM dependency).
One update per rollout: group-normalized outcome rewards, clipped policy ratio,
and the nonnegative sampled KL estimator against a frozen SFT policy.
Designed for a 32 GB CUDA GPU; no full run is started by importing this file.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import time
from pathlib import Path

from medical_vqa.vqa_metrics import (clean_answer, exact_match, medical_conflict, metadata_index,
                         normalize_answer, resolve_metadata, token_f1)

ROOT = Path(__file__).resolve().parent


def reward_components(prediction, reference, answer_type="CLOSED", bertscore=None):
    prediction = clean_answer(prediction)
    em = float(exact_match(prediction, reference))
    if answer_type == "CLOSED":
        return {"reward": em, "exact_match": em, "token_f1": None,
                "bertscore_f1": None, "medical_conflict": False}
    if bertscore is None or not math.isfinite(float(bertscore)):
        raise ValueError("OPEN reward requires a finite per-candidate BERTScore F1.")
    f1 = token_f1(prediction, reference)
    bounded_bert = max(0.0, min(1.0, float(bertscore)))
    conflict = medical_conflict(prediction, reference)
    weighted = .50 * bounded_bert + .25 * em + .25 * f1
    reward = weighted if prediction.strip() and reference.strip() and not conflict else 0.0
    return {"reward": reward, "exact_match": em, "token_f1": f1,
            "bertscore_f1": float(bertscore), "bounded_bertscore_f1": bounded_bert,
            "medical_conflict": conflict, "weighted_before_gate": weighted}


def outcome_reward(prediction, reference, answer_type="CLOSED", bertscore=None):
    return reward_components(prediction, reference, answer_type, bertscore)["reward"]


def candidate_rewards(predictions, reference, answer_type, scorer):
    if answer_type == "OPEN":
        # Empty generations earn zero without invoking the tokenizer; some
        # BERTScore/Transformers combinations cannot encode an empty sentence.
        scores = [0.0] * len(predictions)
        valid = [i for i, p in enumerate(predictions) if clean_answer(p).strip() and reference.strip()]
        if valid:
            _, _, f1 = scorer.score([clean_answer(predictions[i]) for i in valid],
                                    [reference] * len(valid), batch_size=len(valid))
            values = f1.tolist()
            if len(values) != len(valid):
                raise ValueError("BERTScore returned an unexpected number of scores.")
            for i, value in zip(valid, values):
                scores[i] = value
    else:
        scores = [None] * len(predictions)
    parts = [reward_components(p, reference, answer_type, score)
             for p, score in zip(predictions, scores)]
    return [p["reward"] for p in parts], parts


def make_reward_scorer(model_name, device, offline):
    from bert_score import BERTScorer
    from bert_score.utils import model2layers
    from huggingface_hub import snapshot_download

    if model_name not in model2layers:
        raise ValueError("Use a supported BERTScore model name, e.g. roberta-large.")
    snapshot = snapshot_download(model_name, local_files_only=offline)
    scorer = BERTScorer(model_type=snapshot, num_layers=model2layers[model_name],
                        device=device, idf=False, rescale_with_baseline=False)
    scorer._model.eval().requires_grad_(False)
    return scorer, {"model": model_name, "snapshot": str(snapshot),
                    "num_layers": model2layers[model_name], "idf": False,
                    "rescale_with_baseline": False, "device": device}


def group_advantages(rewards):
    mean = sum(rewards) / len(rewards)
    variance = sum((x - mean) ** 2 for x in rewards) / len(rewards)
    if variance == 0:
        return [0.0] * len(rewards)
    return [(x - mean) / (math.sqrt(variance) + 1e-4) for x in rewards]


def build_prompt(processor, sample):
    binary = sample["answer_type"] == "CLOSED" and normalize_answer(sample["answer"]) in ("yes", "no")
    instruction = "Answer with only 'yes' or 'no'." if binary else "Answer briefly."
    messages = [{"role": "user", "content": [
        {"type": "image", "image": sample["image"]},
        {"type": "text", "text": f"{sample['question']}\n{instruction}"},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return processor(text=[text], images=[sample["image"]], return_tensors="pt")


def completion_logps(model, prompt, completion, torch):
    """Teacher-forced completion probabilities, including EOS, with image inputs."""
    n = completion.shape[1]
    inputs = dict(prompt)
    inputs["input_ids"] = torch.cat((prompt["input_ids"], completion), dim=1)
    for key in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
        if key in prompt:
            fill = 1 if key == "attention_mask" else 0
            extra = torch.full((1, n), fill, dtype=prompt[key].dtype, device=completion.device)
            inputs[key] = torch.cat((prompt[key], extra), dim=1)
    # Qwen3.5 supports logits_to_keep; avoid materializing vocabulary logits
    # for the entire image/prompt sequence.
    logits = model(**inputs, use_cache=False, logits_to_keep=n + 1).logits
    logits = logits[:, -(n + 1):-1, :].float()
    # Equivalent to selected log_softmax, without keeping a second full tensor.
    selected = logits.gather(-1, completion.unsqueeze(-1)).squeeze(-1)
    return selected - torch.logsumexp(logits, dim=-1)


def grpo_loss(current, old, reference, advantage, beta, clip, torch):
    ratio = (current - old).exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    delta = reference - current
    # exp(delta) - delta - 1; expm1 is more accurate around zero.
    kl = torch.expm1(delta) - delta
    return (-surrogate + beta * kl).mean(), kl.detach().mean()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--adapter", type=Path, default=ROOT / "checkpoints/epoch_1")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/grpo_epoch1")
    parser.add_argument("--metadata", type=Path, default=ROOT / "VQA_RAD_Dataset_Public.json")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4,
                        help="Number of informative question groups per optimizer update")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--visual-token-budget", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=5e-7)
    parser.add_argument("--beta", type=float, default=.04)
    parser.add_argument("--clip", type=float, default=.2)
    parser.add_argument("--max-samples", type=int, default=0, help="0 uses all official training questions")
    parser.add_argument("--max-steps", type=int, default=0, help="Stop after this many optimizer updates; 0 has no limit")
    parser.add_argument("--save-every", type=int, default=50, help="Optimizer steps between adapter saves")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--bertscore-model", default="roberta-large")
    parser.add_argument("--bertscore-device", choices=("cuda", "cpu"), default="cuda",
                        help="Frozen reward encoder device; CPU saves VRAM but may be slower")
    args = parser.parse_args()
    if min(args.epochs, args.gradient_accumulation, args.max_new_tokens, args.visual_token_budget, args.save_every) < 1:
        parser.error("Epochs, accumulation, token budgets and save interval must be positive.")
    if args.num_generations < 2 or args.learning_rate <= 0 or args.beta <= 0 or not 0 < args.clip < 1:
        parser.error("Need >=2 generations, positive learning rate/beta, and 0 < clip < 1.")
    if min(args.max_steps, args.max_samples) < 0:
        parser.error("Sample/step limits must be nonnegative.")
    return args


def main():
    args = parse_args()
    if not (args.adapter / "adapter_config.json").is_file():
        raise SystemExit(f"SFT adapter not found: {args.adapter}")
    if args.output.resolve() == args.adapter.resolve() or args.adapter.resolve() in args.output.resolve().parents:
        raise SystemExit("Use a separate output directory outside the source SFT adapter.")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Output is nonempty: {args.output}. Choose a new --output directory.")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required. Run this in the training Python environment.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("This script requires a BF16-capable GPU (e.g. RTX 4500 Ada).")
    set_seed(args.seed)
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)}; VRAM: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
    dataset = load_dataset("flaviagiammarino/vqa-rad")
    train = dataset["train"]  # Never update on validation or test questions.
    index = metadata_index(json.loads(args.metadata.read_text(encoding="utf-8")))
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=args.offline)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    image_processor = processor.image_processor
    pixels_per_token = (image_processor.patch_size * image_processor.merge_size) ** 2
    high = args.visual_token_budget * pixels_per_token
    image_processor.size = {"shortest_edge": min(high, 32 * pixels_per_token), "longest_edge": high}

    def load_policy(trainable):
        base = AutoModelForImageTextToText.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, local_files_only=args.offline,
            attn_implementation="sdpa")
        policy = PeftModel.from_pretrained(base, str(args.adapter), is_trainable=trainable).to(device)
        # Identical deterministic log-probabilities during rollout and updates.
        for module in policy.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        if trainable:
            policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            policy.requires_grad_(False)
        policy.config.use_cache = False
        return policy

    model = load_policy(True)
    reference = load_policy(False).eval()  # SFT epoch_1, not the unadapted base.
    scorer, reward_encoder_config = make_reward_scorer(
        args.bertscore_model, args.bertscore_device, args.offline)
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise RuntimeError("Expected only existing LoRA weights to be trainable.")
    parameters = [p for _, p in trainable]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0)
    optimizer.zero_grad(set_to_none=True)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(algorithm="on-policy GRPO; one update per rollout",
                  reward={"closed": "normalized exact match",
                          "open_weights": {"bertscore_f1": .50, "exact_match": .25, "token_f1": .25},
                          "bertscore_clamp": [0, 1], "medical_gate": "original_direction_and_opposites_v1",
                          "empty_or_conflicting_open_reward": 0},
                  reward_encoder=reward_encoder_config,
                  reference="frozen SFT adapter + original base", enable_thinking=False,
                  temperature=1.0, top_p=1.0, top_k=0, quantization=None,
                  train_questions=len(train), trainable_parameters=sum(p.numel() for p in parameters),
                  dataset_fingerprint=train._fingerprint, image_processor_size=image_processor.size,
                  source_adapter_sha256=hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
                  versions={p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft", "datasets", "bert-score")})
    (args.output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Trainable LoRA parameters:", config["trainable_parameters"])

    def save_adapter(name):
        target = args.output / name
        model.save_pretrained(target)
        processor.save_pretrained(target)
        # Full updated adapter remains relative to the original Qwen base and
        # can be loaded by evaluate_vqa.py and the existing Open WebUI service.
        print(f"Saved adapter: {target}")

    start = time.perf_counter()
    global_step = pending = seen = informative = 0
    total_reward = 0.0
    by_type = {kind: {"groups": 0, "informative": 0, "reward_sum": 0.0} for kind in ("OPEN", "CLOSED")}
    stop = False

    def optimizer_step(count):
        nonlocal global_step
        # Correct the final partial accumulation window.
        if count < args.gradient_accumulation:
            for p in parameters:
                if p.grad is not None:
                    p.grad.mul_(args.gradient_accumulation / count)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        if global_step % args.save_every == 0:
            save_adapter(f"step_{global_step}")

    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)
        if args.max_samples:
            order = order[:args.max_samples]
        for idx in order:
            sample = dict(train[idx])
            sample.update(resolve_metadata(sample, index))
            prompt = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                      for k, v in build_prompt(processor, sample).items()}
            prompt_length = prompt["input_ids"].shape[1]
            model.eval()
            completions, predictions, rewards, old_logps, ref_logps = [], [], [], [], []
            with torch.no_grad():
                for _ in range(args.num_generations):
                    generated = model.generate(
                        **prompt, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                        repetition_penalty=1.0, max_new_tokens=args.max_new_tokens,
                        use_cache=True, pad_token_id=processor.tokenizer.pad_token_id)
                    completion = generated[:, prompt_length:].detach()
                    if completion.numel() == 0:
                        raise RuntimeError("Model generated an empty token sequence.")
                    raw = processor.decode(completion[0], skip_special_tokens=True)
                    completions.append(completion)
                    predictions.append(raw)
                rewards, components = candidate_rewards(predictions, sample["answer"], sample["answer_type"], scorer)
                advantages = group_advantages(rewards)
                # All-equal rewards have zero group-relative advantage: do not
                # spend backward passes or perform a KL-only update on them.
                if any(advantages):
                    for completion in completions:
                        old_logps.append(completion_logps(model, prompt, completion, torch).detach())
                        ref_logps.append(completion_logps(reference, prompt, completion, torch).detach())
            losses, kls = [], []
            if any(advantages):
                informative += 1
                model.train()
                for completion, old, ref, advantage in zip(completions, old_logps, ref_logps, advantages):
                    current = completion_logps(model, prompt, completion, torch)
                    loss, kl = grpo_loss(current, old, ref, advantage, args.beta, args.clip, torch)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite GRPO loss; stop and inspect the saved rollout log.")
                    (loss / (args.num_generations * args.gradient_accumulation)).backward()
                    losses.append(loss.detach().item())
                    kls.append(kl.item())
                pending += 1
                if pending == args.gradient_accumulation:
                    optimizer_step(pending)
                    pending = 0
            seen += 1
            total_reward += sum(rewards) / len(rewards)
            type_stats = by_type[sample["answer_type"]]
            type_stats["groups"] += 1
            type_stats["informative"] += int(any(advantages))
            type_stats["reward_sum"] += sum(rewards) / len(rewards)
            record = {"epoch": epoch + 1, "sample_index": idx, "groups_seen": seen,
                      "optimizer_step": global_step, "question": sample["question"],
                      "reference": sample["answer"], "answer_type": sample["answer_type"],
                      "predictions": predictions, "rewards": rewards, "reward_components": components,
                      "advantages": advantages,
                      "informative": bool(any(advantages)),
                      "mean_loss": sum(losses) / len(losses) if losses else None,
                      "mean_kl": sum(kls) / len(kls) if kls else None,
                      "elapsed_seconds": time.perf_counter() - start}
            with (args.output / "rollouts.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if seen % 10 == 0 or seen == 1:
                print(f"epoch={epoch+1} questions={seen} steps={global_step} "
                      f"reward={total_reward/seen:.3f} informative={informative}/{seen} "
                      f"elapsed={(time.perf_counter()-start)/60:.1f}min "
                      f"s/question={(time.perf_counter()-start)/seen:.1f}", flush=True)
            if args.max_steps and global_step >= args.max_steps:
                stop = True
                break
        if pending:
            optimizer_step(pending)
            pending = 0
        save_adapter(f"epoch_{epoch+1}")
        if stop or (args.max_steps and global_step >= args.max_steps):
            break
    save_adapter("final")
    summary = {"groups_seen": seen, "informative_groups": informative, "optimizer_steps": global_step,
               "mean_reward": total_reward / seen if seen else None,
               "elapsed_seconds": time.perf_counter() - start,
               "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
               "seconds_per_question": (time.perf_counter() - start) / seen if seen else None,
               "estimated_full_epoch_minutes": (time.perf_counter() - start) / seen * len(train) / 60 if seen else None,
               "by_answer_type": {k: {"groups": v["groups"], "informative_groups": v["informative"],
                                      "mean_reward": v["reward_sum"] / v["groups"] if v["groups"] else None}
                                  for k, v in by_type.items()}}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if global_step == 0:
        print("No informative groups: no optimizer updates occurred. Inspect rewards before scaling up.")


if __name__ == "__main__":
    main()
