"""Reproducible VQA-RAD evaluation. Run --help without loading ML dependencies."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from medical_vqa.vqa_metrics import (clean_answer, exact_match, metadata_index, normalize_answer,
                         resolve_metadata, summarize, token_f1,
                         cluster_interval)

ROOT = Path(__file__).resolve().parent


def image_hash(image):
    rgb = image.convert("RGB")
    return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def prepare_samples(dataset, metadata, seed, split, limit):
    heldout = dataset["test"].shuffle(seed=seed, keep_in_memory=True)
    middle = len(heldout) // 2
    indices = range(middle) if split == "val" else range(middle, len(heldout))
    selected = heldout.select(indices)
    if limit:
        selected = selected.select(range(min(limit, len(selected))))
    index = metadata_index(metadata)
    samples = []
    for sample in selected:
        sample = dict(sample)
        sample.update(resolve_metadata(sample, index))
        sample["is_binary"] = sample["answer_type"] == "CLOSED" and normalize_answer(sample["answer"]) in ("yes", "no")
        sample["image_hash"] = image_hash(sample["image"])
        samples.append(sample)
    # Audit actual pixels, not ambiguous metadata names. This detects identical images,
    # not near duplicates or patient-level overlap (patient IDs are unavailable).
    train_images = {image_hash(row["image"]) for row in dataset["train"]}
    evaluated_images = {row["image_hash"] for row in samples}
    validation_images = {image_hash(row["image"]) for row in heldout.select(range(middle))}
    audit = {
        "train_images": len(train_images), "evaluated_images": len(evaluated_images),
        "train_eval_shared_images": len(train_images & evaluated_images),
        "val_eval_shared_images": len(validation_images & evaluated_images) if split == "test" else None,
        "ambiguous_or_missing_image_metadata": sum(x["image_id"] == "unknown" for x in samples),
        "unknown_organ": sum(x["image_organ"] == "unknown" for x in samples),
        "unknown_question_type": sum(x["question_type"] == "unknown" for x in samples),
        "note": "Question split; image overlap may exist. Not a patient-independent evaluation.",
    }
    return samples, audit


def build_inputs(processor, image, question, answer_type):
    instruction = "Answer with only 'yes' or 'no'." if answer_type == "CLOSED" else "Answer briefly."
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": f"{question}\n{instruction}"},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return processor(text=[text], images=[image], return_tensors="pt")


def score_prediction(sample, raw):
    prediction = clean_answer(raw)
    return {
        "predicted": prediction,
        "is_correct": exact_match(prediction, sample["answer"]),
        "token_f1": token_f1(prediction, sample["answer"]) if sample["answer_type"] == "OPEN" else None,
    }


def progress_signature(samples, args, name):
    config = {k: str(v) for k, v in vars(args).items()
              if k not in ("resume", "overwrite", "bootstrap", "bertscore", "bertscore_model",
                           "rescore", "bertscore_threshold", "bertscore_device")}
    identity = [(s["image_hash"], s["question"], s["answer"], s["answer_type"]) for s in samples]
    # A changed adapter must never reuse predictions from its previous weights.
    weights = []
    if name == "finetuned":
        for p in sorted(args.adapter.glob("adapter*")):
            weights.append((p.name, p.stat().st_size, p.stat().st_mtime_ns))
    payload = json.dumps(["nonbinary-closed-v1", name, config, identity, weights], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def load_progress(path, signature):
    with path.open(encoding="utf-8") as handle:
        header = json.loads(next(handle))
        if header != {"signature": signature}:
            raise ValueError(f"Incompatible progress file: {path}. Use a new --output path.")
        lines = list(handle)
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            # An interrupted append may leave only the final line incomplete.
    return rows


def evaluate_model(model, processor, samples, args, name, torch):
    from tqdm import tqdm

    model.eval()
    details = []
    progress = args.output.with_name(args.output.stem + f".{name}.progress.jsonl")
    signature = progress_signature(samples, args, name)
    if progress.exists() and args.resume:
        details = load_progress(progress, signature)
        for i, row in enumerate(details):
            if i >= len(samples) or row["index"] != i or row["image_hash"] != samples[i]["image_hash"]:
                raise ValueError(f"Invalid progress sequence: {progress}")
            row.update(score_prediction(samples[i], row["raw_prediction"]))
        print(f"Resuming {name}: {len(details)}/{len(samples)} predictions")
    elif progress.exists() and not args.overwrite:
        raise ValueError(f"Progress already exists: {progress}. Use --resume or a new --output.")
    progress.parent.mkdir(parents=True, exist_ok=True)
    temporary = progress.with_suffix(progress.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"signature": signature}) + "\n")
        for row in details:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(progress)
    for i in tqdm(range(len(details), len(samples)), initial=len(details), total=len(samples), desc=name):
        sample = samples[i]
        binary = sample["is_binary"]
        inputs = build_inputs(processor, sample["image"], sample["question"], "CLOSED" if binary else "OPEN")
        inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        length = inputs["input_ids"].shape[1]
        budget = args.closed_tokens if binary else args.open_tokens
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                                    pad_token_id=processor.tokenizer.pad_token_id,
                                    eos_token_id=model.generation_config.eos_token_id)
        generated = output[0][length:]
        raw = processor.decode(generated, skip_special_tokens=True)
        reference = sample["answer"]
        details.append({
            "index": i, "image_hash": sample["image_hash"], "image_id": sample["image_id"],
            "question": sample["question"], "ground_truth": reference,
            "raw_prediction": raw,
            "answer_type": sample["answer_type"], "image_organ": sample["image_organ"],
            "question_type": sample["question_type"], "metadata_matches": sample["metadata_matches"],
            **score_prediction(sample, raw), "is_binary": binary, "generated_tokens": len(generated),
            "hit_token_budget": len(generated) >= budget,
        })
        with progress.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(details[-1], ensure_ascii=False) + "\n")
    return {"model_name": name, "details": details}


def add_bertscore(results, model_name, device="cpu", offline=False):
    # One encoder load for all saved answers. No VQA model or images are needed.
    from bert_score import score
    from bert_score.utils import model2layers
    from huggingface_hub import snapshot_download

    layers = model2layers.get(model_name)
    if layers is None:
        raise ValueError("Use a supported BERTScore model name, e.g. roberta-large.")
    # Resolve a local snapshot to avoid tokenizer versions that probe the Hub
    # even with local_files_only=True. This does not load the Qwen VQA model.
    local_model = snapshot_download(model_name, local_files_only=offline)
    rows = [r for result in results.values() for r in result["details"] if r["answer_type"] == "OPEN"]
    score_hash = None
    if rows:
        print(f"Scoring {len(rows)} saved open answers with {model_name} ({device}); no VQA generation.", flush=True)
        (_, _, f1), score_hash = score(
            [r["predicted"] for r in rows], [r["ground_truth"] for r in rows],
            model_type=local_model, num_layers=layers, lang="en", device=device,
            batch_size=16, rescale_with_baseline=False, return_hash=True, verbose=True)
        for row, value in zip(rows, f1.tolist()):
            row["bertscore_f1"] = value
    return {"model": model_name, "snapshot": str(local_model), "num_layers": layers,
            "rescale_with_baseline": False, "idf": False, "hash": score_hash,
            "version": importlib.metadata.version("bert-score")}


def finish_output(output, args):
    results = {name: output[name] for name in ("zero_shot", "finetuned") if name in output}
    if not results:
        raise ValueError("No zero_shot/finetuned predictions found in input JSON.")
    for result in results.values():
        for row in result["details"]:
            row.update(score_prediction({"answer": row["ground_truth"], "answer_type": row["answer_type"]},
                                        row.get("raw_prediction", row["predicted"])))
    cached = output.get("scoring", {})
    reuse = (cached.get("model") == args.bertscore_model and cached.get("num_layers") == 17
             and cached.get("rescale_with_baseline") is False and cached.get("idf") is False
             and all("bertscore_f1" in r for result in results.values()
                     for r in result["details"] if r["answer_type"] == "OPEN"))
    if reuse:
        print("Reusing saved BERTScore values; no model inference or encoder scoring.")
        scoring = dict(cached)
    else:
        scoring = add_bertscore(results, args.bertscore_model, args.bertscore_device, args.offline)
    scoring.update(threshold=None, medical_gate=None,
                   weights={"bertscore_f1": .50, "exact_match": .25, "token_f1": .25},
                   bertscore_clamp=[0, 1], display="percent; stored core metrics use 0..1",
                   overall="(closed EM sum + open weighted score sum) / total questions",
                   timestamp_utc=datetime.now(timezone.utc).isoformat())
    for result in results.values():
        result.update(summarize(result["details"], args.bootstrap, args.seed,
                                open_scoring="weighted"))
    output.update(schema_version=4, scoring=scoring)
    output["comparison"] = None
    if len(results) == 2:
        base_rows, tuned_rows = results["zero_shot"]["details"], results["finetuned"]["details"]
        if len(base_rows) != len(tuned_rows):
            raise ValueError("Base and tuned prediction counts do not match.")
        deltas = []
        for base, tuned in zip(base_rows, tuned_rows):
            for key in ("image_hash", "question", "ground_truth", "answer_type"):
                if base[key] != tuned[key]:
                    raise ValueError(f"Paired sample mismatch: {key}")
            deltas.append({"image_hash": base["image_hash"],
                           "delta": tuned["score"] - base["score"]})
        output["comparison"] = {
            "overall_score_delta": sum(r["delta"] for r in deltas) / len(deltas) if deltas else None,
            "paired_image_bootstrap_95": cluster_interval(deltas, "delta", args.bootstrap, args.seed)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(args.output)
    for name, result in results.items():
        print(name)
        for key, value in result["percentages"].items():
            print(f"  {key}: {value:.2f}%" if value is not None else f"  {key}: N/A")
    print(f"Saved {args.output}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--adapter", type=Path, default=ROOT / "checkpoints/epoch_1")
    parser.add_argument("--mode", choices=("compare", "base", "adapter"), default="compare")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--samples", type=int, default=0, help="0 uses the full selected split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--closed-tokens", type=int, default=10)
    parser.add_argument("--open-tokens", type=int, default=40)
    parser.add_argument("--visual-token-budget", type=int, default=1024)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--metadata", type=Path, default=ROOT / "VQA_RAD_Dataset_Public.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/eval_results_weighted.json")
    parser.add_argument("--rescore", type=Path, help="Recompute metrics from a saved results JSON; never runs VQA inference")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse saved predictions with matching settings")
    parser.add_argument("--offline", action="store_true", help="Use cached dataset/model files only")
    parser.add_argument("--bertscore", action="store_true", help="Compatibility flag; BERTScore is now always included")
    parser.add_argument("--bertscore-model", default="roberta-large")
    parser.add_argument("--bertscore-device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.samples < 0 or args.bootstrap < 0 or min(args.closed_tokens, args.open_tokens, args.visual_token_budget) <= 0:
        parser.error("Samples/bootstrap must be nonnegative; token budgets must be positive.")
    return args


def main():
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"Output already exists: {args.output}. Choose --output or use --overwrite.")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    if args.rescore:
        source = args.rescore.read_bytes()
        output = json.loads(source)
        output["rescoring"] = {"source": str(args.rescore.resolve()),
                               "source_sha256": hashlib.sha256(source).hexdigest(),
                               "vqa_inference_rerun": False}
        finish_output(output, args)
        return
    if args.mode != "base" and not (args.adapter / "adapter_config.json").is_file():
        raise SystemExit(f"PEFT adapter not found: {args.adapter}")
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed
    from peft import PeftModel

    set_seed(args.seed)
    dataset = load_dataset("flaviagiammarino/vqa-rad")
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    samples, audit = prepare_samples(dataset, metadata, args.seed, args.split, args.samples)
    print("Dataset audit:", json.dumps(audit, indent=2))
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=args.offline)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    # Derive pixels/token from the actual processor geometry.
    image_processor = processor.image_processor
    patch = image_processor.patch_size
    merge = image_processor.merge_size
    pixels_per_token = (patch * merge) ** 2
    high = args.visual_token_budget * pixels_per_token
    image_processor.size = {"shortest_edge": min(high, 32 * pixels_per_token), "longest_edge": high}
    results = {}
    modes = ("base", "adapter") if args.mode == "compare" else (args.mode,)
    for mode in modes:
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
            torch.float16 if torch.cuda.is_available() else torch.float32)
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=dtype, attn_implementation="sdpa",
            local_files_only=args.offline)
        model = model.to("cuda:0" if torch.cuda.is_available() else "cpu")
        if mode == "adapter":
            model = PeftModel.from_pretrained(model, str(args.adapter))
        key = "zero_shot" if mode == "base" else "finetuned"
        results[key] = evaluate_model(model, processor, samples, args, key, torch)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    packages = {}
    for package in ("torch", "transformers", "peft", "datasets", "bert-score"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(enable_thinking=False, do_sample=False, image_processor_size=image_processor.size,
                  dataset_fingerprints={k: v._fingerprint for k, v in dataset.items()},
                  metadata_sha256=hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
                  adapter_config=json.loads((args.adapter / "adapter_config.json").read_text()) if args.mode != "base" else None,
                  versions=packages, timestamp_utc=datetime.now(timezone.utc).isoformat())
    output = {"config": config, "dataset_audit": audit, **results}
    finish_output(output, args)


if __name__ == "__main__":
    main()
