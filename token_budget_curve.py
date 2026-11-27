"""
token_budget_curve.py

目的:
    扫「视觉 token 预算」, 量它对 VLM 准确率 / 显存 / 延迟的影响, 输出曲线图和 CSV。

为什么需要单独一个脚本:
    项目原来用 MAX_PIXELS = 112*28*28 控制图片分辨率, 但实测 transformers 5.5.0 的
    Qwen3VLProcessor 会【静默忽略】传给 processor(...) 的 max_pixels 参数,
    图片实际按原生分辨率进入模型。真正生效的开关是
    processor.image_processor.size 里的 longest_edge / shortest_edge。
    先用 --dry-run 可以在不加载模型的情况下看到这层映射关系。

token 换算:
    Qwen VL 的 1 个视觉 token = patch_size(16) x merge_size(2) = 32x32 = 1024 像素
    => 目标 token 数 T 对应 longest_edge = T * 1024
    所以 token 与像素是线性关系, 扫 token 等价于扫分辨率上限。

用法:
    python token_budget_curve.py --dry-run
    python token_budget_curve.py --samples 60                    # 快速版
    python token_budget_curve.py --samples 226                   # 完整版
    python token_budget_curve.py --budgets 32,64,112,144,256,512,0
    python token_budget_curve.py --force-budget                  # 强制上采样到目标 token

    数据集走本地缓存、不联外网时:
        $env:HF_HUB_OFFLINE="1"; $env:HF_DATASETS_OFFLINE="1"

budget 取值说明:
    正整数 = 视觉 token 上限; 0 = 不设上限 (复现当前"原生分辨率"的行为)
"""

import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
DEFAULT_ADAPTER = "./checkpoints/epoch_3"
LOCAL_JSON_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "VQA_RAD_Dataset_Public.json"
)

SEED = 42
TEST_SAMPLES = 226

# 每个视觉 token 覆盖的像素: patch(16) * merge(2) = 32 -> 32*32
PX_PER_TOKEN = (16 * 2) ** 2

# 关闭上限时用的值, 与模型自带的 processor_config.json 一致
UNCAPPED_PX = 16777216

DEFAULT_BUDGETS = "32,64,112,144,256,512,0"

BERTSCORE_THRESHOLD = 0.85

STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "is", "are", "there", "and", "to",
    "at", "with", "this", "image", "patient", "no", "not", "it",
}


# ---------------------------------------------------------------------------
# 视觉 token 预算控制
# ---------------------------------------------------------------------------
def set_visual_budget(processor, tokens, force=False):
    """
    把处理器的图片像素上限设成 tokens * 1024。

    tokens = 0 表示不设上限 (恢复原生分辨率行为)。
    force=True 时同时把下限拉到目标值, 强制上采样 -> 图片正好落在目标 token 数,
    用来回答"给更多 token 会怎样"。

    返回实际写入的 size 字典, 便于记录。
    """
    if tokens <= 0:
        size = {"shortest_edge": 65536, "longest_edge": UNCAPPED_PX}
    else:
        hi = int(tokens) * PX_PER_TOKEN
        lo = hi if force else min(hi, 32 * PX_PER_TOKEN)
        size = {"shortest_edge": lo, "longest_edge": hi}

    processor.image_processor.size = size
    return size


def describe_budget(tokens):
    if tokens <= 0:
        return "uncapped (native resolution)"
    return f"{tokens} tokens  -> longest_edge={tokens * PX_PER_TOKEN}px"


# ---------------------------------------------------------------------------
# 元数据 / 数据集
# ---------------------------------------------------------------------------
def load_local_metadata(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    print(f"[data] local metadata: {len(metadata)} entries")
    return metadata


def build_metadata_map(full_metadata):
    meta_map = {}
    for item in full_metadata:
        q = item["question"].strip().lower()
        a = str(item["answer"]).strip().lower()
        meta_map[(q, a)] = {
            "image_organ": item.get("image_organ", "unknown"),
            "answer_type": item.get("answer_type", "OPEN"),
            "question_type": item.get("question_type", "other"),
            "image_id": item.get("image_name", ""),
        }
    return meta_map


def add_metadata(example, meta_map):
    q = example["question"].strip().lower()
    a = str(example["answer"]).strip().lower()
    meta = meta_map.get((q, a), {})
    example["image_organ"] = meta.get("image_organ", "unknown")
    example["answer_type"] = meta.get("answer_type", "OPEN")
    example["question_type"] = meta.get("question_type", "other")
    example["image_id"] = meta.get("image_id", "")
    return example


def load_test_split(n_samples):
    """
    与 evaluate.py 完全一致的切分:
    test shuffle(seed=42) 的后一半, 取前 n_samples 条。保证两边数字可比。
    """
    from datasets import load_dataset

    vqa_rad = load_dataset("flaviagiammarino/vqa-rad")
    raw_test = vqa_rad["test"].shuffle(seed=SEED)
    split_idx = len(raw_test) // 2
    test_split = raw_test.select(range(split_idx, len(raw_test)))
    samples = test_split.select(range(min(n_samples, len(test_split))))

    meta_map = build_metadata_map(load_local_metadata(LOCAL_JSON_PATH))
    samples = samples.map(partial(add_metadata, meta_map=meta_map))
    print(f"[data] test samples: {len(samples)}")
    return samples


# ---------------------------------------------------------------------------
# 推理
# ---------------------------------------------------------------------------
def build_inputs(processor, image, question, answer_type):
    """
    注意: 这里【不】传 max_pixels —— 它在当前 transformers 版本下不生效,
    分辨率完全由 processor.image_processor.size 决定。
    """
    if answer_type == "CLOSED":
        instruction = f"{question}\nAnswer with only 'yes' or 'no':"
    else:
        instruction = f"{question}\nAnswer briefly."

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": instruction},
        ],
    }]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,          # 与训练时一致, 不要思维链
    )
    return processor(text=[text], images=[image], return_tensors="pt")


def clean_text(text):
    text = re.sub(r"<think>.*?</think>\n*", "", text, flags=re.DOTALL)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(
        r"^(based on [^,]+,\s*|the (answer|finding|image) (is|shows)\s*[:–-]?\s*)",
        "", text, flags=re.IGNORECASE,
    )
    text = re.split(r"[.\n]", text)[0]
    return text.strip().rstrip(".").rstrip("。")


@torch.no_grad()
def generate_answer(model, processor, inputs, answer_type):
    input_len = inputs["input_ids"].shape[1]
    max_new = 10 if answer_type == "CLOSED" else 40
    outputs = model.generate(
        **inputs, max_new_tokens=max_new, do_sample=False,
        pad_token_id=processor.tokenizer.eos_token_id,
    )
    generated = processor.decode(outputs[0][input_len:], skip_special_tokens=True)
    return clean_text(generated)


def count_visual_tokens(processor, inputs):
    ids = inputs["input_ids"][0]
    pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    return int((ids == pad_id).sum())


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def extract_closed_pred(pred):
    p = pred.lower().strip()
    for token in p.split():
        if token in ("yes", "no"):
            return token
    if p.startswith("yes"):
        return "yes"
    if p.startswith("no"):
        return "no"
    return "unknown"


def content_words(s):
    return [t for t in re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split()
            if t not in STOPWORDS]


def content_token_f1(pred, gt):
    """
    内容词级别的 token F1。BERTScore 在短医学短语上会给虚高分
    (例如 ascending colon / aorta 能到 0.88), 这个指标用来交叉验证。
    """
    p, g = content_words(pred), content_words(gt)
    if not p or not g:
        return 0.0
    overlap = sum((Counter(p) & Counter(g)).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(g)
    return 2 * prec * rec / (prec + rec)


DIRECTION_KEYWORDS = [
    "left", "right", "bilateral", "unilateral",
    "anterior", "posterior", "superior", "inferior",
    "upper", "lower", "proximal", "distal",
]
MEDICAL_OPPOSITES = [
    ("yes", "no"), ("normal", "abnormal"),
    ("enlarged", "normal"), ("enlarged", "small"),
]


def direction_conflict(pred, gt):
    """预测与标准答案在方向词/反义词上直接冲突 -> 判错。"""
    pset, gset = set(pred.lower().split()), set(gt.lower().split())
    for w in DIRECTION_KEYWORDS:
        if (w in pset) != (w in gset):
            return True
    for a, b in MEDICAL_OPPOSITES:
        if (a in pset and b in gset) and not (b in pset or a in gset):
            return True
        if (b in pset and a in gset) and not (a in pset or b in gset):
            return True
    return False


def compute_bertscore(preds, refs, device="cpu"):
    """批量算 BERTScore, 比逐条快很多。"""
    if not preds:
        return []
    from evaluate import load

    bertscore = load("bertscore")
    res = bertscore.compute(predictions=preds, references=refs,
                            lang="en", batch_size=16, device=device)
    return res["f1"]


# ---------------------------------------------------------------------------
# 单个 budget 的评测
# ---------------------------------------------------------------------------
def evaluate_at_budget(model, processor, samples, tokens, force_budget=False,
                       bert_device="cpu"):
    size = set_visual_budget(processor, tokens, force=force_budget)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    details = []
    vis_tokens, prompt_tokens, latencies = [], [], []
    open_preds, open_refs = [], []

    t0 = time.time()
    for i, sample in enumerate(samples):
        image = sample["image"]
        question = sample["question"]
        gt = sample["answer"]
        answer_type = sample["answer_type"]

        inputs = build_inputs(processor, image, question, answer_type)
        n_vis = count_visual_tokens(processor, inputs)
        n_prompt = int(inputs["input_ids"].shape[1])
        inputs = {k: (v.cuda() if isinstance(v, torch.Tensor) else v)
                  for k, v in inputs.items()}

        t1 = time.time()
        pred = generate_answer(model, processor, inputs, answer_type)
        latencies.append(time.time() - t1)

        if answer_type == "CLOSED":
            is_correct = extract_closed_pred(pred) == gt.lower().strip()
        else:
            open_preds.append(pred)
            open_refs.append(gt)
            is_correct = None          # 稍后批量补

        vis_tokens.append(n_vis)
        prompt_tokens.append(n_prompt)
        details.append({
            "index": i,
            "question": question,
            "ground_truth": gt,
            "predicted": pred,
            "answer_type": answer_type,
            "image_organ": sample["image_organ"],
            "question_type": sample["question_type"],
            "visual_tokens": n_vis,
            "prompt_tokens": n_prompt,
            "closed_correct": is_correct,
        })

        if (i + 1) % 25 == 0:
            print(f"      {i + 1}/{len(samples)}  vis_tok={n_vis}  "
                  f"prompt_tok={n_prompt}", flush=True)

    wall = time.time() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9

    # ---- 批量算开放题指标 ----
    open_f1 = compute_bertscore(open_preds, open_refs, device=bert_device)
    open_details = [d for d in details if d["answer_type"] != "CLOSED"]
    for det, pred, ref, f1 in zip(open_details, open_preds, open_refs, open_f1):
        inter = content_token_f1(pred, ref)
        bert_ok = (f1 >= BERTSCORE_THRESHOLD) and not direction_conflict(pred, ref)
        det["bertscore_f1"] = round(float(f1), 4)
        det["content_f1"] = round(inter, 4)
        det["bert_correct"] = bool(bert_ok)
        det["strict_correct"] = bool(bert_ok and inter >= 0.5)

    closed = [d for d in details if d["answer_type"] == "CLOSED"]
    n = len(details)

    closed_acc = (sum(d["closed_correct"] for d in closed) / len(closed)
                  if closed else 0.0)
    bert_acc = (sum(d["bert_correct"] for d in open_details) / len(open_details)
                if open_details else 0.0)
    strict_acc = (sum(d["strict_correct"] for d in open_details)
                  / len(open_details) if open_details else 0.0)
    closed_hits = sum(d["closed_correct"] for d in closed)

    return {
        "budget_tokens": tokens,
        "size": size,
        "mean_visual_tokens": sum(vis_tokens) / len(vis_tokens),
        "max_visual_tokens": max(vis_tokens),
        "mean_prompt_tokens": sum(prompt_tokens) / len(prompt_tokens),
        "max_prompt_tokens": max(prompt_tokens),
        "closed_accuracy": closed_acc,
        "open_accuracy_bertscore": bert_acc,
        "open_accuracy_strict": strict_acc,
        "open_bertscore_mean": (sum(open_f1) / len(open_f1)) if open_f1 else 0.0,
        "open_content_f1_mean": (
            sum(d["content_f1"] for d in open_details) / len(open_details)
            if open_details else 0.0),
        "overall_bertscore_accuracy": (
            (closed_hits + sum(d["bert_correct"] for d in open_details)) / n
            if n else 0.0),
        "overall_strict_accuracy": (
            (closed_hits + sum(d["strict_correct"] for d in open_details)) / n
            if n else 0.0),
        "peak_vram_gb": peak_vram_gb,
        "mean_latency_s": sum(latencies) / len(latencies),
        "wall_s": wall,
        "n_samples": n,
        "details": details,
    }


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
CSV_COLS = ["budget_tokens", "mean_visual_tokens", "mean_prompt_tokens",
            "closed_accuracy", "open_accuracy_bertscore", "open_accuracy_strict",
            "open_bertscore_mean", "open_content_f1_mean",
            "overall_bertscore_accuracy", "overall_strict_accuracy",
            "peak_vram_gb", "mean_latency_s", "wall_s"]


def write_csv(path, results):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f"[out] CSV -> {path}")


def plot_curve(path, results):
    xs = [r["mean_visual_tokens"] for r in results]
    labels = [
        ("native" if r["budget_tokens"] <= 0 else str(r["budget_tokens"]))
        for r in results
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0][0]
    ax.plot(xs, [r["closed_accuracy"] * 100 for r in results], "o-",
            label="closed (yes/no)")
    ax.plot(xs, [r["open_accuracy_bertscore"] * 100 for r in results], "s-",
            label="open (BERTScore>=.85)")
    ax.plot(xs, [r["open_accuracy_strict"] * 100 for r in results], "^-",
            label="open (strict: BERTScore + content-F1>=.5)")
    ax.plot(xs, [r["overall_strict_accuracy"] * 100 for r in results], "d--",
            label="overall strict")
    ax.set_xlabel("mean visual tokens per image")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Accuracy vs visual token budget")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0][1]
    ax.plot(xs, [r["mean_latency_s"] for r in results], "o-", color="tab:red")
    ax.set_xlabel("mean visual tokens per image")
    ax.set_ylabel("mean latency (s / sample)")
    ax.set_title("Latency vs visual token budget")
    ax.grid(alpha=0.3)

    ax = axes[1][0]
    ax.plot(xs, [r["peak_vram_gb"] for r in results], "o-", color="tab:green")
    ax.set_xlabel("mean visual tokens per image")
    ax.set_ylabel("peak VRAM (GB)")
    ax.set_title("Peak VRAM vs visual token budget")
    ax.grid(alpha=0.3)

    ax = axes[1][1]
    ys = [r["mean_prompt_tokens"] for r in results]
    ax.plot(xs, ys, "o-", color="tab:purple")
    for x, y, lab in zip(xs, ys, labels):
        ax.annotate(lab, (x, y), fontsize=7,
                    textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("mean visual tokens per image")
    ax.set_ylabel("mean prompt tokens")
    ax.set_title("Context length vs visual token budget")
    ax.grid(alpha=0.3)

    fig.suptitle("VQA-RAD — visual token budget sweep", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[out] figure -> {path}")


def print_table(results):
    print()
    print("=" * 104)
    print(f"{'budget':>8} {'vis_tok':>8} {'prompt_tok':>11} "
          f"{'closed':>8} {'open_bs':>8} {'open_str':>9} "
          f"{'VRAM GB':>8} {'lat_s':>7}")
    print("-" * 104)
    for r in results:
        tag = "native" if r["budget_tokens"] <= 0 else str(r["budget_tokens"])
        print(f"{tag:>8} {r['mean_visual_tokens']:>8.1f} "
              f"{r['mean_prompt_tokens']:>11.1f} "
              f"{r['closed_accuracy'] * 100:>7.1f}% "
              f"{r['open_accuracy_bertscore'] * 100:>7.1f}% "
              f"{r['open_accuracy_strict'] * 100:>8.1f}% "
              f"{r['peak_vram_gb']:>8.2f} {r['mean_latency_s']:>7.3f}")
    print("=" * 104)


# ---------------------------------------------------------------------------
# dry-run: 只看像素 <-> token 映射, 不需要数据集, 也不需要等模型加载
# ---------------------------------------------------------------------------
def dry_run(budgets, force):
    import numpy as np
    from PIL import Image
    from transformers import AutoProcessor

    print(f"[dry-run] loading processor: {DEFAULT_MODEL}")
    processor = AutoProcessor.from_pretrained(DEFAULT_MODEL,
                                              trust_remote_code=True)
    ip = processor.image_processor
    print(f"          patch_size={ip.patch_size} merge_size={ip.merge_size} "
          f"-> {PX_PER_TOKEN} px per visual token")
    print(f"          default size = {ip.size}")
    print()

    pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    for side in (256, 512, 1024):
        img = Image.fromarray(
            (np.random.rand(side, side, 3) * 255).astype("uint8"))
        natural = side * side / PX_PER_TOKEN
        print(f"  input {side}x{side} = {side * side}px "
              f"(~{natural:.0f} tokens if uncapped)")
        for b in budgets:
            set_visual_budget(processor, b, force=force)
            out = processor(
                text=["<|vision_start|><|image_pad|><|vision_end|>"],
                images=[img], return_tensors="pt",
            )
            n = int((out["input_ids"] == pad_id).sum())
            grid = out["image_grid_thw"].tolist()
            tag = "uncapped" if b <= 0 else str(b)
            print(f"     budget {tag:>8}  grid={str(grid):<14} "
                  f"actual_visual_tokens={n:>5}")
        print()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER,
                    help="LoRA adapter 路径; 传空字符串则只加载基座")
    ap.add_argument("--samples", type=int, default=TEST_SAMPLES)
    ap.add_argument("--budgets", default=DEFAULT_BUDGETS,
                    help="逗号分隔的视觉 token 预算; 0 = 不设上限")
    ap.add_argument("--force-budget", action="store_true",
                    help="同时抬升下限, 强制上采样到目标 token 数")
    ap.add_argument("--out-dir", default="./results")
    ap.add_argument("--tag", default="token_budget")
    ap.add_argument("--bertscore-device", default="cpu",
                    choices=["cpu", "cuda"])
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印像素<->token 映射, 不加载模型、不读数据集")
    args = ap.parse_args()

    budgets = [int(b) for b in args.budgets.split(",") if b.strip() != ""]

    if args.dry_run:
        dry_run(budgets, args.force_budget)
        return

    from transformers import AutoModelForImageTextToText, AutoProcessor

    try:
        from peft import PeftModel
    except ImportError:
        PeftModel = None

    print("=" * 104)
    print("Visual token budget sweep")
    print("=" * 104)
    print(f"model   : {args.model}")
    print(f"adapter : {args.adapter or '(none)'}")
    print(f"budgets : {budgets}  (0 = uncapped)")
    print(f"force   : {args.force_budget}")
    print(f"samples : {args.samples}")
    print()

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    )
    if args.adapter:
        if PeftModel is None:
            raise ImportError("需要 peft 才能加载 LoRA adapter")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    print(f"[model] loaded, VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    samples = load_test_split(args.samples)

    results = []
    for b in budgets:
        print()
        print("-" * 104)
        print(f"[budget] {describe_budget(b)}")
        r = evaluate_at_budget(model, processor, samples, b,
                               force_budget=args.force_budget,
                               bert_device=args.bertscore_device)
        results.append(r)
        print(f"         vis_tok={r['mean_visual_tokens']:.1f} "
              f"closed={r['closed_accuracy'] * 100:.1f}% "
              f"open_bs={r['open_accuracy_bertscore'] * 100:.1f}% "
              f"open_strict={r['open_accuracy_strict'] * 100:.1f}% "
              f"vram={r['peak_vram_gb']:.2f}GB "
              f"lat={r['mean_latency_s']:.3f}s")

    os.makedirs(args.out_dir, exist_ok=True)
    fig_dir = os.path.join(args.out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    json_path = os.path.join(args.out_dir, f"{args.tag}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "results": results},
                  f, indent=2, ensure_ascii=False)
    print(f"[out] JSON -> {json_path}")

    write_csv(os.path.join(args.out_dir, f"{args.tag}.csv"), results)
    plot_curve(os.path.join(fig_dir, f"{args.tag}.png"), results)
    print_table(results)


if __name__ == "__main__":
    main()
