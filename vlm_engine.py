"""
vlm_engine.py

推理引擎实现, 由 serve_api.py (OpenAI 兼容服务) 调用。
使用 PyTorch、Transformers 和 PEFT 加载模型并执行两段式生成。

关键设计:

1. 视觉 token 预算 —— 只有一个固定值 VISUAL_TOKEN_BUDGET。
   当前 transformers 版本的 Qwen3VLProcessor 会静默忽略传给 processor(...) 的
   max_pixels（实测: 1024x1024 的图在 max_pixels=87808 下依然不被裁剪),
   真正生效的是 image_processor.size。

   取值理由: 训练时 MAX_PIXELS 同样没生效, 所以模型实际是在【原生分辨率】上训练的；
   VQA-RAD 图片多为 512x512 ≈ 256 个视觉 token。取 1024 意味着这个上限
   对训练分布不构成任何裁剪（不会造成训练/推理分辨率错配），
   同时给异常大的输入兜底, 避免 8G 显存被打爆。

2. 思维链 —— 默认关闭, 且长度可控。
   模型的 chat_template.jinja 只暴露 enable_thinking 一个布尔开关, 没有
   thinking_budget / /no_think / reasoning_effort（已核对模板源码）。
   所以长度只能从生成流程上管, 走两段式:
       阶段 1  只生成思维链, 硬上限 think_budget, 遇到 </think> 立即停
       阶段 2  若思维链被截断, 手动补 </think> 再作答
   这样思维链长度有硬上界, 且无论多长都一定拿得到正式答案。
"""

import re
from threading import Thread

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers import StoppingCriteriaList, StopStringCriteria
from transformers import TextIteratorStreamer


DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
DEFAULT_ADAPTER = "./checkpoints/epoch_3"

# patch_size(16) * merge_size(2) = 32 -> 每个视觉 token 覆盖 32x32 = 1024 像素
PX_PER_TOKEN = (16 * 2) ** 2

# 唯一的视觉 token 预算, 见文件头说明
VISUAL_TOKEN_BUDGET = 1024

THINK_CLOSE = "</think>"

# 思维链默认关闭
DEFAULT_ENABLE_THINKING = False
DEFAULT_THINK_BUDGET = 128
DEFAULT_ANSWER_BUDGET = 128

SYSTEM_PROMPT = (
    "你是一名放射科助手。请只根据图像中可见的证据回答，答案尽量简短；"
    "如果不确定，直接回答你无法从图像判断。"
)

# 打开思维链时追加的指令, 用来压低无意义的长推理
THINK_STYLE_HINT = (
    "在 <think> 中只做必要的简短推理（2-4 句），不要重复题目、不要来回推翻自己，"
    "然后立刻给出结论。"
)


# ---------------------------------------------------------------------------
# 文本工具
# ---------------------------------------------------------------------------
_PARTIAL_TAG = re.compile(r"<[^<>]*$")     # 流式过程中还没闭合的半个标签


def split_thinking(raw):
    """把 '<think>...</think>answer' 拆成 (thinking, answer)；流式中途也能用。"""
    text = raw
    if "<think>" not in text and THINK_CLOSE in text:
        text = text.split(THINK_CLOSE, 1)[1]      # 空 think 块, 丢掉
    if "<think>" not in text:
        return "", text.strip()

    after = text.split("<think>", 1)[1]
    if THINK_CLOSE in after:
        thinking, _, answer = after.partition(THINK_CLOSE)
        return thinking.strip(), answer.strip()
    return after.strip(), ""


def clean_generated(text):
    """去掉控制标签 + 流式中途的半个标签, 便于安全地边生成边显示。"""
    for tag in ("<think>", THINK_CLOSE, "<|im_end|>", "<|im_start|>"):
        text = text.replace(tag, "")
    return _PARTIAL_TAG.sub("", text).strip()


def diff_text(prev, cur):
    """
    求 cur 相对 prev 的新增部分, 返回 (delta, cur)。
    cur 不是 prev 的前缀时（清洗导致回缩）退化为返回全量, 保证 delta 可拼接。
    """
    if cur.startswith(prev):
        return cur[len(prev):], cur
    return cur, cur


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
def load_model(model_id=DEFAULT_MODEL, adapter_path=DEFAULT_ADAPTER):
    print(f"[engine] processor: {model_id}")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    print(f"[engine] model: {model_id}")
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path:
        from peft import PeftModel

        print(f"[engine] LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    if torch.cuda.is_available():
        print(f"[engine] VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model, processor


def set_visual_budget(processor, tokens=VISUAL_TOKEN_BUDGET):
    """改 image_processor.size —— 唯一生效的分辨率开关。"""
    if tokens <= 0:
        size = {"shortest_edge": 65536, "longest_edge": 16777216}
    else:
        hi = int(tokens) * PX_PER_TOKEN
        size = {"shortest_edge": min(hi, 32 * PX_PER_TOKEN), "longest_edge": hi}
    processor.image_processor.size = size
    return size


def count_visual_tokens(processor, input_ids):
    pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    return int((input_ids[0] == pad_id).sum())


# ---------------------------------------------------------------------------
# 输入构造
# ---------------------------------------------------------------------------
def build_generation_inputs(processor, image, question, enable_thinking,
                            history=None):
    """
    history: [(role, text), ...] 之前的多轮对话, 只带文本。
    """
    system = SYSTEM_PROMPT + ("\n" + THINK_STYLE_HINT if enable_thinking else "")
    messages = [{"role": "system", "content": system}]
    for role, text in (history or []):
        messages.append({"role": role, "content": text})

    if image is not None:
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        })
    else:
        messages.append({"role": "user", "content": question})

    # enable_thinking 透传给 chat template:
    #   True  -> 模板写 '<think>\n',   模型先推理再作答
    #   False -> 模板写 '<think>\n\n</think>\n\n', 直接作答
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    if image is not None:
        return processor(text=[text], images=[image], return_tensors="pt")
    return processor(text=[text], return_tensors="pt")


def make_continuation_inputs(processor, base_inputs, stage1_full_ids):
    """
    构造第二阶段（正式作答）的输入。

    stage1_full_ids = 阶段 1 生成的完整序列（prompt + 思维链）。
    如果模型没自己闭合 </think>（说明思维链被预算截断），这里替它补上,
    强制它进入作答状态 —— 这就是"思维链再长也拿得到答案"的保证。

    返回 (inputs, 思维链是否本来就已闭合)。
    """
    text1 = processor.tokenizer.decode(stage1_full_ids[0], skip_special_tokens=True)
    closed = THINK_CLOSE in text1
    cont = "\n" if closed else (THINK_CLOSE + "\n")

    cont_ids = processor.tokenizer.encode(cont, add_special_tokens=False)
    cont_t = torch.tensor([cont_ids], dtype=stage1_full_ids.dtype,
                          device=stage1_full_ids.device)
    new_ids = torch.cat([stage1_full_ids, cont_t], dim=1)

    out = {k: v for k, v in base_inputs.items()
           if k not in ("input_ids", "attention_mask")}
    out["input_ids"] = new_ids
    out["attention_mask"] = torch.ones_like(new_ids)

    # mm_token_type_ids 必须和 input_ids 等长, 否则模型内部形状校验会报
    # "shape of the mask [...] does not match the shape of the indexed tensor"。
    # 新补上去的是纯文本 token, 所以补 0。
    mm = out.get("mm_token_type_ids")
    if isinstance(mm, torch.Tensor) and mm.shape[1] < new_ids.shape[1]:
        pad = torch.zeros((mm.shape[0], new_ids.shape[1] - mm.shape[1]),
                          dtype=mm.dtype, device=mm.device)
        out["mm_token_type_ids"] = torch.cat([mm, pad], dim=1)

    return out, closed


def inputs_to_device(inputs, device="cuda"):
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in inputs.items()}


# ---------------------------------------------------------------------------
# 流式生成
# ---------------------------------------------------------------------------
def stream_generate(model, processor, inputs, max_new_tokens, holder,
                    stop_strings=None):
    """
    在线程里跑 generate 并逐块吐出文本; 完整序列放进 holder["out"]。
    出错时主动结束 streamer, 避免消费端一直阻塞到 timeout。
    """
    streamer = TextIteratorStreamer(
        processor.tokenizer, skip_prompt=True, skip_special_tokens=True,
        timeout=600.0,
    )
    kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        pad_token_id=processor.tokenizer.eos_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
    )
    if stop_strings:
        kwargs["stopping_criteria"] = StoppingCriteriaList(
            [StopStringCriteria(processor.tokenizer, stop_strings)]
        )

    def _run():
        try:
            holder["out"] = model.generate(**kwargs)
        except Exception as exc:                      # noqa: BLE001
            holder["err"] = exc
            streamer.end()

    thread = Thread(target=_run, daemon=True)
    thread.start()
    for chunk in streamer:
        yield chunk
    thread.join(timeout=60)

    if "err" in holder:
        raise holder["err"]


def generate_events(model, processor, inputs, enable_thinking,
                    think_budget=DEFAULT_THINK_BUDGET,
                    answer_budget=DEFAULT_ANSWER_BUDGET):
    """
    统一的生成入口, 逐事件产出:
        ("thinking", text)   思维链【累计】文本（已 clean）
        ("answer",   text)   答案【累计】文本（已 clean）
        ("meta",     dict)    收尾信息: {"thinking_truncated": bool}

    约定为累计而非增量, 是为了让流式清洗不破坏被切开的标签；
    需要增量的消费端用 diff_text(prev, cur) 自己求差即可。
    """
    if not enable_thinking:
        holder = {}
        acc = ""
        for chunk in stream_generate(model, processor, inputs, answer_budget,
                                     holder):
            acc += chunk
            yield "answer", clean_generated(split_thinking(acc)[1] or acc)
        yield "meta", {"thinking_truncated": False}
        return

    # 阶段 1: 思维链, 硬上限 think_budget
    h1 = {}
    think_raw = ""
    for chunk in stream_generate(model, processor, inputs, think_budget, h1,
                                 stop_strings=[THINK_CLOSE]):
        think_raw += chunk
        yield "thinking", clean_generated(think_raw)

    # 阶段 2: 必要时强制闭合 </think> 再作答
    cont_inputs, closed = make_continuation_inputs(processor, inputs, h1["out"])
    h2 = {}
    acc = ""
    for chunk in stream_generate(model, processor, cont_inputs, answer_budget, h2):
        acc += chunk
        yield "answer", clean_generated(acc)

    yield "meta", {"thinking_truncated": not closed}


class VLMEngine:
    """懒加载的引擎包装, 服务端启动时不必立刻占显存。"""

    def __init__(self, model_id=DEFAULT_MODEL, adapter_path=DEFAULT_ADAPTER):
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.model = None
        self.processor = None

    @property
    def ready(self):
        return self.model is not None

    def load(self):
        if self.model is None:
            self.model, self.processor = load_model(self.model_id,
                                                    self.adapter_path)
        return self.model, self.processor

    def prepare(self, image, question, enable_thinking, history=None):
        model, processor = self.load()
        set_visual_budget(processor, VISUAL_TOKEN_BUDGET)
        inputs = build_generation_inputs(processor, image, question,
                                         enable_thinking, history=history)
        info = {
            "visual_tokens": count_visual_tokens(processor, inputs["input_ids"]),
            "context_tokens": int(inputs["input_ids"].shape[1]),
            "visual_token_budget": VISUAL_TOKEN_BUDGET,
            "image_size": [image.width, image.height] if image is not None else None,
            "grid": (inputs["image_grid_thw"].tolist()
                     if inputs.get("image_grid_thw") is not None else None),
        }
        return model, processor, inputs_to_device(inputs), info
