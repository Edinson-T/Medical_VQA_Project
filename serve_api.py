"""
serve_api.py

OpenAI 兼容的 VLM 推理服务, 用来给 Open WebUI 这类前端提供后端。

端点:
    GET  /health              健康检查 + 模型是否已加载
    GET  /v1/models           模型列表
    POST /v1/chat/completions 对话补全 (支持 stream=True 的 SSE 流式)

为什么需要这一层:
    Open WebUI 只认 OpenAI 协议, 而我们的模型需要 (a) 图片预处理,
    (b) 思维链两段式生成与长度截断, (c) 把思维链拆到 reasoning_content 字段。
    这些都在这里做, Open WebUI 那边不用改任何代码。

模型命名约定:
    medical-vqa          默认, 思维链关闭
    medical-vqa-think    思维链开启
    Open WebUI 的模型下拉框里会直接出现这两项, 切换模型即切换思维链。
    也接受请求体里显式的 enable_thinking 字段覆盖该约定。

用法:
    python serve_api.py                                 # 默认 127.0.0.1:8000, 一条命令即可
    python serve_api.py --adapter "" --model ./results/merged_model
    python serve_api.py --api-key sk-medical-vqa        # 可选, 给前端填 key 用
    python serve_api.py --allow-download                # 换没缓存过的模型时才需要联网
"""

import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# 启动前的环境处理 —— 必须放在 import vlm_engine 之前
# ---------------------------------------------------------------------------
# 1) 模型和 LoRA adapter 都在本地，默认走离线：否则 transformers 会先跑去
#    huggingface.co 校验 processor_config.json，连不上就重试到直接报错。
#    要拉没缓存过的新模型时加 --allow-download。
if "--allow-download" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _relaunch_in_main_env():
    """在 Open WebUI 的 venv 里误启动时，自动切回主环境解释器。

    那个 venv 只有 CPU 版 torch、也没装 peft，模型既加载不了也用不上 GPU。
    这样 `python serve_api.py` 在哪个终端里都是一条命令直接跑。
    """
    if os.environ.get("_MEDICAL_VQA_RELAUNCHED"):
        return
    venv_dir = os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))
    if os.path.basename(venv_dir).lower() != ".venv-openwebui":
        return

    home = None
    try:
        with open(os.path.join(venv_dir, "pyvenv.cfg"), encoding="utf-8") as f:
            for line in f:
                key, sep, value = line.partition("=")
                if sep and key.strip().lower() in ("executable", "home"):
                    home = value.strip()
                    if key.strip().lower() == "executable":
                        break
    except OSError:
        return

    exe = home or ""
    if not os.path.isfile(exe):
        exe = os.path.join(home or "", "python.exe")
    if not os.path.isfile(exe):
        return

    # 这里还轮不到 main() 里那段 stdout 重配置，先自己兜一次编码
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    print(f"[serve] 检测到 Open WebUI 的 venv（CPU 版 torch、没有 peft），"
          f"自动切回主环境: {exe}", flush=True)

    env = dict(os.environ)
    env["_MEDICAL_VQA_RELAUNCHED"] = "1"
    for key in ("__PYVENV_LAUNCHER__", "VIRTUAL_ENV", "VIRTUAL_ENV_PROMPT", "PYTHONHOME"):
        env.pop(key, None)

    # Windows 下 os.execve 会把终端会话一起换掉，父进程退出后服务就没了，
    # 这里改用前台子进程：继承同一个控制台，Ctrl+C 也能正常结束。
    cmd = [exe, os.path.abspath(__file__), *sys.argv[1:]]
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        code = subprocess.call(cmd, env=env)
    except KeyboardInterrupt:
        code = 130
    raise SystemExit(code)


_relaunch_in_main_env()

import argparse
import base64
import io
import json
import time
import uuid
import urllib.request
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict

from medical_vqa import vlm_engine as ve


BASE_MODEL_ID = "medical-vqa"
THINK_MODEL_ID = "medical-vqa-think"
MODEL_IDS = [BASE_MODEL_ID, THINK_MODEL_ID]


# ---------------------------------------------------------------------------
# 请求 / 响应模型（宽容解析: Open WebUI 会塞很多额外字段）
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str = "user"
    content: Any = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = BASE_MODEL_ID
    messages: list[ChatMessage] = []
    stream: bool = False
    max_tokens: int | None = None
    # 本项目自定义的可选字段
    enable_thinking: bool | None = None
    think_budget: int | None = None
    answer_budget: int | None = None
    include_info: bool = False


# ---------------------------------------------------------------------------
# 内容解析
# ---------------------------------------------------------------------------
def extract_text_and_image(content):
    """把 OpenAI 的 content 解析成 (文本, 图片 url)。"""
    if isinstance(content, str):
        return content, None
    if content is None:
        return "", None

    texts, image = [], None
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "text":
            texts.append(part.get("text") or "")
        elif ptype in ("image_url", "image"):
            raw = part.get("image_url", part.get("image"))
            if isinstance(raw, dict):
                raw = raw.get("url")
            image = raw
    return "\n".join(t for t in texts if t), image


def decode_image(url):
    """data URL / http(s) / 本地路径 -> PIL.Image"""
    if not url:
        return None
    if url.startswith("data:"):
        payload = url.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
    if url.startswith(("http://", "https://")):
        req = urllib.request.Request(url, headers={"User-Agent": "medical-vqa"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    return Image.open(url).convert("RGB")


MAX_HISTORY_TURNS = 6


def split_history(messages):
    """
    返回 (历史 [(role, text)], 最后一轮的 (问题, 图片 url))。
    历史里只保留纯文本轮次（早前轮次的图片会被丢掉）。
    """
    parsed = []
    for m in messages:
        text, image = extract_text_and_image(m.content)
        parsed.append((m.role, text, image))

    if not parsed:
        return [], ("", None)

    last_user = None
    for i in range(len(parsed) - 1, -1, -1):
        if parsed[i][0] == "user":
            last_user = i
            break
    if last_user is None:
        return [], ("", None)

    history = []
    for role, text, _img in parsed[:last_user]:
        if role in ("user", "assistant") and text:
            history.append((role, text))
    history = history[-MAX_HISTORY_TURNS * 2:]

    _role, question, image = parsed[last_user]
    return history, (question, image)


# ---------------------------------------------------------------------------
# 应用
# ---------------------------------------------------------------------------
def make_chunk(cid, model, created, delta, finish_reason=None):
    return {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def create_app(engine=None, api_key=None):
    engine = engine or ve.VLMEngine()
    app = FastAPI(title="Medical VQA — VLM Service", version="1.0")
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
        allow_headers=["*"],
    )

    def check_auth(authorization):
        if not api_key:
            return
        token = (authorization or "").removeprefix("Bearer ").strip()
        if token != api_key:
            raise HTTPException(status_code=401, detail="Invalid API key")

    @app.get("/", include_in_schema=False)
    def index():
        return HTMLResponse(
            "<html><head><title>Medical VQA API</title></head><body>"
            "<h3>Medical VQA API 正在运行</h3>"
            "<p>这是 OpenAI 兼容接口，没有网页聊天界面；"
            "根路径 404 属于正常现象。</p>"
            "<ul>"
            "<li>接口文档：<a href='/docs'>/docs</a></li>"
            "<li>健康检查：<a href='/health'>/health</a></li>"
            "<li>模型列表：<a href='/v1/models'>/v1/models</a></li>"
            "</ul>"
            "<p>在 Open WebUI 里把 Base URL 填成 "
            "<code>http://127.0.0.1:端口/v1</code>。</p>"
            "</body></html>"
        )

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": engine.ready,
                "models": MODEL_IDS,
                "visual_token_budget": ve.VISUAL_TOKEN_BUDGET,
                "default_enable_thinking": ve.DEFAULT_ENABLE_THINKING}

    @app.get("/v1/models")
    def list_models():
        now = int(time.time())
        caps = {"vision": True, "citations": False}
        return {
            "object": "list",
            "data": [
                {
                    "id": mid, "object": "model", "created": now,
                    "owned_by": "local",
                    # 多写几处, 尽量让前端识别出"这个模型能收图片"
                    "capabilities": caps,
                    "info": {"meta": {"capabilities": caps}},
                }
                for mid in MODEL_IDS
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request,
                               authorization: str | None = Header(default=None)):
        check_auth(authorization)
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON body")

        req = ChatRequest.model_validate(body)

        enable_thinking = req.enable_thinking
        if enable_thinking is None:
            enable_thinking = req.model.endswith("-think")

        think_budget = req.think_budget or ve.DEFAULT_THINK_BUDGET
        answer_budget = (req.max_tokens or req.answer_budget
                         or ve.DEFAULT_ANSWER_BUDGET)

        history, (question, image_url) = split_history(req.messages)
        if not question.strip():
            raise HTTPException(status_code=400, detail="Empty user message")

        try:
            image = decode_image(image_url)
        except Exception as exc:                              # noqa: BLE001
            raise HTTPException(status_code=400,
                                detail=f"Cannot decode image: {exc}")

        try:
            model, processor, inputs, info = engine.prepare(
                image, question, enable_thinking, history=history)
        except Exception as exc:                              # noqa: BLE001
            raise HTTPException(status_code=500,
                                detail=f"Model error: {exc}")

        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        events = ve.generate_events(model, processor, inputs, enable_thinking,
                                    think_budget=think_budget,
                                    answer_budget=answer_budget)

        # ---------------- 非流式 ----------------
        if not req.stream:
            answer, thinking, meta = "", "", {}
            for kind, payload in events:
                if kind == "answer":
                    answer = payload
                elif kind == "thinking":
                    thinking = payload
                else:
                    meta = payload
            if req.include_info:
                answer = _info_footnote(answer, info, meta)
            message = {"role": "assistant", "content": answer}
            if thinking:
                message["reasoning_content"] = thinking
            return JSONResponse({
                "id": cid, "object": "chat.completion", "created": created,
                "model": req.model,
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "stop"}],
                "vlm_info": info,
            })

        # ---------------- 流式 SSE ----------------
        def sse():
            yield "data: " + json.dumps(
                make_chunk(cid, req.model, created,
                           {"role": "assistant", "content": ""})
            ) + "\n\n"
            thinking_seen = False
            sent_think, sent_answer = "", ""
            meta = {}
            try:
                for kind, payload in events:
                    if kind == "thinking":
                        thinking_seen = True
                        delta, sent_think = ve.diff_text(sent_think, payload)
                        if not delta:
                            continue
                        # Open WebUI / 多数前端读 reasoning_content
                        yield "data: " + json.dumps(
                            make_chunk(cid, req.model, created,
                                       {"reasoning_content": delta})
                        ) + "\n\n"
                    elif kind == "answer":
                        delta, sent_answer = ve.diff_text(sent_answer, payload)
                        if not delta:
                            continue
                        yield "data: " + json.dumps(
                            make_chunk(cid, req.model, created,
                                       {"content": delta})
                        ) + "\n\n"
                    else:
                        meta = payload
            except Exception as exc:                           # noqa: BLE001
                yield "data: " + json.dumps(
                    make_chunk(cid, req.model, created,
                               {"content": f"\n\n[服务端错误] {exc}"})
                ) + "\n\n"

            if req.include_info:
                yield "data: " + json.dumps(
                    make_chunk(cid, req.model, created,
                               {"content": "\n\n" + _info_markdown(info, meta)})
                ) + "\n\n"

            final = make_chunk(cid, req.model, created, {}, "stop")
            final["vlm_info"] = info
            final["reasoning_used"] = thinking_seen
            yield "data: " + json.dumps(final) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            sse(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache",
                     "X-Accel-Buffering": "no",
                     "Connection": "keep-alive"},
        )

    return app


def _info_markdown(info, meta):
    rows = [
        "| 项目 | 值 |", "|---|---|",
        f"| 图片尺寸 | {info.get('image_size')} |",
        f"| patch 网格 (t,h,w) | `{info.get('grid')}` |",
        f"| 视觉 token 数 | **{info.get('visual_tokens')}** |",
        f"| 上下文长度 | {info.get('context_tokens')} tokens |",
        f"| 视觉 token 预算 | {info.get('visual_token_budget')} |",
        f"| 思维链截断 | {meta.get('thinking_truncated')} |",
    ]
    return "\n".join(rows)


def _info_footnote(answer, info, meta):
    return answer + "\n\n" + _info_markdown(info, meta)


def main():
    # Windows 下 stdout 被重定向到文件时默认用 cp1252，中文 print 会直接抛
    # UnicodeEncodeError 把服务打挂。这里强制 UTF-8。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=ve.DEFAULT_MODEL)
    ap.add_argument("--adapter", default=ve.DEFAULT_ADAPTER,
                    help="LoRA adapter 路径; 传空字符串表示不加 adapter")
    ap.add_argument("--api-key", default=None,
                    help="可选; 设了之后前端要填同样的 key")
    ap.add_argument("--preload", action="store_true",
                    help="启动时就把模型读进显存")
    ap.add_argument("--allow-download", action="store_true",
                    help="允许联网访问 HuggingFace（默认只用本地缓存）")
    args = ap.parse_args()

    engine = ve.VLMEngine(args.model, args.adapter)
    if args.preload:
        engine.load()

    app = create_app(engine, api_key=args.api_key)
    print(f"[api] OpenAI 兼容服务: http://{args.host}:{args.port}/v1")
    print(f"[api] 模型: {MODEL_IDS[0]} (思维链关闭) / "
          f"{MODEL_IDS[1]} (思维链开启)")
    print(f"[api] 视觉 token 预算固定为 {ve.VISUAL_TOKEN_BUDGET}, "
          f"默认思维链{'开启' if ve.DEFAULT_ENABLE_THINKING else '关闭'}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
