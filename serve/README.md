# Open WebUI + 本地 VLM 推理服务

前端用 **Open WebUI**，后端是本项目的 `serve_api.py`（OpenAI 兼容协议）。

```
Open WebUI  :1145  ──HTTP──▶  serve_api.py :8000  ──▶  Qwen3.5-2B + LoRA
   (漂亮的前端)                 (OpenAI /v1/chat/completions)      (medical_vqa/vlm_engine.py)
```

推理引擎 `medical_vqa/vlm_engine.py` 使用 PyTorch、Transformers 和 PEFT，未使用 vLLM。

## 一次性安装

本机没装 Docker，所以走 pip + 独立 venv。Open WebUI 会钉住
fastapi / uvicorn / pydantic / httpx 一串版本，装进主环境会破坏训练和评测脚本，
所以隔离到 `.venv-openwebui/`。

```powershell
powershell -ExecutionPolicy Bypass -File serve\setup_openwebui.ps1

# 国内网络走镜像
powershell -ExecutionPolicy Bypass -File serve\setup_openwebui.ps1 -IndexUrl https://pypi.tuna.tsinghua.edu.cn/simple
```

约 2–3 GB（含 torch，Open WebUI 内置 RAG 嵌入需要），耗时较长。

## 启动

只跑推理服务（给别的客户端用）时，一条命令就够：

```powershell
python serve_api.py                 # 127.0.0.1:8000，默认只用本地缓存
python serve_api.py --port 8001 --preload
```

即使终端里自动激活了 `.venv-openwebui` 也能直接跑：脚本发现自己在那个 venv 里，
会自动切回主环境解释器（那个 venv 只有 CPU 版 torch、没有 peft，跑不了模型）。
要拉没缓存过的新模型时加 `--allow-download`。

连 Open WebUI 一起跑：

```powershell
powershell -ExecutionPolicy Bypass -File serve\start_services.ps1
powershell -ExecutionPolicy Bypass -File serve\start_services.ps1 -Preload   # 先把模型读进显存
powershell -ExecutionPolicy Bypass -File serve\start_services.ps1 -Stop
```

会拉起两个后台进程，日志在 `serve\logs\`：

| 服务 | 地址 | 日志 |
|---|---|---|
| Open WebUI | http://127.0.0.1:1145 | `serve\logs\openwebui.err.log` |
| 推理服务 | http://127.0.0.1:8000/v1 | `serve\logs\api.err.log` |

首次打开需要注册一个本地管理员账号（数据只写 `serve\openwebui_data\`）。

## 模型与思维链

服务暴露两个"模型"，在 Open WebUI 的下拉框里直接切换：

| 模型 id | 思维链 |
|---|---|
| `medical-vqa` | **关闭（默认）** |
| `medical-vqa-think` | 开启 |

思维链开启时，推理过程通过 OpenAI 协议的 `reasoning_content` 字段返回，
Open WebUI 会自动渲染成可折叠的 Thinking 块，不需要写任何插件。

**思维链长度可控**：模型的 `chat_template.jinja` 只有 `enable_thinking` 一个开关，
没有 `thinking_budget` / `/no_think` / `reasoning_effort`（已核对模板源码）。
所以长度在生成流程上管，走两段式：

1. 阶段 1 只生成思维链，硬上限 `think_budget`，遇到 `</think>` 立即停
2. 阶段 2 若思维链被截断，手动补一个 `</think>` 再让模型作答

这样思维链再长也一定拿得到正式答案，不会被推理过程吃掉全部预算。
预算可用请求体里的 `think_budget` / `answer_budget` 覆盖，
默认 128 / 128（见 `medical_vqa/vlm_engine.py`）。

## 视觉 token 预算：固定 1024

不再提供下拉框，固定为 `vlm_engine.VISUAL_TOKEN_BUDGET = 1024`
（对应 `longest_edge = 1024 × 1024` 像素上限）。

取值理由：

- 训练时 `MAX_PIXELS` 同样没生效（见根目录 readme 的说明），
  模型实际是在**原生分辨率**上训练的；VQA-RAD 图片多为 512×512 ≈ 256 个视觉 token。
- 取 1024 意味着这个上限对训练分布**不构成任何裁剪**，不会引入训练/推理分辨率错配。
- 同时它给异常大的输入兜底，避免 8G 显存被打爆。

## 需要在 Open WebUI 里手动确认的一步

Open WebUI 判断一个模型能不能收图片，靠的是它自己的模型能力记录，
而外部 OpenAI 连接不一定能自动拿到这个信息。**如果输入框左侧没有出现图片上传按钮**：

1. 用管理员账号登录
2. 设置 → 模型 → 找到 `medical-vqa` → 编辑
3. 在 capabilities 里打开 **Vision**

服务端已经在 `/v1/models` 里返回了 `capabilities.vision = true`，
但不同版本的 Open WebUI 读取方式不完全一致，所以这一步可能仍需要手动点一下。

## API 直接调用

```powershell
curl http://127.0.0.1:8000/v1/models

curl http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -H "Authorization: Bearer sk-medical-vqa" `
  -d '{\"model\":\"medical-vqa\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"what is the modality of this image?\"}]}'
```

请求体额外支持这些自定义字段（不属于 OpenAI 标准，前端可以不带）：

| 字段 | 含义 |
|---|---|
| `enable_thinking` | 覆盖模型名约定，显式开关思维链 |
| `think_budget` | 思维链硬上限，默认 128 |
| `answer_budget` | 答案上限，默认 128（`max_tokens` 也会被用作答案上限） |
| `include_info` | 在回复末尾附上视觉输入分析表（patch 网格 / 视觉 token 数 / 上下文长度） |

## 已知限制

1. **多轮里的历史图片会被丢掉**。`split_history()` 只保留纯文本的历史轮次，
   图片只取最后一轮。多图/连续图上询问需要另外扩展。
2. **`reasoning_content` 是约定不是标准**。DeepSeek / vLLM 都这么用，Open WebUI 也认，
   但没有正式规范。如果你的 Open WebUI 版本不显示 Thinking 块，
   把 `include_info` 打开看是否只是渲染问题，或直接检查 API 流式响应。
3. **模型懒加载**。第一个请求会触发加载，8G 4060 上约几十秒，看起来像卡住。
   加 `-Preload` 可以启动时就加载。
4. **单并发**。服务端没有做批处理，多个请求会排队。
