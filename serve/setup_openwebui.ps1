<#
.SYNOPSIS
    在独立 venv 里安装 Open WebUI。

.DESCRIPTION
    为什么要单独建 venv:
      Open WebUI 是完整应用（自带前端构建产物），并且会钉住 fastapi / uvicorn /
      pydantic / httpx 等一串版本，直接装进主环境会破坏现有的训练和评测脚本。
      所以装到 .venv-openwebui/，和 .venv-llamafactory 一样的隔离思路。

    装的是 pip 包 open-webui（已包含预构建前端，不需要 npm 构建）。
    本机没有 Docker，所以只能走这条路。

    体积优化:
      Open WebUI 会拖一份 torch，但它只用在内置 RAG 的文本嵌入上；
      真正跑模型的 serve_api.py 是在主环境里跑的。所以这个 venv 装
      CPU 版 torch 就够，能省掉大约 2 GB。默认就按 CPU 版装，
      需要 GPU 版（比如以后想用 Open WebUI 自带的本地 whisper）再加 -FullTorch。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File serve\setup_openwebui.ps1
    # 国内网络走镜像:
    powershell -ExecutionPolicy Bypass -File serve\setup_openwebui.ps1 -IndexUrl https://pypi.tuna.tsinghua.edu.cn/simple
    powershell -ExecutionPolicy Bypass -File serve\setup_openwebui.ps1 -FullTorch
#>

param(
    [string]$IndexUrl = "",
    [string]$Version = "",
    [switch]$FullTorch
)

$ErrorActionPreference = "Stop"

$owRoot = Split-Path -Parent $PSScriptRoot
$owVenv = Join-Path $owRoot ".venv-openwebui"
$owPy   = Join-Path $owVenv "Scripts\python.exe"

$pipArgs = @()
if ($IndexUrl -ne "") { $pipArgs += @("-i", $IndexUrl) }

$spec = "open-webui"
if ($Version -ne "") { $spec = "open-webui==$Version" }

if (-not (Test-Path $owPy)) {
    Write-Host "[1/3] 创建隔离 venv: $owVenv"
    python -m venv $owVenv
} else {
    Write-Host "[1/3] venv 已存在，跳过创建: $owVenv"
}

Write-Host "[2/3] 升级 pip"
& $owPy -m pip install -U pip @pipArgs

if (-not $FullTorch) {
    Write-Host "[2.5/3] 预装 CPU 版 torch（省约 2 GB；失败也不影响后续）"
    try {
        & $owPy -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    } catch {
        Write-Host "      CPU 版装失败，退回默认源（会装 CUDA 版，体积更大）"
    }
}

Write-Host "[3/3] 安装 $spec"
Write-Host "      依赖很多（chromadb / transformers / onnxruntime / opencv 等），耗时较长。"
& $owPy -m pip install $spec @pipArgs

Write-Host ""
Write-Host "验证:"
& $owPy -c "import open_webui, sys; print('open-webui OK on python', sys.version.split()[0])"
Write-Host ""
Write-Host "下一步: powershell -ExecutionPolicy Bypass -File serve\start_services.ps1"
