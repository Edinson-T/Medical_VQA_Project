<#
.SYNOPSIS
    启动整套服务: 本项目自己的 OpenAI 兼容推理服务 + Open WebUI 前端。

.DESCRIPTION
    两个进程:
      serve_api.py  (主环境 python)      127.0.0.1:8000   <- 真正跑模型的
      open-webui    (.venv-openwebui)    127.0.0.1:1145   <- 前端界面

    Open WebUI 通过 OPENAI_API_BASE_URL 指向我们的服务, 不碰模型代码。
    两个进程都在后台启动, 日志写到 serve\logs\。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File serve\start_services.ps1
    powershell -ExecutionPolicy Bypass -File serve\start_services.ps1 -ApiPort 8001 -WebPort 8081
    powershell -ExecutionPolicy Bypass -File serve\start_services.ps1 -Stop
#>

param(
    [int]$ApiPort = 8000,
    [int]$WebPort = 1145,
    [string]$ApiKey = "sk-medical-vqa",
    [string]$Adapter = "./checkpoints/epoch_3",
    [switch]$Preload,
    [switch]$HfMirror,
    [switch]$AllowDownload,
    [switch]$Stop
)

$ErrorActionPreference = "Stop"

$svRoot = Split-Path -Parent $PSScriptRoot
$owVenv = Join-Path $svRoot ".venv-openwebui"
$owExe  = Join-Path $owVenv "Scripts\open-webui.exe"
$logDir = Join-Path $PSScriptRoot "logs"
$dataDir = Join-Path $PSScriptRoot "openwebui_data"
$pidFile = Join-Path $logDir "pids.txt"

New-Item -ItemType Directory -Force -Path $logDir, $dataDir | Out-Null

if ($Stop) {
    if (Test-Path $pidFile) {
        foreach ($line in Get-Content $pidFile) {
            $procId = ($line -split "=")[1]
            # 必须杀进程树：open-webui.exe 会派生子 python 进程，
            # 只杀父进程会留下孤儿，孤儿会一直占着显存，
            # 下次加载模型就会因显存不足直接崩溃（而且没有 traceback）。
            & taskkill /PID $procId /T /F 2>$null | Out-Null
            # taskkill 可能需要管理员权限，失败时用 Stop-Process 兜底
            Stop-Process -Id ([int]$procId) -Force -ErrorAction SilentlyContinue
            Write-Host "已停止 PID $procId"
        }
        Remove-Item -LiteralPath $pidFile -Force
        Write-Host "如仍有残留，手动执行: Get-Process python,open-webui | Stop-Process -Force"
    } else {
        Write-Host "没有找到 pids.txt，可能没在运行"
    }
    Write-Host "提示: 如果之后加载模型报显存不足，先确认没有残留的 python 进程。"
    return
}

if (-not (Test-Path $owExe)) {
    throw "没找到 Open WebUI，请先运行: powershell -ExecutionPolicy Bypass -File serve\setup_openwebui.ps1"
}

# ---------------------------------------------------------------------------
# 1. 推理服务
# ---------------------------------------------------------------------------
Write-Host "[1/2] 启动推理服务 (serve_api.py) 端口 $ApiPort ..."
$apiArgs = @("serve_api.py", "--host", "127.0.0.1", "--port", "$ApiPort",
             "--adapter", $Adapter, "--api-key", $ApiKey)
if ($Preload) { $apiArgs += "--preload" }

# 日志重定向到文件时 Windows 默认 cp1252，中文 print 会把服务打挂
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
# 模型已在本地 HF 缓存里；开着联网检查只会让首次加载多等一长串重试。
# 要换没缓存过的新模型时加 -AllowDownload。
if (-not $AllowDownload) {
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
}

$apiProc = Start-Process -FilePath "python" -ArgumentList $apiArgs `
    -WorkingDirectory $svRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logDir "api.out.log") `
    -RedirectStandardError  (Join-Path $logDir "api.err.log")

Write-Host "      PID $($apiProc.Id)  日志: serve\logs\api.err.log"

# 等健康检查通过（首次请求才会真正加载模型，所以这里只看服务是否起来）
$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 500
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$ApiPort/health" -TimeoutSec 2
        if ($resp.status -eq "ok") { $ready = $true; break }
    } catch { }
}
if ($ready) {
    Write-Host "      健康检查通过"
} else {
    Write-Host "      警告: 60 次健康检查都没通，先看 serve\logs\api.err.log"
}

# ---------------------------------------------------------------------------
# 2. Open WebUI
# ---------------------------------------------------------------------------
Write-Host "[2/2] 启动 Open WebUI 端口 $WebPort ..."

$env:OPENAI_API_BASE_URL = "http://127.0.0.1:$ApiPort/v1"
$env:OPENAI_API_KEY = $ApiKey
$env:ENABLE_OPENAI_API = "true"
$env:DATA_DIR = $dataDir
$env:WEBUI_SECRET_KEY = "medical-vqa-openwebui-local"

# Open WebUI 启动时要加载一个文本嵌入模型（内置 RAG 用），默认会去 HuggingFace
# 下载 sentence-transformers/all-MiniLM-L6-v2。这里改成项目里已经缓存过的
# BAAI/bge-small-en-v1.5，并打开 OFFLINE_MODE（它内部会设 HF_HUB_OFFLINE=1），
# 这样启动路径完全不碰网络。
$env:RAG_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
$env:RAG_EMBEDDING_MODEL_AUTO_UPDATE = "false"
$env:OFFLINE_MODE = "true"
$env:ENABLE_RAG_WEB_SEARCH = "false"
if ($HfMirror) { $env:HF_ENDPOINT = "https://hf-mirror.com" }

$webProc = Start-Process -FilePath $owExe `
    -ArgumentList @("serve", "--host", "127.0.0.1", "--port", "$WebPort") `
    -WorkingDirectory $svRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logDir "openwebui.out.log") `
    -RedirectStandardError  (Join-Path $logDir "openwebui.err.log")

Write-Host "      PID $($webProc.Id)  日志: serve\logs\openwebui.err.log"

@("api=$($apiProc.Id)", "web=$($webProc.Id)") | Set-Content -LiteralPath $pidFile

Write-Host ""
Write-Host "Open WebUI : http://127.0.0.1:$WebPort"
Write-Host "推理服务   : http://127.0.0.1:$ApiPort/v1  (文档 /docs)"
Write-Host "API Key    : $ApiKey"
Write-Host ""
Write-Host "第一次打开 Open WebUI 需要注册一个本地管理员账号（数据存在本地，不外传）。"
Write-Host "如果模型下拉框里看不到 medical-vqa，去 设置 -> 连接 里确认 OpenAI 接口地址。"
Write-Host "停止服务: powershell -ExecutionPolicy Bypass -File serve\start_services.ps1 -Stop"
