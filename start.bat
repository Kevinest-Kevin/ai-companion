@echo off
chcp 65001 >nul 2>&1
title AI伴侣系统 - 一键启动
echo.
echo ╔══════════════════════════════════════════════════╗
echo ║          AI伴侣系统 一键启动脚本                  ║
echo ║          Y7000P 2026 本地部署版                   ║
echo ╚══════════════════════════════════════════════════╝
echo.

REM ===== 第1步：检测Docker Desktop =====
echo [1/7] 检测Docker Desktop...
docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo ❌ Docker Desktop 未运行！
    echo 请先启动Docker Desktop，然后重新运行此脚本。
    echo 下载地址：https://www.docker.com/products/docker-desktop
    echo.
    pause
    exit /b 1
)
echo ✅ Docker Desktop 正常运行

REM ===== 第2步：检测Ollama =====
echo.
echo [2/7] 检测Ollama...
ollama --version >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo ❌ Ollama 未安装！
    echo 请先安装Ollama，然后重新运行此脚本。
    echo 下载地址：https://ollama.com/download
    echo.
    pause
    exit /b 1
)
echo ✅ Ollama 已安装

REM ===== 第3步：启动Ollama服务 =====
echo.
echo [3/7] 启动Ollama服务...
tasklist /FI "IMAGENAME eq ollama.exe" 2>nul | find /I "ollama.exe" >nul
if %errorlevel% neq 0 (
    echo 正在启动Ollama后台服务...
    start /B ollama serve >nul 2>&1
    timeout /t 5 /nobreak >nul
) else (
    echo ✅ Ollama已在运行
)

REM ===== 第4步：等待Ollama就绪 =====
echo.
echo [4/7] 等待Ollama就绪...
set OLLAMA_READY=0
for /L %%i in (1,1,30) do (
    curl -s http://localhost:11434/api/tags >nul 2>&1
    if %errorlevel% equ 0 (
        set OLLAMA_READY=1
        goto :ollama_ready
    )
    timeout /t 2 /nobreak >nul
)
echo ❌ Ollama启动超时，请检查是否正确安装
pause
exit /b 1

:ollama_ready
echo ✅ Ollama就绪

REM ===== 第5步：拉取模型 =====
echo.
echo [5/7] 检查并拉取LLM模型...

REM 检查Qwen3.5-9B是否已下载
curl -s http://localhost:11434/api/tags | find "qwen3.5:9b" >nul 2>&1
if %errorlevel% neq 0 (
    echo 正在拉取 qwen3.5:9b-q4_K_M （约5GB，首次需要10-30分钟）...
    ollama pull qwen3.5:9b-q4_K_M
) else (
    echo ✅ Qwen3.5-9B模型已就绪
)

REM 检查嵌入模型是否已下载
curl -s http://localhost:11434/api/tags | find "nomic-embed-text" >nul 2>&1
if %errorlevel% neq 0 (
    echo 正在拉取 nomic-embed-text 嵌入模型（约274MB）...
    ollama pull nomic-embed-text
) else (
    echo ✅ 嵌入模型已就绪
)

REM ===== 第6步：读取配置并启动Docker =====
echo.
echo [6/7] 启动AI伴侣服务...

REM 检查.env文件
if not exist .env (
    echo 正在创建默认.env配置...
    copy .env.example .env >nul 2>&1
)

REM 检查是否启用微信接入
find "WECHAT_MODE=napcat" .env >nul 2>&1
if %errorlevel% equ 0 (
    echo 检测到微信接入已启用，启动包含AstrBot的完整服务...
    docker compose --profile wechat up -d --build
) else (
    echo 启动核心服务（不含微信接入）...
    docker compose up -d --build
)

REM ===== 第7步：等待服务就绪并打开浏览器 =====
echo.
echo [7/7] 等待服务就绪...
set SERVICES_READY=0
for /L %%i in (1,1,60) do (
    curl -s http://localhost:5000/health >nul 2>&1
    if %errorlevel% equ 0 (
        set SERVICES_READY=1
        goto :services_ready
    )
    timeout /t 3 /nobreak >nul
    echo 等待中... %%i/60
)
echo ❌ 服务启动超时，请查看日志：docker compose logs
pause
exit /b 1

:services_ready
echo ✅ 所有服务已就绪！

echo.
echo ╔══════════════════════════════════════════════════╗
echo ║          🎉 AI伴侣系统已成功启动！                 ║
echo ╚══════════════════════════════════════════════════╝
echo.
echo 服务地址：
echo   📖 聊天界面：http://localhost:8000
echo   🔧 对话编排：http://localhost:5000
echo   🧠 记忆服务：http://localhost:8001
echo   💭 情绪服务：http://localhost:8002
echo   📚 共读服务：http://localhost:8003
echo   🤖 Ollama LLM：http://localhost:11434
echo.
echo 正在打开浏览器...
start http://localhost:8000

echo.
echo 提示：
echo   - 第一次使用需要在SillyTavern中配置连接
echo   - 连接地址：http://localhost:5000/v1
echo   - 模型名：qwen3.5:9b-q4_K_M
echo   - 停止服务：运行 stop.bat
echo.
pause
