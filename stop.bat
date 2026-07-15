@echo off
chcp 65001 >nul 2>&1
title AI伴侣系统 - 停止服务
echo.
echo ╔══════════════════════════════════════════════════╗
echo ║          AI伴侣系统 停止服务                      ║
echo ╚══════════════════════════════════════════════════╝
echo.

echo 正在停止Docker服务...
docker compose --profile wechat down

echo 正在停止Ollama模型...
ollama stop qwen3.5:9b-q4_K_M >nul 2>&1
ollama stop nomic-embed-text >nul 2>&1

echo.
echo ✅ 所有服务已停止
echo.
pause
