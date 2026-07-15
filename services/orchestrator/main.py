"""
AI伴侣系统 - 对话编排服务

这是整个系统的核心中间层，负责编排情绪、记忆、LLM 等服务，
提供 OpenAI 兼容的聊天接口，供 SillyTavern 和 AstrBot 直接对接。

主要流程：
1. 接收 OpenAI 格式的聊天请求
2. 获取当前情绪状态
3. 检索相关记忆
4. 组装 system prompt
5. 调用 LLM 生成回复
6. 写入新记忆
7. 更新情绪状态
8. 返回 OpenAI 兼容格式响应
"""

import json
import logging
import os
import time
import traceback
from contextlib import asynccontextmanager
from typing import Dict, List, Any, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from ollama_client import OllamaClient
from prompt_builder import PromptBuilder
from openai_compat import (
    format_openai_response,
    format_openai_stream_chunk,
    format_stream_end,
    format_models_list,
    format_error_response,
)

# ============================================================
# 日志配置
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("orchestrator")

# ============================================================
# 配置 - 通过环境变量传入
# ============================================================
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
MEMORY_URL = os.environ.get("MEMORY_URL", "http://memory:8001")
EMOTION_URL = os.environ.get("EMOTION_URL", "http://emotion:8002")
READING_URL = os.environ.get("READING_URL", "http://reading:8003")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "qwen3.5:9b-q4_K_M")
DEFAULT_PERSONA = os.environ.get("DEFAULT_PERSONA", "")
PERSONA_FILE = os.environ.get("PERSONA_FILE", "/data/configs/persona.txt")

# ============================================================
# 全局组件
# ============================================================
ollama_client: Optional[OllamaClient] = None
prompt_builder: Optional[PromptBuilder] = None
http_client: Optional[httpx.AsyncClient] = None

# ============================================================
# Pydantic 数据模型
# ============================================================


class Message(BaseModel):
    """OpenAI 消息格式"""
    role: str  # system, user, assistant
    content: str


class ChatCompletionRequest(BaseModel):
    """OpenAI ChatCompletion 请求格式"""
    model: str = ""
    messages: List[Message]
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=0.9, ge=0.0, le=1.0)
    max_tokens: Optional[int] = None
    stream: bool = False
    user: Optional[str] = None


class CoreadingDiscussRequest(BaseModel):
    """共读讨论请求格式"""
    book_id: str
    messages: List[Message]
    temperature: Optional[float] = Field(default=0.7)
    top_p: Optional[float] = Field(default=0.9)
    stream: bool = False
    user: Optional[str] = None


# ============================================================
# 应用生命周期
# ============================================================


def _load_persona() -> str:
    """
    加载人设文本，优先级：
    1. 环境变量 DEFAULT_PERSONA
    2. 文件 PERSONA_FILE
    3. 内置默认人设（由 PromptBuilder 提供）
    """
    if DEFAULT_PERSONA:
        return DEFAULT_PERSONA

    if os.path.exists(PERSONA_FILE):
        try:
            with open(PERSONA_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    logger.info(f"从文件加载人设: {PERSONA_FILE}")
                    return content
        except Exception as e:
            logger.warning(f"读取人设文件失败: {e}")

    return ""  # 空字符串会让 PromptBuilder 使用内置默认人设


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global ollama_client, prompt_builder, http_client

    logger.info("正在启动编排服务...")

    # 初始化组件
    ollama_client = OllamaClient(
        base_url=OLLAMA_URL,
        default_model=DEFAULT_MODEL,
    )

    persona = _load_persona()
    prompt_builder = PromptBuilder(default_persona=persona if persona else None)

    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(30.0),
        limits=httpx.Limits(max_keepalive_connections=20),
    )

    logger.info(f"编排服务启动完成，模型: {DEFAULT_MODEL}")
    logger.info(f"Ollama: {OLLAMA_URL}, 记忆服务: {MEMORY_URL}, 情绪服务: {EMOTION_URL}")

    yield

    # 清理资源
    logger.info("正在关闭编排服务...")
    if ollama_client:
        await ollama_client.close()
    if http_client:
        await http_client.close()
    logger.info("编排服务已关闭")


# ============================================================
# FastAPI 应用
# ============================================================
app = FastAPI(
    title="AI Companion Orchestrator",
    description="AI伴侣系统 - 对话编排服务",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# 辅助函数
# ============================================================


def _extract_user_id(request: ChatCompletionRequest, http_request: Request) -> str:
    """
    提取用户ID，优先级：
    1. 自定义 header X-User-ID
    2. 请求体中的 user 字段
    3. 从 system message 中推断
    4. 默认 "anonymous"
    """
    # 从 header 获取
    user_id = http_request.headers.get("X-User-ID", "").strip()
    if user_id:
        return user_id

    # 从请求体 user 字段获取
    if request.user:
        return request.user

    # 尝试从 system message 推断
    for msg in request.messages:
        if msg.role == "system" and msg.content:
            # 简单推断：查找 "用户ID:" 或 "user_id:" 等标记
            import re
            match = re.search(r"(?:用户ID|user_id|userId)[:：]\s*(\S+)", msg.content)
            if match:
                return match.group(1)

    return "anonymous"


def _extract_system_message(messages: List[Message]) -> Optional[str]:
    """从消息列表中提取 system 消息内容"""
    for msg in messages:
        if msg.role == "system" and msg.content:
            return msg.content
    return None


def _get_last_user_message(messages: List[Message]) -> Optional[str]:
    """获取最后一条 user 消息内容"""
    for msg in reversed(messages):
        if msg.role == "user" and msg.content:
            return msg.content
    return None


async def _fetch_emotion_state(user_id: str) -> Optional[Dict[str, Any]]:
    """
    从情绪服务获取当前情绪状态

    Args:
        user_id: 用户ID

    Returns:
        情绪状态字典，获取失败返回 None
    """
    try:
        url = f"{EMOTION_URL}/emotion/current/{user_id}"
        response = await http_client.get(url)
        if response.status_code == 200:
            data = response.json()
            logger.info(f"获取情绪状态成功，用户: {user_id}，情绪: {data.get('current_emotion', 'unknown')}")
            return data
        else:
            logger.warning(f"获取情绪状态返回 {response.status_code}: {response.text}")
    except Exception as e:
        logger.warning(f"获取情绪状态失败: {e}")
    return None


async def _retrieve_memories(user_id: str, query: str) -> List[Dict[str, Any]]:
    """
    从记忆服务检索相关记忆

    Args:
        user_id: 用户ID
        query: 检索查询文本（通常为最后一条用户消息）

    Returns:
        相关记忆列表
    """
    if not query:
        return []

    try:
        url = f"{MEMORY_URL}/memory/retrieve"
        payload = {
            "user_id": user_id,
            "query": query,
            "limit": 5,  # 最多返回5条记忆
        }
        response = await http_client.post(url, json=payload)
        if response.status_code == 200:
            data = response.json()
            memories = data.get("memories", data.get("results", []))
            logger.info(f"检索到 {len(memories)} 条记忆，用户: {user_id}")
            return memories
        else:
            logger.warning(f"检索记忆返回 {response.status_code}: {response.text}")
    except Exception as e:
        logger.warning(f"检索记忆失败: {e}")
    return []


async def _get_short_term_context(user_id: str) -> Optional[str]:
    """
    从记忆服务获取短期记忆上下文

    Args:
        user_id: 用户ID

    Returns:
        短期记忆上下文字符串
    """
    try:
        url = f"{MEMORY_URL}/memory/context/{user_id}"
        response = await http_client.get(url)
        if response.status_code == 200:
            data = response.json()
            # 短期上下文可能是字符串或包含 context 字段的字典
            if isinstance(data, str):
                context = data
            else:
                context = data.get("context", data.get("summary", ""))
            if context:
                logger.info(f"获取短期上下文成功，用户: {user_id}，长度: {len(str(context))}")
                return str(context)
        else:
            logger.warning(f"获取短期上下文返回 {response.status_code}")
    except Exception as e:
        logger.warning(f"获取短期上下文失败: {e}")
    return None


async def _write_memory(
    user_id: str,
    user_message: str,
    assistant_message: str,
    emotion_weight: Optional[float] = None,
):
    """
    向记忆服务写入新记忆

    Args:
        user_id: 用户ID
        user_message: 用户消息内容
        assistant_message: 助手回复内容
        emotion_weight: 情绪权重
    """
    try:
        url = f"{MEMORY_URL}/memory/write"
        payload = {
            "user_id": user_id,
            "content": {
                "user_message": user_message,
                "assistant_message": assistant_message,
            },
            "metadata": {
                "type": "conversation",
                "emotion_weight": emotion_weight or 0.5,
            },
        }
        response = await http_client.post(url, json=payload)
        if response.status_code in (200, 201):
            logger.info(f"写入记忆成功，用户: {user_id}")
        else:
            logger.warning(f"写入记忆返回 {response.status_code}: {response.text}")
    except Exception as e:
        logger.warning(f"写入记忆失败: {e}")


async def _update_emotion(user_id: str, user_message: str):
    """
    更新用户情绪状态（基于用户消息的情感刺激）

    Args:
        user_id: 用户ID
        user_message: 用户消息内容
    """
    try:
        url = f"{EMOTION_URL}/emotion/update"
        payload = {
            "user_id": user_id,
            "stimulus": user_message,
            "source": "chat",
        }
        response = await http_client.post(url, json=payload)
        if response.status_code == 200:
            logger.info(f"更新情绪成功，用户: {user_id}")
        else:
            logger.warning(f"更新情绪返回 {response.status_code}: {response.text}")
    except Exception as e:
        logger.warning(f"更新情绪失败: {e}")


async def _generate_chat_completion(
    request: ChatCompletionRequest,
    user_id: str,
    model: str,
    system_prompt: str,
) -> StreamingResponse:
    """
    调用 LLM 生成回复并返回 OpenAI 兼容格式

    Args:
        request: 原始请求
        user_id: 用户ID
        model: 模型名称
        system_prompt: 组装好的 system prompt

    Returns:
        StreamingResponse（流式）或 JSONResponse（非流式）
    """
    # 构建消息列表：system prompt + 原始对话
    messages = [{"role": "system", "content": system_prompt}]
    for msg in request.messages:
        # 跳过原始请求中的 system 消息，用我们组装的替代
        if msg.role == "system":
            continue
        messages.append({"role": msg.role, "content": msg.content})

    if request.stream:
        # ===== 流式响应 =====
        async def stream_generator():
            try:
                # 发送第一个 chunk（只带 role）
                first_chunk = format_openai_stream_chunk(
                    content_delta=None,
                    model=model,
                    role="assistant",
                )
                if first_chunk:
                    yield first_chunk

                full_response = ""

                async for token in ollama_client.chat_stream(
                    messages=messages,
                    model=model,
                    temperature=request.temperature or 0.7,
                    top_p=request.top_p or 0.9,
                ):
                    full_response += token
                    chunk = format_openai_stream_chunk(
                        content_delta=token,
                        model=model,
                    )
                    if chunk:
                        yield chunk

                # 发送结束 chunk
                final_chunk = format_openai_stream_chunk(
                    content_delta=None,
                    model=model,
                    finish_reason="stop",
                )
                if final_chunk:
                    yield final_chunk

                # 发送 SSE 结束标记
                yield format_stream_end()

                # 异步写入记忆和更新情绪（不阻塞响应）
                last_user_msg = _get_last_user_message(request.messages)
                if last_user_msg:
                    # 不 await，后台执行
                    import asyncio
                    asyncio.create_task(_write_memory(user_id, last_user_msg, full_response))
                    asyncio.create_task(_update_emotion(user_id, last_user_msg))

            except Exception as e:
                logger.error(f"流式生成出错: {e}\n{traceback.format_exc()}")
                error_chunk = format_openai_stream_chunk(
                    content_delta=f"\n[生成出错: {str(e)}]",
                    model=model,
                    finish_reason="error",
                )
                yield error_chunk
                yield format_stream_end()

        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",  # 禁用 nginx 缓冲
            },
        )

    else:
        # ===== 非流式响应 =====
        try:
            response = await ollama_client.chat_non_stream(
                messages=messages,
                model=model,
                temperature=request.temperature or 0.7,
                top_p=request.top_p or 0.9,
            )

            content = response.get("message", {}).get("content", "")

            # 异步写入记忆和更新情绪
            last_user_msg = _get_last_user_message(request.messages)
            if last_user_msg:
                import asyncio
                asyncio.create_task(_write_memory(user_id, last_user_msg, content))
                asyncio.create_task(_update_emotion(user_id, last_user_msg))

            result = format_openai_response(
                content=content,
                model=model,
                finish_reason="stop",
            )
            return JSONResponse(content=result)

        except Exception as e:
            logger.error(f"非流式生成出错: {e}\n{traceback.format_exc()}")
            error = format_error_response(str(e))
            return JSONResponse(content=error, status_code=500)


# ============================================================
# API 端点
# ============================================================


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, http_request: Request):
    """
    OpenAI 兼容聊天接口

    完整编排流程：
    1. 提取用户ID
    2. 获取情绪状态
    3. 检索相关记忆
    4. 获取短期记忆上下文
    5. 组装 system prompt
    6. 调用 LLM 生成回复
    7. 写入记忆 + 更新情绪
    8. 返回 OpenAI 兼容格式响应
    """
    start_time = time.time()
    user_id = _extract_user_id(request, http_request)
    model = request.model or DEFAULT_MODEL
    last_user_msg = _get_last_user_message(request.messages)

    logger.info(
        f"收到聊天请求 - 用户: {user_id}, 模型: {model}, "
        f"消息数: {len(request.messages)}, 流式: {request.stream}"
    )

    try:
        # Step 1: 获取情绪状态
        emotion_state = await _fetch_emotion_state(user_id)

        # Step 2: 检索相关记忆
        retrieved_memories = []
        if last_user_msg:
            retrieved_memories = await _retrieve_memories(user_id, last_user_msg)

        # Step 3: 获取短期记忆上下文
        short_term_context = await _get_short_term_context(user_id)

        # Step 4: 提取自定义人设（如果有 system message）
        custom_persona = _extract_system_message(request.messages)

        # Step 5: 组装 system prompt
        system_prompt = prompt_builder.build_system_prompt(
            user_id=user_id,
            persona=custom_persona,
            emotion_state=emotion_state,
            retrieved_memories=retrieved_memories,
            short_term_context=short_term_context,
            emotion_params={
                "temperature": request.temperature or 0.7,
                "top_p": request.top_p or 0.9,
            },
        )

        # Step 6: 生成回复
        response = await _generate_chat_completion(
            request=request,
            user_id=user_id,
            model=model,
            system_prompt=system_prompt,
        )

        elapsed = time.time() - start_time
        logger.info(f"聊天请求完成，耗时: {elapsed:.2f}s")

        return response

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"聊天请求失败 ({elapsed:.2f}s): {e}\n{traceback.format_exc()}")
        error = format_error_response(str(e))
        return JSONResponse(content=error, status_code=500)


@app.post("/v1/chat/completions/stream")
async def chat_completions_stream(request: ChatCompletionRequest, http_request: Request):
    """
    SSE 流式响应接口（强制流式模式）

    与 /v1/chat/completions 相同但始终使用流式输出。
    """
    # 强制启用流式模式
    request.stream = True
    return await chat_completions(request, http_request)


@app.get("/v1/models")
async def list_models():
    """
    返回可用模型列表（OpenAI 兼容格式）

    SillyTavern 通过此接口获取可用模型。
    """
    try:
        models = await ollama_client.list_models()
        result = format_models_list(models=models, default_model=DEFAULT_MODEL)
        return JSONResponse(content=result)
    except Exception as e:
        logger.error(f"获取模型列表失败: {e}")
        # 即使 Ollama 不可用，也返回至少包含默认模型的列表
        result = format_models_list(models=[], default_model=DEFAULT_MODEL)
        return JSONResponse(content=result)


@app.get("/health")
async def health_check():
    """
    健康检查接口

    检查各下游服务的连通性：
    - Ollama
    - 记忆服务
    - 情绪服务
    - 共读服务（可选）
    """
    results = {
        "status": "healthy",
        "service": "orchestrator",
        "version": "1.0.0",
        "checks": {},
    }

    # 检查 Ollama
    try:
        ollama_ok = await ollama_client.health_check()
        results["checks"]["ollama"] = {
            "status": "ok" if ollama_ok else "unhealthy",
            "url": OLLAMA_URL,
        }
        if not ollama_ok:
            results["status"] = "degraded"
    except Exception as e:
        results["checks"]["ollama"] = {"status": "error", "url": OLLAMA_URL, "error": str(e)}
        results["status"] = "degraded"

    # 检查记忆服务
    try:
        mem_resp = await http_client.get(f"{MEMORY_URL}/health", timeout=5.0)
        results["checks"]["memory"] = {
            "status": "ok" if mem_resp.status_code == 200 else "unhealthy",
            "url": MEMORY_URL,
            "code": mem_resp.status_code,
        }
        if mem_resp.status_code != 200:
            results["status"] = "degraded"
    except Exception as e:
        results["checks"]["memory"] = {"status": "error", "url": MEMORY_URL, "error": str(e)}
        results["status"] = "degraded"

    # 检查情绪服务
    try:
        emo_resp = await http_client.get(f"{EMOTION_URL}/health", timeout=5.0)
        results["checks"]["emotion"] = {
            "status": "ok" if emo_resp.status_code == 200 else "unhealthy",
            "url": EMOTION_URL,
            "code": emo_resp.status_code,
        }
        if emo_resp.status_code != 200:
            results["status"] = "degraded"
    except Exception as e:
        results["checks"]["emotion"] = {"status": "error", "url": EMOTION_URL, "error": str(e)}
        results["status"] = "degraded"

    # 检查共读服务（可选）
    try:
        reading_resp = await http_client.get(f"{READING_URL}/health", timeout=5.0)
        results["checks"]["reading"] = {
            "status": "ok" if reading_resp.status_code == 200 else "unhealthy",
            "url": READING_URL,
            "code": reading_resp.status_code,
        }
    except Exception as e:
        results["checks"]["reading"] = {"status": "unavailable", "url": READING_URL, "error": str(e)}

    return JSONResponse(content=results)


@app.post("/v1/coreading/discuss")
async def coreading_discuss(request: CoreadingDiscussRequest, http_request: Request):
    """
    共读讨论接口

    在普通聊天流程基础上增加了 book_id 参数，用于关联共读上下文。

    Args:
        request: 包含 book_id 和 messages 的请求
    """
    start_time = time.time()
    user_id = _extract_user_id(request, http_request)  # type: ignore
    model = request.model or DEFAULT_MODEL
    last_user_msg = _get_last_user_message(request.messages)

    logger.info(
        f"收到共读讨论请求 - 用户: {user_id}, 书籍: {request.book_id}, "
        f"模型: {model}, 消息数: {len(request.messages)}"
    )

    try:
        # 获取情绪状态
        emotion_state = await _fetch_emotion_state(user_id)

        # 检索与书籍相关的记忆
        retrieved_memories = []
        if last_user_msg:
            retrieved_memories = await _retrieve_memories(
                user_id, f"共读《{request.book_id}》{last_user_msg}"
            )

        # 获取短期记忆上下文
        short_term_context = await _get_short_term_context(user_id)

        # 组装 system prompt（增加共读相关人设）
        coreading_persona = (
            f"你正在和用户一起共读一本书（书籍ID: {request.book_id}）。"
            f"请围绕这本书的内容与用户展开讨论，分享你的理解和感受。"
            f"鼓励用户表达自己的观点，不要单方面输出。\n\n"
        )
        custom_persona = _extract_system_message(request.messages) or ""
        combined_persona = coreading_persona + custom_persona

        system_prompt = prompt_builder.build_system_prompt(
            user_id=user_id,
            persona=combined_persona,
            emotion_state=emotion_state,
            retrieved_memories=retrieved_memories,
            short_term_context=short_term_context,
            emotion_params={
                "temperature": request.temperature or 0.7,
                "top_p": request.top_p or 0.9,
            },
        )

        # 转换为标准 ChatCompletionRequest 以复用生成逻辑
        chat_request = ChatCompletionRequest(
            model=model,
            messages=request.messages,
            temperature=request.temperature,
            top_p=request.top_p,
            stream=request.stream,
        )

        response = await _generate_chat_completion(
            request=chat_request,
            user_id=user_id,
            model=model,
            system_prompt=system_prompt,
        )

        elapsed = time.time() - start_time
        logger.info(f"共读讨论完成，耗时: {elapsed:.2f}s")

        return response

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"共读讨论失败 ({elapsed:.2f}s): {e}\n{traceback.format_exc()}")
        error = format_error_response(str(e))
        return JSONResponse(content=error, status_code=500)


# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=5000,
        reload=False,
        log_level="info",
    )
