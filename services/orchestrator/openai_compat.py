"""
OpenAI 兼容响应格式化

将 Ollama 的原始响应转换为 OpenAI API 兼容格式，
确保 SillyTavern、AstrBot 等客户端可以无缝对接。

OpenAI ChatCompletion 格式参考：
https://platform.openai.com/docs/api-reference/chat/create
"""

import json
import time
import uuid
from typing import Dict, List, Any, Optional


def _generate_id(prefix: str = "chatcmpl") -> str:
    """生成 OpenAI 风格的唯一ID"""
    return f"{prefix}-{uuid.uuid4().hex[:24]}"


def _current_timestamp() -> int:
    """获取当前 Unix 时间戳"""
    return int(time.time())


def format_openai_response(
    content: str,
    model: str = "qwen3.5:9b",
    finish_reason: str = "stop",
    system_fingerprint: Optional[str] = None,
) -> Dict[str, Any]:
    """
    将文本回复转换为 OpenAI ChatCompletion 格式（非流式）

    Args:
        content: LLM 生成的回复文本
        model: 模型名称
        finish_reason: 结束原因（stop, length, content_filter 等）
        system_fingerprint: 系统指纹（可选）

    Returns:
        OpenAI 兼容的 ChatCompletion 响应字典
    """
    completion_id = _generate_id("chatcmpl")

    response = {
        "id": completion_id,
        "object": "chat.completion",
        "created": _current_timestamp(),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 0,  # Ollama 不总是返回准确值，填0
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }

    if system_fingerprint:
        response["system_fingerprint"] = system_fingerprint

    return response


def format_openai_stream_chunk(
    content_delta: Optional[str],
    model: str = "qwen3.5:9b",
    finish_reason: Optional[str] = None,
    role: Optional[str] = None,
) -> str:
    """
    将流式 token 转换为 OpenAI SSE (Server-Sent Events) 格式

    格式: data: {"id":"chatcmpl-xxx","object":"chat.completion.chunk",...}\n\n

    Args:
        content_delta: 增量内容（token），为 None 时表示空 delta（只带 role）
        model: 模型名称
        finish_reason: 结束原因，不为 None 时表示流结束
        role: 角色，仅首个 chunk 时需要传 "assistant"

    Returns:
        SSE 格式字符串
    """
    chunk_id = _generate_id("chatcmpl")

    delta: Dict[str, Any] = {}

    if role is not None:
        delta["role"] = role

    if content_delta is not None:
        delta["content"] = content_delta

    if not delta and finish_reason is None:
        # 空 delta，不发送
        return ""

    chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": _current_timestamp(),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta if delta else {},
                "finish_reason": finish_reason,
            }
        ],
    }

    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


def format_stream_end() -> str:
    """返回 SSE 流结束标记"""
    return "data: [DONE]\n\n"


def format_models_list(
    models: Optional[List[Dict[str, Any]]] = None,
    default_model: str = "qwen3.5:9b-q4_K_M",
) -> Dict[str, Any]:
    """
    返回 OpenAI 兼容的 Models 列表

    Args:
        models: Ollama 返回的模型列表，每个包含 name 等字段
        default_model: 默认模型名称

    Returns:
        OpenAI Models 格式响应字典
    """
    if models is None:
        models = []

    data = []
    for m in models:
        model_name = m.get("name", m.get("model", "unknown"))
        # Ollama 模型名可能包含 tag，如 qwen3.5:9b-q4_K_M
        model_id = model_name
        data.append({
            "id": model_id,
            "object": "model",
            "created": _current_timestamp(),
            "owned_by": "ollama",
        })

    # 如果没有模型列表，至少返回默认模型
    if not data:
        data.append({
            "id": default_model,
            "object": "model",
            "created": _current_timestamp(),
            "owned_by": "ollama",
        })

    return {
        "object": "list",
        "data": data,
    }


def format_error_response(
    message: str,
    error_type: str = "server_error",
    status_code: int = 500,
) -> Dict[str, Any]:
    """
    返回 OpenAI 兼容的错误响应格式

    Args:
        message: 错误消息
        error_type: 错误类型
        status_code: HTTP 状态码

    Returns:
        OpenAI 错误格式响应字典
    """
    return {
        "error": {
            "message": message,
            "type": error_type,
            "code": status_code,
        }
    }
