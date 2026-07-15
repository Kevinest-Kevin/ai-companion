"""
模糊化处理模块 - 根据记忆strength进行4级模糊化展示
"""

import os
import logging
from typing import Optional, Dict, Any

import httpx

logger = logging.getLogger(__name__)

# ============================================================
# 配置
# ============================================================

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434")
# 用于模糊化摘要生成的LLM模型
BLUR_LLM_MODEL = "qwen2.5:latest"

# ============================================================
# 模糊化等级
# ============================================================

# 等级 0: 清晰 - strength > 0.7
# 等级 1: 要点 - strength 0.4~0.7
# 等级 2: 印象 - strength 0.15~0.4
# 等级 3: 痕迹 - strength < 0.15

# ============================================================
# LLM模糊化Prompt模板
# ============================================================

BLUR_GIST_PROMPT = """你是一个记忆模糊化助手。用户的记忆正在逐渐模糊，请将以下记忆内容总结为要点摘要（保留关键信息但简化细节）。

原始记忆内容：
{content}

请用1-2句话概括要点，语气自然，像回忆时的口吻。
要点摘要："""

BLUR_IMPRESSION_PROMPT = """你是一个记忆模糊化助手。用户的记忆已经变得模糊，只剩下一些印象。请将以下记忆内容转化为一个简短的模糊印象描述。

原始记忆内容：
{content}

请用1句话描述模糊的印象，语气像"我好像记得..."的感觉。
模糊印象："""

# 痕迹级别不需要LLM，直接返回固定模板


def _call_ollama_generate(prompt: str, timeout: float = 60.0) -> str:
    """
    调用Ollama API生成文本

    Args:
        prompt: 提示词
        timeout: 超时时间

    Returns:
        生成的文本
    """
    try:
        client = httpx.Client(timeout=timeout)
        response = client.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": BLUR_LLM_MODEL,
                "prompt": prompt,
                "stream": False,
            },
        )
        response.raise_for_status()
        data = response.json()
        client.close()
        return data.get("response", "").strip()
    except Exception as e:
        logger.error(f"Ollama生成失败: {e}")
        return ""


def blur_memory(content: str, blur_level: int) -> str:
    """
    根据模糊等级对记忆内容进行模糊化处理

    Args:
        content: 原始记忆内容
        blur_level: 模糊等级 (0=清晰, 1=要点, 2=印象, 3=痕迹)

    Returns:
        模糊化后的展示内容
    """
    if blur_level == 0:
        # 清晰 - 返回完整内容
        return content

    elif blur_level == 1:
        # 要点 - 使用LLM生成中等摘要
        prompt = BLUR_GIST_PROMPT.format(content=content)
        result = _call_ollama_generate(prompt)
        if result:
            return result
        # 降级方案：简单截取
        return f"[要点] {content[:100]}..."

    elif blur_level == 2:
        # 印象 - 使用LLM生成简短印象
        prompt = BLUR_IMPRESSION_PROMPT.format(content=content)
        result = _call_ollama_generate(prompt)
        if result:
            return result
        # 降级方案
        return f"我好像记得关于{content[:50]}...的一些事情"

    else:
        # 痕迹 - 返回固定模板
        return "我隐约记得好像聊过相关的话题，但具体的已经不太清楚了..."

    return content


def get_display_content(
    memory: Dict[str, Any],
    cached_blur: bool = True,
) -> Dict[str, Any]:
    """
    根据记忆的当前strength返回对应的展示内容

    如果记忆已经有blur_level且cached_blur=True，则直接使用缓存的summary
    否则重新计算模糊等级并生成展示内容

    Args:
        memory: 记忆对象字典，需包含 id, content, strength, blur_level, summary
        cached_blur: 是否使用缓存的模糊化结果

    Returns:
        {
            "memory_id": 记忆ID,
            "display_content": 展示内容,
            "blur_level": 模糊等级,
            "strength": 当前strength,
            "is_blurred": 是否被模糊化,
        }
    """
    from forgetting import get_blur_level

    memory_id = memory["id"]
    content = memory.get("content", "")
    strength = memory.get("strength", 1.0)
    blur_level = memory.get("blur_level", 0)
    summary = memory.get("summary", "")

    # 根据strength计算模糊等级
    actual_blur = get_blur_level(strength)

    result = {
        "memory_id": memory_id,
        "blur_level": actual_blur,
        "strength": strength,
        "is_blurred": actual_blur > 0,
    }

    # 如果缓存的模糊等级匹配且有效，使用缓存
    if cached_blur and blur_level == actual_blur:
        if actual_blur > 0 and summary:
            result["display_content"] = summary
            return result

    # 生成展示内容
    display_content = blur_memory(content, actual_blur)
    result["display_content"] = display_content

    return result


def update_blur_summary(
    memory: Dict[str, Any],
) -> Optional[str]:
    """
    更新记忆的模糊化摘要
    当记忆strength下降导致模糊等级变化时调用

    Args:
        memory: 记忆对象

    Returns:
        新的模糊化摘要文本，如果不需要更新则返回None
    """
    from forgetting import get_blur_level

    content = memory.get("content", "")
    strength = memory.get("strength", 1.0)
    current_blur = memory.get("blur_level", 0)

    new_blur = get_blur_level(strength)

    if new_blur == current_blur:
        return None

    if new_blur == 0:
        return content

    return blur_memory(content, new_blur)
