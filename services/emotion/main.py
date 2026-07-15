"""
AI伴侣情绪管理服务 — FastAPI入口

提供情绪状态管理、历史查询、LLM参数建议等API端点。

端口: 8002
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from emotion_history import get_history
from pad_engine import (
    EmotionalState,
    get_engine,
    get_llm_params,
    get_memory_weight,
    init_engine,
)

# ============================================================
# 日志配置
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================
# 应用生命周期
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动和关闭时的生命周期管理"""
    # 启动时：初始化引擎
    import os

    ollama_url = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
    model = os.environ.get("OLLAMA_MODEL", "qwen3:4b")
    init_engine(ollama_url=ollama_url, model=model)

    # 初始化历史数据库
    history = get_history()
    await history.initialize()

    logger.info(f"情绪管理服务启动: ollama={ollama_url}, model={model}")
    yield
    logger.info("情绪管理服务关闭")


# ============================================================
# FastAPI应用
# ============================================================

app = FastAPI(
    title="AI伴侣情绪管理服务",
    description="基于PAD三维模型的情感计算引擎，提供情绪状态管理、历史追踪和LLM参数建议",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# Pydantic模型
# ============================================================

class EmotionUpdateRequest(BaseModel):
    """情绪更新请求"""
    user_id: str = Field(..., description="用户ID")
    message_content: str = Field(..., description="用户消息内容", min_length=1)
    hours_since_last: float = Field(
        0.0, description="距离上次交互的小时数", ge=0
    )


class EmotionStateResponse(BaseModel):
    """情绪状态响应"""
    user_id: str = Field(..., description="用户ID")
    pleasure: float = Field(..., description="愉悦度 0-1")
    arousal: float = Field(..., description="唤醒度 0-1")
    dominance: float = Field(..., description="支配度 0-1")
    mood: str = Field(..., description="情绪标签")
    trust: float = Field(..., description="关系信任度 0-1")
    stability: float = Field(..., description="情绪稳定性 0-1")
    description: str = Field(..., description="情绪描述文本")
    long_term_mood: str = Field(..., description="长期心情标签")


class EmotionHistoryRecord(BaseModel):
    """情绪历史记录"""
    id: int
    user_id: str
    pleasure: float
    arousal: float
    dominance: float
    mood: str
    trust: float
    stability: float
    timestamp: str
    trigger_summary: str


class EmotionHistoryResponse(BaseModel):
    """情绪历史响应"""
    user_id: str
    records: list[dict]
    trend: dict
    record_count: int


class LLMParamsResponse(BaseModel):
    """LLM参数建议响应"""
    user_id: str
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    current_mood: str


class MemoryWeightResponse(BaseModel):
    """记忆权重响应"""
    user_id: str
    weight: float
    current_mood: str
    deviation: float = Field(..., description="情绪偏离中性程度")


class EmotionDescriptionResponse(BaseModel):
    """情绪描述响应"""
    user_id: str
    description: str
    current_mood: str


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = "healthy"
    service: str = "emotion-service"
    version: str = "1.0.0"


# ============================================================
# API端点
# ============================================================

@app.post("/emotion/update", response_model=EmotionStateResponse)
async def update_emotion(request: EmotionUpdateRequest):
    """
    更新情绪状态。

    接收用户消息，调用Ollama提取情感刺激向量(Delta P, A, D)，
    然后更新PAD状态，返回更新后的情绪状态。
    """
    try:
        engine = get_engine()
        history = get_history()

        # 处理消息，更新情绪
        new_state = await engine.process_message(
            user_id=request.user_id,
            message_content=request.message_content,
            hours_since_last=request.hours_since_last,
        )

        # 记录历史
        # 截取消息前50字符作为触发摘要
        summary = request.message_content[:50]
        if len(request.message_content) > 50:
            summary += "..."

        await history.record(
            user_id=request.user_id,
            state=new_state,
            trigger_summary=summary,
        )

        # 同时记录长期心情
        long_term = engine.get_long_term_state(request.user_id)
        await history.record(
            user_id=request.user_id,
            state=long_term,
            trigger_summary=f"长期心情更新（触发：{summary}）",
            is_long_term=True,
        )

        # 生成描述
        description = engine.describe_emotion(new_state)

        return EmotionStateResponse(
            user_id=request.user_id,
            pleasure=new_state.pleasure,
            arousal=new_state.arousal,
            dominance=new_state.dominance,
            mood=new_state.mood,
            trust=new_state.trust,
            stability=new_state.stability,
            description=description,
            long_term_mood=long_term.mood,
        )

    except Exception as e:
        logger.error(f"更新情绪失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"情绪更新失败: {str(e)}")


@app.get("/emotion/current/{user_id}", response_model=EmotionStateResponse)
async def get_current_emotion(user_id: str):
    """
    获取当前情绪状态。

    返回PAD向量、mood标签、关系信任度、情绪描述文本和长期心情。
    """
    try:
        engine = get_engine()
        state = engine.get_current_state(user_id)
        long_term = engine.get_long_term_state(user_id)
        description = engine.describe_emotion(state)

        return EmotionStateResponse(
            user_id=user_id,
            pleasure=state.pleasure,
            arousal=state.arousal,
            dominance=state.dominance,
            mood=state.mood,
            trust=state.trust,
            stability=state.stability,
            description=description,
            long_term_mood=long_term.mood,
        )

    except Exception as e:
        logger.error(f"获取情绪状态失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"获取情绪状态失败: {str(e)}"
        )


@app.get("/emotion/history/{user_id}", response_model=EmotionHistoryResponse)
async def get_emotion_history(
    user_id: str,
    hours: int = 24,
    include_long_term: bool = False,
):
    """
    获取情绪历史时间线。

    返回最近N小时的情绪变化记录和趋势分析。
    """
    try:
        history = get_history()

        # 获取历史记录
        records = await history.get_history(
            user_id=user_id,
            hours=hours,
            include_long_term=include_long_term,
        )

        # 获取趋势分析
        trend = await history.get_trend(user_id=user_id, hours=min(hours, 6))

        return EmotionHistoryResponse(
            user_id=user_id,
            records=records,
            trend=trend,
            record_count=len(records),
        )

    except Exception as e:
        logger.error(f"获取情绪历史失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"获取情绪历史失败: {str(e)}"
        )


@app.get("/emotion/params/{user_id}", response_model=LLMParamsResponse)
async def get_llm_parameters(user_id: str):
    """
    获取当前LLM参数建议。

    基于情绪动态调整temperature、repetition_penalty等参数，
    使AI的回复风格匹配用户当前情绪状态。
    """
    try:
        engine = get_engine()
        state = engine.get_current_state(user_id)
        params = get_llm_params(state)

        return LLMParamsResponse(
            user_id=user_id,
            temperature=params["temperature"],
            top_p=params["top_p"],
            top_k=params["top_k"],
            repetition_penalty=params["repetition_penalty"],
            current_mood=state.mood,
        )

    except Exception as e:
        logger.error(f"获取LLM参数失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"获取LLM参数失败: {str(e)}"
        )


@app.get("/emotion/memory-weight/{user_id}", response_model=MemoryWeightResponse)
async def get_memory_weight_endpoint(user_id: str):
    """
    获取当前记忆写入权重。

    情绪越偏离中性，权重越高（0.5-1.5），
    用于控制记忆系统记录的重要性。
    """
    try:
        engine = get_engine()
        state = engine.get_current_state(user_id)
        weight = get_memory_weight(state)

        # 计算偏离程度
        deviation = (
            (state.pleasure - 0.5) ** 2
            + (state.arousal - 0.5) ** 2
            + (state.dominance - 0.5) ** 2
        ) ** 0.5
        max_dev = (3 * 0.25) ** 0.5
        normalized_dev = deviation / max_dev if max_dev > 0 else 0

        return MemoryWeightResponse(
            user_id=user_id,
            weight=weight,
            current_mood=state.mood,
            deviation=round(normalized_dev, 4),
        )

    except Exception as e:
        logger.error(f"获取记忆权重失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"获取记忆权重失败: {str(e)}"
        )


@app.get(
    "/emotion/description/{user_id}",
    response_model=EmotionDescriptionResponse,
)
async def get_emotion_description(user_id: str):
    """
    获取情绪描述文本。

    将PAD向量映射为自然语言描述，用于注入LLM的system prompt，
    让AI感知用户当前情绪并调整回复风格。
    """
    try:
        engine = get_engine()
        state = engine.get_current_state(user_id)
        description = engine.describe_emotion(state)

        return EmotionDescriptionResponse(
            user_id=user_id,
            description=description,
            current_mood=state.mood,
        )

    except Exception as e:
        logger.error(f"获取情绪描述失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"获取情绪描述失败: {str(e)}"
        )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查端点"""
    return HealthResponse()


# ============================================================
# 直接运行
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8002)
