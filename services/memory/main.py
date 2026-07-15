"""
记忆管理服务 - FastAPI服务入口

提供记忆的写入、检索、整理、统计等REST API
"""

import os
import logging
from contextlib import asynccontextmanager
from typing import Optional, List

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from memory_store import MemoryStore
from forgetting import consolidate_memories, get_blur_level
from blur import update_blur_summary, get_display_content
from retrieval import retrieve_memories

# ============================================================
# 日志配置
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("memory_service")

# ============================================================
# 全局存储实例
# ============================================================

store: Optional[MemoryStore] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理：启动时初始化存储，关闭时释放资源"""
    global store
    logger.info("正在初始化MemoryStore...")
    store = MemoryStore()
    logger.info("MemoryStore初始化完成，服务就绪")
    yield
    if store:
        store.close()
    logger.info("服务关闭")


# ============================================================
# FastAPI应用
# ============================================================

app = FastAPI(
    title="AI伴侣记忆管理服务",
    description="提供记忆写入、检索、整理、模糊化等功能的REST API",
    version="1.0.0",
    lifespan=lifespan,
)

# ============================================================
# Pydantic数据模型
# ============================================================


class WriteMemoryRequest(BaseModel):
    """写入记忆请求"""
    user_id: str = Field(..., description="用户ID")
    content: str = Field(..., description="记忆内容", min_length=1)
    importance: float = Field(0.5, ge=0.0, le=1.0, description="重要性评分")
    emotional_valence: float = Field(0.0, ge=-1.0, le=1.0, description="情感效价")
    emotional_intensity: float = Field(0.0, ge=0.0, le=1.0, description="情感强度")
    category: str = Field("general", description="记忆分类")
    memory_type: str = Field("fact", description="记忆类型: fact/strategy/assumption/failure")
    source_session: str = Field("", description="来源会话ID")


class RetrieveMemoryRequest(BaseModel):
    """检索记忆请求"""
    user_id: str = Field(..., description="用户ID")
    query: str = Field(..., description="查询文本", min_length=1)
    top_k: int = Field(10, ge=1, le=50, description="返回结果数量")
    memory_types: Optional[List[str]] = Field(None, description="记忆类型过滤")


class ConsolidateRequest(BaseModel):
    """记忆整理请求"""
    user_id: str = Field(..., description="用户ID")
    memory_types: Optional[List[str]] = Field(None, description="记忆类型过滤")


class ShortTermWriteRequest(BaseModel):
    """写入短期记忆请求"""
    user_id: str = Field(..., description="用户ID")
    session_id: str = Field(..., description="会话ID")
    content: str = Field(..., description="对话内容")
    role: str = Field("user", description="角色: user/assistant")


class SemanticWriteRequest(BaseModel):
    """写入语义记忆请求"""
    user_id: str = Field(..., description="用户ID")
    entity: str = Field(..., description="实体名称")
    attribute: str = Field(..., description="属性名称")
    value: str = Field(..., description="属性值")
    confidence: float = Field(0.5, ge=0.0, le=1.0, description="置信度")


# ============================================================
# API端点
# ============================================================


@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "service": "memory-management",
        "version": "1.0.0",
    }


@app.post("/memory/write")
async def write_memory(req: WriteMemoryRequest):
    """
    写入新记忆

    将记忆内容写入ChromaDB向量存储和SQLite结构化存储，
    自动生成嵌入向量
    """
    try:
        result = store.write_memory(
            user_id=req.user_id,
            content=req.content,
            importance=req.importance,
            emotional_valence=req.emotional_valence,
            emotional_intensity=req.emotional_intensity,
            category=req.category,
            memory_type=req.memory_type,
            source_session=req.source_session,
        )
        return {"code": 0, "message": "记忆写入成功", "data": result}
    except Exception as e:
        logger.error(f"记忆写入失败: {e}")
        raise HTTPException(status_code=500, detail=f"记忆写入失败: {str(e)}")


@app.post("/memory/retrieve")
async def retrieve_memory(req: RetrieveMemoryRequest):
    """
    混合检索相关记忆

    两轮检索Pipeline：
    1. ChromaDB向量搜索 + 关键词匹配
    2. 多因素排序（语义相似度+strength+关键词+时间+实体）
    被召回的记忆自动增强strength
    """
    try:
        result = retrieve_memories(
            store=store,
            user_id=req.user_id,
            query=req.query,
            top_k=req.top_k,
            memory_types=req.memory_types,
        )
        return {"code": 0, "message": "检索成功", "data": result}
    except Exception as e:
        logger.error(f"记忆检索失败: {e}")
        raise HTTPException(status_code=500, detail=f"记忆检索失败: {str(e)}")


@app.get("/memory/context/{user_id}")
async def get_context(
    user_id: str,
    limit: int = Query(10, ge=1, le=50, description="返回轮数上限"),
):
    """
    获取短期记忆上下文

    返回用户最近的对话摘要，用于构建对话上下文
    """
    try:
        context = store.get_short_term_context(user_id)
        # 截取最近的limit条
        context = context[-limit:] if len(context) > limit else context
        return {
            "code": 0,
            "message": "获取成功",
            "data": {
                "user_id": user_id,
                "context": context,
                "total_rounds": len(context),
            },
        }
    except Exception as e:
        logger.error(f"获取上下文失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取上下文失败: {str(e)}")


@app.post("/memory/short-term/write")
async def write_short_term(req: ShortTermWriteRequest):
    """
    写入短期记忆（对话轮次）

    超出阈值时自动触发摘要压缩
    """
    try:
        result = store.write_short_term(
            user_id=req.user_id,
            session_id=req.session_id,
            content=req.content,
            role=req.role,
        )
        return {"code": 0, "message": "短期记忆写入成功", "data": result}
    except Exception as e:
        logger.error(f"短期记忆写入失败: {e}")
        raise HTTPException(status_code=500, detail=f"短期记忆写入失败: {str(e)}")


@app.post("/memory/consolidate")
async def consolidate_memory(req: ConsolidateRequest):
    """
    手动触发记忆整理

    流程：
    1. 遍历用户所有活跃记忆
    2. 根据遗忘曲线重新计算strength
    3. 裁剪strength < 0.05的记忆（标记为deleted）
    4. 更新模糊化等级
    5. 生成模糊化摘要
    """
    try:
        # 获取用户所有活跃记忆
        memories = store.get_memories_by_user(
            user_id=req.user_id,
            memory_types=req.memory_types,
            status="active",
        )

        if not memories:
            return {
                "code": 0,
                "message": "没有需要整理的记忆",
                "data": {
                    "total_processed": 0,
                    "forgotten": [],
                    "blurred": [],
                },
            }

        # 执行遗忘曲线计算和整理
        consolidation_result = consolidate_memories(memories)

        # 处理遗忘的记忆（标记为deleted）
        for mem_id in consolidation_result["forgotten"]:
            store.delete_memory(mem_id)
            logger.info(f"记忆已遗忘（裁剪）: {mem_id}")

        # 更新strength
        for mem_id, new_strength in consolidation_result["strength_updates"].items():
            store.update_memory_strength(mem_id, new_strength)

        # 更新模糊化等级并生成摘要
        blurred_count = 0
        for mem_id, new_blur in consolidation_result["blur_updates"].items():
            memory = store.get_memory_by_id(mem_id)
            if memory:
                store.update_memory_blur_level(mem_id, new_blur)

                # 生成新的模糊化摘要
                memory["strength"] = consolidation_result["strength_updates"].get(
                    mem_id, memory["strength"]
                )
                memory["blur_level"] = new_blur
                new_summary = update_blur_summary(memory)
                if new_summary:
                    store.update_memory_summary(mem_id, new_summary)
                    blurred_count += 1

        return {
            "code": 0,
            "message": "记忆整理完成",
            "data": {
                "total_processed": consolidation_result["total_processed"],
                "forgotten": len(consolidation_result["forgotten"]),
                "blurred": blurred_count,
                "strength_updated": len(consolidation_result["strength_updates"]),
            },
        }
    except Exception as e:
        logger.error(f"记忆整理失败: {e}")
        raise HTTPException(status_code=500, detail=f"记忆整理失败: {str(e)}")


@app.get("/memory/stats/{user_id}")
async def get_stats(user_id: str):
    """获取记忆统计信息"""
    try:
        stats = store.get_stats(user_id)
        return {"code": 0, "message": "获取成功", "data": stats}
    except Exception as e:
        logger.error(f"获取统计失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取统计失败: {str(e)}")


@app.get("/memory/semantic/{user_id}")
async def get_semantic(user_id: str):
    """
    获取语义记忆（用户画像）

    返回用户的实体-属性-值三元组列表
    """
    try:
        semantic_memories = store.get_semantic_memories(user_id)

        # 按实体组织数据
        profile = {}
        for sm in semantic_memories:
            entity = sm["entity"]
            if entity not in profile:
                profile[entity] = {}
            profile[entity][sm["attribute"]] = {
                "value": sm["value"],
                "confidence": sm["confidence"],
            }

        return {
            "code": 0,
            "message": "获取成功",
            "data": {
                "user_id": user_id,
                "profile": profile,
                "total_attributes": len(semantic_memories),
            },
        }
    except Exception as e:
        logger.error(f"获取语义记忆失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取语义记忆失败: {str(e)}")


@app.post("/memory/semantic/write")
async def write_semantic(req: SemanticWriteRequest):
    """写入语义记忆（用户画像属性）"""
    try:
        result = store.write_semantic_memory(
            user_id=req.user_id,
            entity=req.entity,
            attribute=req.attribute,
            value=req.value,
            confidence=req.confidence,
        )
        return {"code": 0, "message": "语义记忆写入成功", "data": result}
    except Exception as e:
        logger.error(f"语义记忆写入失败: {e}")
        raise HTTPException(status_code=500, detail=f"语义记忆写入失败: {str(e)}")


@app.get("/memory/{memory_id}/display")
async def get_memory_display(memory_id: str):
    """
    获取记忆的展示内容（应用模糊化）

    根据当前strength返回对应模糊等级的展示内容
    """
    try:
        memory = store.get_memory_by_id(memory_id)
        if not memory:
            raise HTTPException(status_code=404, detail="记忆不存在")

        display = get_display_content(memory)
        return {"code": 0, "message": "获取成功", "data": display}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取展示内容失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取展示内容失败: {str(e)}")


@app.delete("/memory/{memory_id}")
async def delete_memory(memory_id: str):
    """删除指定记忆（软删除，标记为deleted）"""
    try:
        success = store.delete_memory(memory_id)
        if not success:
            raise HTTPException(status_code=404, detail="记忆不存在或已删除")
        return {"code": 0, "message": "记忆已删除", "data": {"memory_id": memory_id}}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除记忆失败: {e}")
        raise HTTPException(status_code=500, detail=f"删除记忆失败: {str(e)}")


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8001"))
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        log_level="info",
    )
