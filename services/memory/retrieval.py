"""
混合检索Pipeline - 向量语义搜索 + 关键词匹配 + 多因素排序
"""

import math
import logging
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Set

from memory_store import MemoryStore
from forgetting import reinforce_memory, calculate_days_since

logger = logging.getLogger(__name__)

# ============================================================
# 检索参数配置
# ============================================================

# 第一轮向量搜索返回数量
VECTOR_SEARCH_TOP_K = 20

# 排序权重
WEIGHT_SEMANTIC = 0.35     # 语义相似度权重
WEIGHT_STRENGTH = 0.25     # 记忆strength权重
WEIGHT_KEYWORD = 0.20      # BM25关键词匹配权重
WEIGHT_TIME = 0.10         # 时间衰减权重
WEIGHT_ENTITY = 0.10       # 实体增强权重


def _compute_semantic_score(distance: float) -> float:
    """
    将ChromaDB的cosine距离转换为相似度分数 (0-1)

    cosine距离范围 [0, 2]，转换为相似度：
    similarity = 1 - distance/2
    映射到 [0, 1]，距离越小相似度越高

    Args:
        distance: ChromaDB返回的cosine距离

    Returns:
        归一化相似度分数
    """
    return max(0.0, min(1.0, 1.0 - distance / 2.0))


def _compute_time_decay(created_at: str) -> float:
    """
    计算时间衰减因子

    最近创建的记忆得分更高
    使用指数衰减: score = exp(-days / 365)

    Args:
        created_at: 创建时间

    Returns:
        时间衰减分数 (0-1)
    """
    days = calculate_days_since(created_at)
    return math.exp(-days / 365.0)


def _compute_keyword_score(
    content: str,
    query: str,
) -> float:
    """
    计算关键词匹配分数（简化版BM25）

    统计查询词在记忆内容中的出现频率，进行归一化

    Args:
        content: 记忆内容
        query: 查询文本

    Returns:
        关键词匹配分数 (0-1)
    """
    if not content or not query:
        return 0.0

    # 分词（简单按空格和常见分隔符分割）
    import re
    query_words = set(re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+', query.lower()))
    content_words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+', content.lower())

    if not query_words:
        return 0.0

    # 统计命中次数
    hits = sum(1 for w in content_words if w in query_words)

    # 归一化：命中数 / (内容长度 + 常数)，类似BM25的简化
    k1 = 1.5  # BM25参数
    b = 0.75  # BM25参数

    avg_dl = 50  # 假设平均文档长度
    dl = len(content_words)

    # 简化BM25计算
    score = 0.0
    for qw in query_words:
        tf = content_words.count(qw)
        if tf > 0:
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * dl / avg_dl)
            score += numerator / denominator

    # 归一化到[0, 1]
    max_possible = len(query_words) * (k1 + 1) / k1
    if max_possible > 0:
        score = min(1.0, score / max_possible)

    return score


def _extract_entities(content: str) -> Set[str]:
    """
    从内容中提取简单实体（中文名词短语和英文专有名词）

    Args:
        content: 文本内容

    Returns:
        实体集合
    """
    import re

    entities = set()

    # 提取英文大写开头的单词（可能是专有名词）
    english_proper = re.findall(r'\b[A-Z][a-z]+\b', content)
    entities.update(english_proper)

    # 提取中文连续2-4字的名词性短语（简化处理）
    chinese_chars = re.findall(r'[\u4e00-\u9fff]{2,4}', content)
    entities.update(chinese_chars)

    return entities


def _compute_entity_score(
    content: str,
    query: str,
) -> float:
    """
    计算实体匹配增强分数

    提取查询和内容中的实体，计算Jaccard相似度

    Args:
        content: 记忆内容
        query: 查询文本

    Returns:
        实体匹配分数 (0-1)
    """
    content_entities = _extract_entities(content)
    query_entities = _extract_entities(query)

    if not query_entities:
        return 0.0

    # Jaccard相似度
    intersection = content_entities & query_entities
    union = content_entities | query_entities

    if not union:
        return 0.0

    return len(intersection) / len(union)


def retrieve_memories(
    store: MemoryStore,
    user_id: str,
    query: str,
    top_k: int = 10,
    memory_types: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    混合检索记忆 - 两轮检索Pipeline

    第一轮：ChromaDB向量搜索(top_k=20) + 关键词匹配
    第二轮：多因素排序

    综合得分 = 0.35 × 语义相似度 + 0.25 × 记忆strength
             + 0.20 × BM25关键词 + 0.10 × 时间衰减
             + 0.10 × 实体增强

    被召回的记忆自动reinforce（访问计数+1，strength增加）

    Args:
        store: MemoryStore实例
        user_id: 用户ID
        query: 查询文本
        top_k: 最终返回结果数量
        memory_types: 记忆类型过滤

    Returns:
        {
            "results": 排序后的记忆列表,
            "query": 查询文本,
            "total_candidates": 候选记忆数,
        }
    """
    # ========================================
    # 第一轮：向量搜索 + 关键词匹配
    # ========================================

    # 向量搜索
    vector_results = store.vector_search(
        query=query,
        user_id=user_id,
        top_k=VECTOR_SEARCH_TOP_K,
        memory_types=memory_types,
    )

    # 获取向量搜索结果中的memory_id集合
    vector_ids = set(r["id"] for r in vector_results)

    # 关键词搜索（提取查询中的关键词）
    import re
    keywords = re.findall(r'[\u4e00-\u9fff]{2,}|[a-zA-Z]{3,}', query)
    keyword_results = store.keyword_search(
        user_id=user_id,
        keywords=keywords if keywords else [query],
        memory_types=memory_types,
    )

    # 合并候选集（去重）
    all_candidates: Dict[str, Dict[str, Any]] = {}

    # 添加向量搜索结果
    for r in vector_results:
        mem_id = r["id"]
        # 获取SQLite中的完整记忆信息
        memory = store.get_memory_by_id(mem_id)
        if memory and memory.get("status") == "active":
            all_candidates[mem_id] = {
                "memory": memory,
                "semantic_distance": r.get("distance", 1.0),
                "source": "vector",
            }

    # 添加关键词搜索结果（不在向量结果中的）
    for memory in keyword_results:
        mem_id = memory["id"]
        if mem_id not in all_candidates and memory.get("status") == "active":
            all_candidates[mem_id] = {
                "memory": memory,
                "semantic_distance": 1.0,  # 无向量距离，设为最大值
                "source": "keyword",
            }

    if not all_candidates:
        return {
            "results": [],
            "query": query,
            "total_candidates": 0,
        }

    # ========================================
    # 第二轮：多因素排序
    # ========================================

    scored_results = []
    for mem_id, candidate in all_candidates.items():
        memory = candidate["memory"]
        content = memory.get("content", "")
        semantic_distance = candidate["semantic_distance"]

        # 1. 语义相似度分数
        semantic_score = _compute_semantic_score(semantic_distance)

        # 2. 记忆strength
        strength = memory.get("strength", 1.0)

        # 3. 关键词匹配分数 (BM25简化)
        keyword_score = _compute_keyword_score(content, query)

        # 4. 时间衰减
        created_at = memory.get("created_at", "")
        time_score = _compute_time_decay(created_at)

        # 5. 实体增强
        entity_score = _compute_entity_score(content, query)

        # 综合得分
        final_score = (
            WEIGHT_SEMANTIC * semantic_score
            + WEIGHT_STRENGTH * strength
            + WEIGHT_KEYWORD * keyword_score
            + WEIGHT_TIME * time_score
            + WEIGHT_ENTITY * entity_score
        )

        scored_results.append({
            "memory": memory,
            "score": round(final_score, 6),
            "score_breakdown": {
                "semantic": round(semantic_score, 4),
                "strength": round(strength, 4),
                "keyword": round(keyword_score, 4),
                "time_decay": round(time_score, 4),
                "entity": round(entity_score, 4),
            },
            "source": candidate["source"],
        })

    # 按综合得分降序排序
    scored_results.sort(key=lambda x: x["score"], reverse=True)

    # 取top_k结果
    top_results = scored_results[:top_k]

    # ========================================
    # 召回增强：对被召回的记忆进行reinforce
    # ========================================

    for result in top_results:
        memory = result["memory"]
        mem_id = memory["id"]

        try:
            # 增加访问计数
            store.increment_access_count(mem_id)

            # 计算新的strength并更新
            new_strength = reinforce_memory(memory)
            store.update_memory_strength(mem_id, new_strength)

            logger.debug(f"记忆{mem_id}被召回，strength增强至{new_strength:.4f}")
        except Exception as e:
            logger.warning(f"记忆{mem_id}增强失败: {e}")

    # 格式化返回结果
    formatted_results = []
    for result in top_results:
        memory = result["memory"]
        formatted_results.append({
            "memory_id": memory["id"],
            "content": memory["content"],
            "summary": memory.get("summary", ""),
            "memory_type": memory["memory_type"],
            "category": memory.get("category", ""),
            "importance": memory.get("importance", 0.5),
            "strength": memory.get("strength", 1.0),
            "blur_level": memory.get("blur_level", 0),
            "access_count": memory.get("access_count", 0),
            "created_at": memory.get("created_at", ""),
            "score": result["score"],
            "score_breakdown": result["score_breakdown"],
            "source": result["source"],
        })

    return {
        "results": formatted_results,
        "query": query,
        "total_candidates": len(all_candidates),
    }
