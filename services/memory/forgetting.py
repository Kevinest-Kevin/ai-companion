"""
遗忘曲线算法模块 - 基于艾宾浩斯遗忘曲线的记忆衰减模型
"""

import math
import logging
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

# ============================================================
# 遗忘曲线参数
# ============================================================

# 各类记忆的基础遗忘率 λ (lambda)
BASE_LAMBDA = {
    "strategy": 0.10,   # 策略记忆 - 最不容易遗忘
    "fact": 0.16,        # 事实记忆
    "assumption": 0.20,  # 假设记忆
    "failure": 0.35,     # 失败教训 - 最容易被遗忘（回避机制）
}

# 遗忘强度阈值：低于此值的记忆将被裁剪（标记为deleted）
FORGET_THRESHOLD = 0.05

# 模糊化等级阈值（用于blur.py中的4级模糊化）
BLUR_THRESHOLDS = {
    "clear": 0.7,       # >0.7: 清晰
    "gist": 0.4,         # 0.4-0.7: 要点
    "impression": 0.15,  # 0.15-0.4: 印象
    "trace": 0.0,        # <0.15: 痕迹
}

# 回忆增强因子：每次被召回时strength增加的比例
RECALL_BOOST = 0.2


def calculate_days_since(created_at: str) -> float:
    """
    计算从创建时间到现在的天数

    Args:
        created_at: ISO格式的时间字符串

    Returns:
        天数（浮点数）
    """
    try:
        created_dt = datetime.fromisoformat(created_at)
        # 如果created_at没有时区信息，假设为UTC
        if created_dt.tzinfo is None:
            created_dt = created_dt.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        delta = now - created_dt
        return delta.total_seconds() / 86400.0  # 转换为天数
    except Exception:
        return 0.0


def calculate_strength(memory: Dict[str, Any], current_time: Optional[datetime] = None) -> float:
    """
    根据遗忘曲线计算记忆的当前strength

    核心公式：
        base_lambda = 按类别的基础遗忘率
        effective_lambda = base_lambda × (1 - importance × 0.8)

        如果 days < 30:
            effective_lambda *= (1 - emotional_intensity × 0.5)  [情感延缓衰减]
        如果 days >= 30:
            effective_lambda *= (1 + emotional_intensity × 0.3)  [情感加速衰退]

        strength = importance × exp(-effective_lambda × days) × (1 + recall_count × 0.2)

    Args:
        memory: 记忆对象字典，需包含字段:
                memory_type, importance, emotional_intensity,
                created_at, access_count
        current_time: 当前时间（可选，默认使用当前UTC时间）

    Returns:
        计算后的strength值 (0-1范围)
    """
    memory_type = memory.get("memory_type", "fact")
    importance = memory.get("importance", 0.5)
    emotional_intensity = memory.get("emotional_intensity", 0.0)
    created_at = memory.get("created_at", "")
    access_count = memory.get("access_count", 0)

    # 参数归一化
    importance = max(0.0, min(1.0, importance))
    emotional_intensity = max(0.0, min(1.0, emotional_intensity))

    # 计算天数
    days = calculate_days_since(created_at)

    # 获取基础遗忘率
    base_lambda = BASE_LAMBDA.get(memory_type, BASE_LAMBDA["fact"])

    # 计算有效遗忘率
    # 重要性越高，遗忘越慢
    effective_lambda = base_lambda * (1.0 - importance * 0.8)

    # 情感因素调节
    if days < 30:
        # 短期内情感记忆更牢固
        effective_lambda *= (1.0 - emotional_intensity * 0.5)
    else:
        # 长期后情感记忆加速衰退（保护机制）
        effective_lambda *= (1.0 + emotional_intensity * 0.3)

    # 确保有效遗忘率不为负数
    effective_lambda = max(0.001, effective_lambda)

    # 计算遗忘曲线: strength = importance × e^(-λt)
    decay_factor = math.exp(-effective_lambda * days)

    # 回忆增强：每次被访问都会增加记忆强度
    recall_boost = 1.0 + access_count * RECALL_BOOST

    # 最终strength
    strength = importance * decay_factor * recall_boost

    # 裁剪到[0, 1]范围
    strength = max(0.0, min(1.0, strength))

    return strength


def get_blur_level(strength: float) -> int:
    """
    根据strength值确定模糊化等级

    Args:
        strength: 记忆strength值

    Returns:
        模糊等级: 0=清晰, 1=要点, 2=印象, 3=痕迹
    """
    if strength > BLUR_THRESHOLDS["clear"]:
        return 0
    elif strength > BLUR_THRESHOLDS["gist"]:
        return 1
    elif strength > BLUR_THRESHOLDS["impression"]:
        return 2
    else:
        return 3


def consolidate_memories(
    memories: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    记忆整理：遍历所有记忆，重新计算strength，标记需要裁剪和模糊化的记忆

    Args:
        memories: 记忆对象列表

    Returns:
        整理结果: {
            "total_processed": 处理总数,
            "forgotten": 被遗忘的记忆ID列表,
            "blur_updates": {memory_id: new_blur_level} 需要更新模糊等级的记忆,
            "strength_updates": {memory_id: new_strength} strength变化,
        }
    """
    result = {
        "total_processed": len(memories),
        "forgotten": [],
        "blur_updates": {},
        "strength_updates": {},
    }

    now = datetime.now(timezone.utc)

    for memory in memories:
        memory_id = memory["id"]

        # 计算新的strength
        new_strength = calculate_strength(memory, now)
        old_strength = memory.get("strength", 1.0)

        # 记录strength变化（仅当有明显变化时）
        if abs(new_strength - old_strength) > 0.001:
            result["strength_updates"][memory_id] = round(new_strength, 6)

        # 检查是否需要遗忘（裁剪）
        if new_strength < FORGET_THRESHOLD:
            result["forgotten"].append(memory_id)
            continue

        # 检查模糊化等级是否变化
        new_blur = get_blur_level(new_strength)
        old_blur = memory.get("blur_level", 0)
        if new_blur != old_blur:
            result["blur_updates"][memory_id] = new_blur

    return result


def reinforce_memory(
    memory: Dict[str, Any],
    boost_factor: float = RECALL_BOOST,
) -> float:
    """
    回忆增强：当记忆被召回时增加其strength

    每次被召回时: strength += importance × boost_factor
    上限为1.0

    Args:
        memory: 记忆对象
        boost_factor: 增强因子（默认0.2）

    Returns:
        增强后的strength值
    """
    current_strength = memory.get("strength", 1.0)
    importance = memory.get("importance", 0.5)

    # 重要性越高的记忆，回忆增强效果越明显
    boost = importance * boost_factor

    new_strength = min(1.0, current_strength + boost)

    return new_strength


def calculate_consolidation_score(
    memory: Dict[str, Any],
) -> float:
    """
    计算记忆整理优先级分数
    用于决定哪些记忆应该优先进行整理

    分数越高越需要整理：
    - strength低的优先
    - 创建时间久的优先
    - 访问次数少的优先

    Args:
        memory: 记忆对象

    Returns:
        整理优先级分数
    """
    strength = memory.get("strength", 1.0)
    access_count = memory.get("access_count", 0)
    created_at = memory.get("created_at", "")

    days = calculate_days_since(created_at)

    # 低strength + 长时间未访问 + 创建已久 = 高分
    score = (1.0 - strength) * 0.5 + min(days / 365.0, 1.0) * 0.3
    if access_count > 0:
        score += (1.0 / (access_count + 1)) * 0.2
    else:
        score += 0.2

    return score
