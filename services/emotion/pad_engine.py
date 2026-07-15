"""
PAD三维情绪引擎 — AI伴侣情绪管理核心

PAD模型：Pleasure(愉悦度), Arousal(唤醒度), Dominance(支配度)
三维空间，每个维度范围 0-1，中性点为 0.5

支持：
- 短期情绪（快速波动）+ 长期心情（缓慢变化）
- 情绪衰减、惯性平滑、信任度更新
- 情绪标签映射、描述生成、LLM参数建议
"""

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

# ============================================================
# 情绪标签映射
# ============================================================

# 8种离散情绪标签，基于Pleasure(效价)和Arousal(唤醒度)二维映射
MOOD_MAP = {
    # (high_pleasure, high_arousal)
    (True, True): "excited",      # 高愉悦 + 高唤醒 → 兴奋
    (True, False): "calm",        # 高愉悦 + 低唤醒 → 平静
    (False, True): "angry",       # 低愉悦 + 高唤醒 → 愤怒/烦躁
    (False, False): "sad",        # 低愉悦 + 低唤醒 → 悲伤/低落
}

# 更细粒度的情绪标签，考虑中性区域
MOOD_BOUNDARY = 0.1  # 距离中性点0.1以上才算偏离


# ============================================================
# 情绪描述映射 — 将PAD向量转换为自然语言描述
# ============================================================

EMOTION_DESCRIPTIONS = {
    # P高, A高
    "happy_excited": [
        "你现在心情非常愉悦，充满活力和热情，对一切都感到积极乐观。",
        "你正处于兴高采烈的状态，精力充沛，愿意积极互动和探索。",
        "你感到非常开心和兴奋，对世界充满好奇和期待。",
    ],
    # P高, A中
    "happy_calm": [
        "你现在心情愉快，内心平和满足，感到舒适放松。",
        "你处于愉悦而安宁的状态，对生活感到满意。",
        "你心情不错，处于一种温和的积极状态。",
    ],
    # P高, A低
    "happy_relaxed": [
        "你现在感到满足和放松，虽然不兴奋但内心平和愉悦。",
        "你处于一种慵懒但愉快的状态，享受当下的宁静。",
        "你心情平静而满足，不想做什么特别的事，就这样挺好。",
    ],
    # P中, A高
    "neutral_excited": [
        "你情绪中性但充满精力，处于活跃但情绪波动不大的状态。",
        "你感到精神充沛，情绪上既不特别高兴也不低落。",
    ],
    # P中, A中
    "neutral": [
        "你情绪平稳，处于中性状态，没有明显的情绪波动。",
        "你现在心情平和，不悲不喜，处于稳定的情绪状态。",
    ],
    # P中, A低
    "neutral_low": [
        "你感到有些疲倦和缺乏动力，情绪上比较平静但提不起劲。",
        "你处于一种慵懒的状态，什么都不太想做。",
    ],
    # P低, A高
    "sad_anxious": [
        "你现在有些不安和烦躁，负面情绪比较明显，可能需要一些安慰。",
        "你感到焦虑和不满，情绪处于比较紧张的状态。",
    ],
    # P低, A中
    "sad_mild": [
        "你现在心情不太好，有些低落和沮丧，对事情的看法偏向消极。",
        "你处于一种不太愉快的情绪状态，内心有些沉重。",
    ],
    # P低, A低
    "sad_bored": [
        "你现在感到低落和无聊，缺乏动力和兴趣，内心有些空虚。",
        "你处于情绪低谷，感到悲伤和无助，需要关心和陪伴。",
    ],
}


# ============================================================
# LLM参数建议 — 基于情绪动态调整生成参数
# ============================================================

def get_llm_params(state: "EmotionalState") -> dict:
    """
    基于当前情绪状态，生成LLM推理参数建议。

    策略：
    - 高唤醒 → temperature +0.2（更活跃多样的表达）
    - 低愉悦 → repetition_penalty +0.15（避免重复消极内容）
    - 高信任度 → 可以更亲密开放的表达（降低top_p过滤）
    - 高支配度 → 减少penalty（用户更自信，AI可以更直接）
    """
    # 基础参数
    temperature = 0.7
    top_p = 0.9
    repetition_penalty = 1.1
    top_k = 40

    # 唤醒度影响temperature：高唤醒 → 更活跃的表达
    arousal_offset = (state.arousal - 0.5) * 0.4  # 范围: -0.2 ~ +0.2
    temperature += arousal_offset

    # 愉悦度影响repetition_penalty：低愉悦 → 避免重复消极内容
    if state.pleasure < 0.4:
        repetition_penalty += 0.15

    # 信任度影响top_p：高信任 → 更开放的表达
    trust_factor = state.trust
    top_p = 0.9 + (trust_factor - 0.5) * 0.1  # 范围: 0.85 ~ 0.95

    # 支配度微调
    if state.dominance > 0.7:
        repetition_penalty -= 0.05  # 用户自信时，AI可以更直接
    elif state.dominance < 0.3:
        temperature += 0.05  # 用户顺从时，AI稍微温和些

    # 约束范围
    temperature = max(0.3, min(1.5, temperature))
    top_p = max(0.5, min(0.99, top_p))
    repetition_penalty = max(1.0, min(1.5, repetition_penalty))

    return {
        "temperature": round(temperature, 3),
        "top_p": round(top_p, 3),
        "top_k": top_k,
        "repetition_penalty": round(repetition_penalty, 3),
    }


# ============================================================
# 记忆权重 — 情绪偏离中性程度决定记忆写入权重
# ============================================================

def get_memory_weight(state: "EmotionalState") -> float:
    """
    计算记忆写入权重。

    原理：情绪越偏离中性，记忆越深刻，权重越高。
    中性(0.5, 0.5, 0.5) → 权重 0.5
    极端情绪 → 权重最高 1.5
    """
    # 计算PAD三维偏离中性点的欧氏距离
    deviation = (
        (state.pleasure - 0.5) ** 2
        + (state.arousal - 0.5) ** 2
        + (state.dominance - 0.5) ** 2
    ) ** 0.5

    # 最大可能偏离距离（三维都到边界）: sqrt(3 * 0.25) ≈ 0.866
    max_deviation = (3 * 0.25) ** 0.5  # ≈ 0.866

    # 归一化到 0-1
    normalized = min(deviation / max_deviation, 1.0)

    # 映射到 0.5-1.5
    weight = 0.5 + normalized * 1.0

    return round(weight, 3)


# ============================================================
# EmotionalState — 情绪状态数据类
# ============================================================

@dataclass
class EmotionalState:
    """PAD三维情绪状态"""

    pleasure: float = 0.5     # 愉悦度 0-1, 0.5中性
    arousal: float = 0.5      # 唤醒度 0-1, 0.5中性
    dominance: float = 0.5    # 支配度 0-1, 0.5中性
    mood: str = "neutral"     # 离散情绪标签
    trust: float = 0.5        # 关系信任度 0-1
    stability: float = 0.5    # 情绪稳定性 0-1

    def to_dict(self) -> dict:
        """序列化为字典"""
        return {
            "pleasure": round(self.pleasure, 4),
            "arousal": round(self.arousal, 4),
            "dominance": round(self.dominance, 4),
            "mood": self.mood,
            "trust": round(self.trust, 4),
            "stability": round(self.stability, 4),
        }

    def clone(self) -> "EmotionalState":
        """深拷贝"""
        return EmotionalState(
            pleasure=self.pleasure,
            arousal=self.arousal,
            dominance=self.dominance,
            mood=self.mood,
            trust=self.trust,
            stability=self.stability,
        )


# ============================================================
# PADEngine — PAD情绪引擎
# ============================================================

class PADEngine:
    """
    PAD三维情绪引擎

    管理用户的短期情绪（快速波动）和长期心情（缓慢变化），
    提供情绪更新、衰减、映射等核心功能。
    """

    def __init__(
        self,
        ollama_url: Optional[str] = None,
        model: str = "qwen3:4b",
        short_term_decay_rate: float = 0.05,
        long_term_decay_rate: float = 0.005,
        long_term_weight: float = 0.05,
        inertia: float = 0.7,
    ):
        """
        初始化情绪引擎。

        Args:
            ollama_url: Ollama服务地址
            model: 用于情感提取的模型名称
            short_term_decay_rate: 短期情绪每小时衰减率
            long_term_decay_rate: 长期心情每小时衰减率
            long_term_weight: 每轮交互对长期心情的影响权重
            inertia: EMA惯性系数（越大越稳定）
        """
        self.ollama_url = ollama_url or os.getenv(
            "OLLAMA_URL", "http://host.docker.internal:11434"
        )
        self.model = model
        self.short_term_decay_rate = short_term_decay_rate
        self.long_term_decay_rate = long_term_decay_rate
        self.long_term_weight = long_term_weight
        self.inertia = inertia

        # 用户状态存储：{user_id: (short_term_state, long_term_state)}
        self._states: dict[str, Tuple[EmotionalState, EmotionalState]] = {}

    # ----------------------------------------------------------
    # 状态管理
    # ----------------------------------------------------------

    def get_or_create_states(
        self, user_id: str
    ) -> Tuple[EmotionalState, EmotionalState]:
        """获取或创建用户的短期+长期情绪状态"""
        if user_id not in self._states:
            self._states[user_id] = (EmotionalState(), EmotionalState())
        return self._states[user_id]

    def get_current_state(self, user_id: str) -> EmotionalState:
        """获取用户当前（短期）情绪状态"""
        short_term, _ = self.get_or_create_states(user_id)
        return short_term

    def set_state(self, user_id: str, state: EmotionalState):
        """设置用户短期情绪状态（同时更新长期）"""
        _, long_term = self.get_or_create_states(user_id)
        self._states[user_id] = (state, long_term)

    # ----------------------------------------------------------
    # 核心算法
    # ----------------------------------------------------------

    def update_with_stimulus(
        self,
        current_state: EmotionalState,
        delta_p: float,
        delta_a: float,
        delta_d: float,
        sensitivity: float = 1.0,
    ) -> EmotionalState:
        """
        叠加情感刺激到当前情绪状态。

        Args:
            current_state: 当前情绪状态
            delta_p: 愉悦度变化量 (-1 ~ 1)
            delta_a: 唤醒度变化量 (-1 ~ 1)
            delta_d: 支配度变化量 (-1 ~ 1)
            sensitivity: 敏感度系数

        Returns:
            更新后的情绪状态（新对象，不修改原对象）
        """
        new_state = current_state.clone()

        # 应用敏感度系数
        dp = delta_p * sensitivity
        da = delta_a * sensitivity
        dd = delta_d * sensitivity

        # 稳定性影响：越不稳定，波动越大
        volatility = 1.0 + (1.0 - current_state.stability) * 0.5  # 1.0 ~ 1.5

        new_state.pleasure = self._clamp(new_state.pleasure + dp * volatility)
        new_state.arousal = self._clamp(new_state.arousal + da * volatility)
        new_state.dominance = self._clamp(new_state.dominance + dd * volatility)

        # 更新情绪标签
        new_state.mood = self.map_to_mood(new_state.pleasure, new_state.arousal)

        # 更新情绪稳定性（波动后稳定性略微降低）
        stimulus_magnitude = abs(dp) + abs(da) + abs(dd)
        new_state.stability = self._clamp(
            new_state.stability - stimulus_magnitude * 0.02
        )

        return new_state

    def decay_emotion(
        self,
        state: EmotionalState,
        hours_elapsed: float,
        decay_rate: float = 0.05,
    ) -> EmotionalState:
        """
        情绪随时间衰减，向中性点(0.5, 0.5, 0.5)回归。

        Args:
            state: 当前情绪状态
            hours_elapsed: 经过的小时数
            decay_rate: 衰减率（每小时向中性点靠近的比例）

        Returns:
            衰减后的情绪状态
        """
        factor = (1 - decay_rate) ** hours_elapsed

        new_state = state.clone()
        new_state.pleasure = 0.5 + (state.pleasure - 0.5) * factor
        new_state.arousal = 0.5 + (state.arousal - 0.5) * factor
        new_state.dominance = 0.5 + (state.dominance - 0.5) * factor

        # 稳定性随时间恢复
        new_state.stability = self._clamp(
            state.stability + hours_elapsed * 0.01
        )

        # 更新情绪标签
        new_state.mood = self.map_to_mood(new_state.pleasure, new_state.arousal)

        return new_state

    def apply_inertia(
        self,
        current: EmotionalState,
        target: EmotionalState,
        inertia: float = 0.7,
    ) -> EmotionalState:
        """
        使用EMA（指数移动平均）平滑过渡到目标情绪。

        new = inertia * current + (1 - inertia) * target

        Args:
            current: 当前情绪状态
            target: 目标情绪状态
            inertia: 惯性系数（越大越平滑，变化越慢）

        Returns:
            平滑后的情绪状态
        """
        new_state = current.clone()
        alpha = 1 - inertia  # 新值权重

        new_state.pleasure = current.pleasure * inertia + target.pleasure * alpha
        new_state.arousal = current.arousal * inertia + target.arousal * alpha
        new_state.dominance = current.dominance * inertia + target.dominance * alpha
        new_state.stability = (
            current.stability * inertia + target.stability * alpha
        )
        new_state.mood = self.map_to_mood(
            new_state.pleasure, new_state.arousal
        )

        return new_state

    def update_trust(
        self,
        current_trust: float,
        is_positive: bool,
    ) -> float:
        """
        更新信任度。

        - 积极互动 → 信任度 +0.01
        - 消极互动 → 信任度 -0.02（信任更容易丢失）

        Args:
            current_trust: 当前信任度
            is_positive: 是否为积极互动

        Returns:
            更新后的信任度
        """
        delta = 0.01 if is_positive else -0.02
        return self._clamp(current_trust + delta)

    def map_to_mood(self, pleasure: float, arousal: float) -> str:
        """
        将Pleasure和Arousal映射到8种离散情绪标签。

        映射策略：
        - 高唤醒 + 正效价 → excited（兴奋）
        - 低唤醒 + 正效价 → calm → relaxed（平静→放松）
        - 高唤醒 + 负效价 → angry → anxious（愤怒→焦虑）
        - 低唤醒 + 负效价 → sad → bored（悲伤→无聊）
        - 中性区域 → 根据具体位置细分
        """
        # 判断偏离中性方向
        p_high = pleasure > 0.5 + MOOD_BOUNDARY
        p_low = pleasure < 0.5 - MOOD_BOUNDARY
        a_high = arousal > 0.5 + MOOD_BOUNDARY
        a_low = arousal < 0.5 - MOOD_BOUNDARY

        p_neutral = not p_high and not p_low
        a_neutral = not a_high and not a_low

        if p_neutral and a_neutral:
            return "neutral"

        if p_high:
            if a_high:
                return "excited"
            elif a_low:
                # 区分 calm 和 relaxed
                if arousal < 0.3:
                    return "relaxed"
                return "calm"
            else:
                return "happy"

        if p_low:
            if a_high:
                # 区分 angry 和 anxious
                if arousal > 0.8:
                    return "angry"
                return "anxious"
            elif a_low:
                # 区分 sad 和 bored
                if pleasure < 0.3:
                    return "sad"
                return "bored"
            else:
                return "sad"

        # 中性愉悦，极端唤醒
        if a_high:
            return "anxious"
        if a_low:
            return "bored"

        return "neutral"

    def describe_emotion(self, state: EmotionalState) -> str:
        """
        将PAD情绪状态映射为自然语言描述，用于注入system prompt。

        Args:
            state: 情绪状态

        Returns:
            情绪描述文本
        """
        pleasure = state.pleasure
        arousal = state.arousal

        # 根据P和A的组合选择描述类别
        if pleasure > 0.6:
            if arousal > 0.6:
                category = "happy_excited"
            elif arousal > 0.4:
                category = "happy_calm"
            else:
                category = "happy_relaxed"
        elif pleasure < 0.4:
            if arousal > 0.6:
                category = "sad_anxious"
            elif arousal > 0.4:
                category = "sad_mild"
            else:
                category = "sad_bored"
        else:
            if arousal > 0.6:
                category = "neutral_excited"
            elif arousal > 0.4:
                category = "neutral"
            else:
                category = "neutral_low"

        # 从描述列表中轮换选择（使用确定性选择避免每次不同）
        descriptions = EMOTION_DESCRIPTIONS.get(category, ["你情绪平稳。"])
        # 基于愉悦度和唤醒度的小数部分选择描述
        index = int((pleasure * 10 + arousal * 7) % len(descriptions))
        base_desc = descriptions[index]

        # 附加信任度信息
        trust_note = ""
        if state.trust > 0.7:
            trust_note = "你对我非常信任，愿意敞开心扉。"
        elif state.trust < 0.3:
            trust_note = "你对我还有些防备，需要更多时间建立信任。"

        # 附加情绪稳定性信息
        stability_note = ""
        if state.stability < 0.3:
            stability_note = "你的情绪不太稳定，容易波动。"

        parts = [base_desc]
        if trust_note:
            parts.append(trust_note)
        if stability_note:
            parts.append(stability_note)

        return " ".join(parts)

    def update_long_term(
        self,
        long_term: EmotionalState,
        short_term: EmotionalState,
    ) -> EmotionalState:
        """
        用短期情绪更新长期心情。

        长期心情变化缓慢，每轮交互仅受短期情绪的小幅影响。

        Args:
            long_term: 当前长期心情
            short_term: 当前短期情绪

        Returns:
            更新后的长期心情
        """
        # 加权平均：长期保持95%自身，吸收5%短期影响
        new_long = long_term.clone()
        w = self.long_term_weight
        new_long.pleasure = long_term.pleasure * (1 - w) + short_term.pleasure * w
        new_long.arousal = long_term.arousal * (1 - w) + short_term.arousal * w
        new_long.dominance = (
            long_term.dominance * (1 - w) + short_term.dominance * w
        )
        new_long.mood = self.map_to_mood(new_long.pleasure, new_long.arousal)

        return new_long

    # ----------------------------------------------------------
    # Ollama情感提取
    # ----------------------------------------------------------

    async def extract_emotional_stimulus(
        self,
        message_content: str,
    ) -> Tuple[float, float, float]:
        """
        调用Ollama LLM从用户消息中提取情感刺激向量。

        使用小模型(Qwen3:4b)以降低延迟。

        Args:
            message_content: 用户消息内容

        Returns:
            (delta_p, delta_a, delta_d) 情感变化向量，范围约 -1 ~ 1
        """
        prompt = f"""你是一个情感分析专家。请分析以下用户消息的情感倾向，并返回PAD三维情感变化向量。

PAD模型说明：
- P (Pleasure 愉悦度): 正值表示积极/高兴，负值表示消极/悲伤
- A (Arousal 唤醒度): 正值表示兴奋/激动，负值表示平静/疲惫
- D (Dominance 支配度): 正值表示自信/掌控，负值表示顺从/无力

用户消息：
"{message_content}"

请只返回一个JSON对象，格式如下，不要包含其他内容：
{{"delta_p": 0.0, "delta_a": 0.0, "delta_d": 0.0}}

数值范围建议在 -0.3 到 0.3 之间，0.1为显著变化，0.3为极端变化。"""

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(
                    f"{self.ollama_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "user", "content": prompt}
                        ],
                        "stream": False,
                        "options": {
                            "temperature": 0.1,  # 低温度确保稳定输出
                            "num_predict": 100,   # 限制输出长度
                        },
                    },
                )
                response.raise_for_status()
                data = response.json()

                # 从LLM响应中提取content
                content = data.get("message", {}).get("content", "")
                logger.debug(f"Ollama情感提取原始响应: {content}")

                # 解析JSON
                delta_p, delta_a, delta_d = self._parse_emotion_response(content)

                return delta_p, delta_a, delta_d

        except httpx.TimeoutException:
            logger.warning("Ollama情感提取超时，使用默认值")
            return 0.0, 0.0, 0.0
        except Exception as e:
            logger.error(f"Ollama情感提取失败: {e}")
            return 0.0, 0.0, 0.0

    def _parse_emotion_response(self, content: str) -> Tuple[float, float, float]:
        """
        从LLM响应中解析情感向量。

        Args:
            content: LLM返回的文本

        Returns:
            (delta_p, delta_a, delta_d)
        """
        # 尝试多种JSON提取方式
        # 方式1: 直接解析
        try:
            data = json.loads(content)
            return (
                float(data.get("delta_p", 0)),
                float(data.get("delta_a", 0)),
                float(data.get("delta_d", 0)),
            )
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        # 方式2: 从文本中提取JSON块
        json_match = re.search(r'\{[^{}]*"delta_p"[^{}]*\}', content, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                return (
                    float(data.get("delta_p", 0)),
                    float(data.get("delta_a", 0)),
                    float(data.get("delta_d", 0)),
                )
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

        # 方式3: 正则提取数值
        p_match = re.search(r'"delta_p"\s*:\s*(-?[\d.]+)', content)
        a_match = re.search(r'"delta_a"\s*:\s*(-?[\d.]+)', content)
        d_match = re.search(r'"delta_d"\s*:\s*(-?[\d.]+)', content)

        delta_p = float(p_match.group(1)) if p_match else 0.0
        delta_a = float(a_match.group(1)) if a_match else 0.0
        delta_d = float(d_match.group(1)) if d_match else 0.0

        return delta_p, delta_a, delta_d

    # ----------------------------------------------------------
    # 完整处理流程
    # ----------------------------------------------------------

    async def process_message(
        self,
        user_id: str,
        message_content: str,
        hours_since_last: float = 0.0,
    ) -> EmotionalState:
        """
        处理用户消息的完整流程：
        1. 获取或创建用户状态
        2. 时间衰减
        3. 提取情感刺激
        4. 更新短期情绪
        5. 惯性平滑
        6. 更新信任度
        7. 更新长期心情

        Args:
            user_id: 用户ID
            message_content: 用户消息内容
            hours_since_last: 距离上次交互的小时数

        Returns:
            更新后的短期情绪状态
        """
        short_term, long_term = self.get_or_create_states(user_id)

        # 步骤1: 时间衰减（如果有时间间隔）
        if hours_since_last > 0:
            short_term = self.decay_emotion(
                short_term, hours_since_last, self.short_term_decay_rate
            )
            long_term = self.decay_emotion(
                long_term, hours_since_last, self.long_term_decay_rate
            )

        # 步骤2: 提取情感刺激
        delta_p, delta_a, delta_d = await self.extract_emotional_stimulus(
            message_content
        )

        # 步骤3: 判断情感正负（用于信任度更新）
        is_positive = delta_p > 0

        # 步骤4: 更新短期情绪
        target_short = self.update_with_stimulus(
            short_term, delta_p, delta_a, delta_d
        )

        # 步骤5: EMA惯性平滑
        smoothed_short = self.apply_inertia(
            short_term, target_short, self.inertia
        )

        # 步骤6: 更新信任度
        smoothed_short.trust = self.update_trust(
            smoothed_short.trust, is_positive
        )

        # 步骤7: 更新长期心情
        new_long = self.update_long_term(long_term, smoothed_short)

        # 保存状态
        self._states[user_id] = (smoothed_short, new_long)

        logger.info(
            f"用户 {user_id} 情绪更新: P={smoothed_short.pleasure:.3f} "
            f"A={smoothed_short.arousal:.3f} D={smoothed_short.dominance:.3f} "
            f"mood={smoothed_short.mood} trust={smoothed_short.trust:.3f} "
            f"stimulus=({delta_p:.3f}, {delta_a:.3f}, {delta_d:.3f})"
        )

        return smoothed_short

    def get_long_term_state(self, user_id: str) -> EmotionalState:
        """获取用户长期心情状态"""
        _, long_term = self.get_or_create_states(user_id)
        return long_term

    # ----------------------------------------------------------
    # 工具方法
    # ----------------------------------------------------------

    @staticmethod
    def _clamp(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
        """将值限制在指定范围内"""
        return max(min_val, min(max_val, value))


# ============================================================
# 全局引擎实例
# ============================================================

_engine: Optional[PADEngine] = None


def get_engine() -> PADEngine:
    """获取全局PADEngine单例"""
    global _engine
    if _engine is None:
        _engine = PADEngine()
    return _engine


def init_engine(ollama_url: Optional[str] = None, model: str = "qwen3:4b"):
    """初始化全局PADEngine"""
    global _engine
    _engine = PADEngine(ollama_url=ollama_url, model=model)
    logger.info(f"PADEngine 初始化完成: ollama={_engine.ollama_url}, model={model}")
