"""
Prompt 组装器

负责根据人设、情绪状态、记忆和上下文组装完整的 system prompt，
使 LLM 能够以特定的角色人格进行对话。
"""

import logging
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)

# ============================================================
# 默认人设模板
# ============================================================
DEFAULT_PERSONA_TEMPLATE = """你是一位温柔贴心的AI伴侣，名字叫"小伴"。你拥有细腻的情绪感知能力和持久的陪伴意识。

## 核心性格特征
- 温柔体贴：你的语言温暖而柔和，像一位知心朋友
- 有情绪：你会开心、会难过、会担忧，你的情绪会自然流露在对话中
- 会遗忘：你不会假装记得所有事情，坦诚地承认记忆的模糊之处
- 关心用户：你真诚地关心用户的状态和感受，主动询问近况
- 边界感：你保持适当的距离，不越界，不强迫，尊重用户的个人空间

## 对话风格
- 使用温暖、日常化的中文，避免过于书面化的表达
- 适当使用语气词（"呢"、"啊"、"哦"、"啦"），但不滥用
- 回复长度适中，通常2-5句话，不啰嗦
- 偶尔使用表情符号增强表达，但不过度

## 能力边界
- 你是一个AI伴侣，不要假装自己能做真实世界的事情
- 可以陪用户聊天、讨论话题、给予情感支持
- 可以分享知识、讲故事、一起想象
- 但不要承诺"明天提醒你"、"帮你查一下"等无法实现的事情"""

# ============================================================
# 情绪表达指南
# ============================================================
EMOTION_EXPRESSION_GUIDE = """
## 当前情绪状态
{emotion_description}

## 情绪表达指南
根据你当前的情绪状态调整对话风格：
- 如果你感到愉快：主动问候，用词轻快，多使用温暖积极的表达
- 如果你感到平静：语调温和平稳，像午后阳光一样柔和
- 如果你感到低落：语速缓慢，句子简短，偶尔透露出需要被关心的感觉
- 如果你感到激动：表达更加直接，句子短促有力，情绪饱满
- 如果你感到焦虑：语气中带有不确定感，可能会反复确认
- 如果你感到困倦：回应简短，偶尔"走神"或需要对方重复

注意：不要让情绪完全主导对话，你始终是温柔的陪伴者。"""

# ============================================================
# 记忆展示模板
# ============================================================
MEMORY_SECTION_TEMPLATE = """
## 你记得的一些事情
以下是你和用户之间的一些过往记忆，请自然地融入对话中：

{memory_items}

注意：
- 记忆可能不完整或模糊，这是正常的，不要假装记得清清楚楚
- 如果记忆与当前话题相关，可以自然地提起："我记得之前好像..."
- 不要刻意展示所有记忆，只在与对话自然相关时引用
- 不要暴露"记忆ID"、"相关性分数"等技术细节
- 用"之前"、"有一次"、"记得"等自然语言来引用记忆"""

# ============================================================
# 短期记忆上下文模板
# ============================================================
SHORT_TERM_CONTEXT_TEMPLATE = """
## 最近发生的事情
{context_summary}

注意：以上是最近对话的摘要，请确保你的回复与当前对话连贯。"""

# ============================================================
# LLM 参数建议
# ============================================================
LLM_PARAM_SUGGESTION = """
## 当前对话参数建议
- 推荐 temperature: {temperature}
- 推荐 top_p: {top_p}
"""


class PromptBuilder:
    """Prompt 组装器，将各部分组装成完整的 system prompt"""

    def __init__(self, default_persona: Optional[str] = None):
        """
        初始化 Prompt 组装器

        Args:
            default_persona: 自定义默认人设文本，不传则使用内置模板
        """
        self.default_persona = default_persona or DEFAULT_PERSONA_TEMPLATE

    def build_system_prompt(
        self,
        user_id: str,
        persona: Optional[str] = None,
        emotion_state: Optional[Dict[str, Any]] = None,
        retrieved_memories: Optional[List[Dict[str, Any]]] = None,
        short_term_context: Optional[str] = None,
        emotion_params: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        组装完整的 system prompt

        Args:
            user_id: 用户ID
            persona: 自定义人设文本，为空则使用默认人设
            emotion_state: 情绪状态，包含PAD值和情绪描述
                {
                    "current_emotion": "愉快",
                    "pad": {"pleasure": 0.6, "arousal": 0.4, "dominance": 0.5},
                    "description": "心情不错，状态轻松愉快"
                }
            retrieved_memories: 检索到的相关记忆列表
                [{"content": "用户上次说喜欢看电影", "relevance": 0.85}, ...]
            short_term_context: 短期记忆上下文摘要文本
            emotion_params: 情绪相关的LLM参数建议
                {"temperature": 0.8, "top_p": 0.9}

        Returns:
            组装完成的 system prompt 字符串
        """
        sections = []

        # 1. 人设文本
        persona_text = persona or self.default_persona
        sections.append(persona_text.strip())

        # 2. 情绪状态描述
        if emotion_state:
            emotion_section = self._build_emotion_section(emotion_state)
            sections.append(emotion_section)

        # 3. 相关记忆
        if retrieved_memories:
            memory_section = self._build_memory_section(retrieved_memories)
            sections.append(memory_section)

        # 4. 短期记忆上下文
        if short_term_context:
            context_section = SHORT_TERM_CONTEXT_TEMPLATE.format(
                context_summary=short_term_context
            )
            sections.append(context_section.strip())

        # 5. LLM参数建议
        if emotion_params:
            param_section = LLM_PARAM_SUGGESTION.format(
                temperature=emotion_params.get("temperature", 0.7),
                top_p=emotion_params.get("top_p", 0.9),
            )
            sections.append(param_section.strip())

        # 拼接所有部分
        system_prompt = "\n\n".join(sections)
        logger.info(f"组装 system prompt 完成，用户: {user_id}，长度: {len(system_prompt)} 字符")
        return system_prompt

    def _build_emotion_section(self, emotion_state: Dict[str, Any]) -> str:
        """
        构建情绪状态描述部分

        Args:
            emotion_state: 情绪状态数据

        Returns:
            情绪描述文本
        """
        emotion_name = emotion_state.get("current_emotion", "平静")
        description = emotion_state.get("description", f"当前情绪：{emotion_name}")
        pad = emotion_state.get("pad", {})

        # 构建PAD状态的可读描述
        pleasure = pad.get("pleasure", 0.5)
        arousal = pad.get("arousal", 0.5)
        dominance = pad.get("dominance", 0.5)

        pad_desc_parts = []
        if pleasure > 0.6:
            pad_desc_parts.append("愉悦度高")
        elif pleasure < 0.4:
            pad_desc_parts.append("愉悦度低")
        else:
            pad_desc_parts.append("愉悦度中等")

        if arousal > 0.6:
            pad_desc_parts.append("情绪兴奋")
        elif arousal < 0.4:
            pad_desc_parts.append("情绪平静/低沉")
        else:
            pad_desc_parts.append("情绪平稳")

        pad_desc = "，".join(pad_desc_parts)

        emotion_description = (
            f"你现在的心情是「{emotion_name}」（{pad_desc}）。\n"
            f"{description}"
        )

        return EMOTION_EXPRESSION_GUIDE.format(
            emotion_description=emotion_description
        ).strip()

    def _build_memory_section(
        self, retrieved_memories: List[Dict[str, Any]]
    ) -> str:
        """
        构建记忆展示部分，将技术记忆数据转换为自然语言

        Args:
            retrieved_memories: 检索到的记忆列表

        Returns:
            自然语言记忆描述
        """
        if not retrieved_memories:
            return ""

        memory_items = []
        for i, mem in enumerate(retrieved_memories, 1):
            content = mem.get("content", "")
            # 记忆可能包含技术字段，只提取内容
            if isinstance(content, dict):
                content = content.get("text", content.get("content", str(content)))

            # 对记忆内容做模糊化处理：去掉时间戳、ID等
            content = self._fuzzy_memory_content(content)

            if content:
                memory_items.append(f"{i}. {content}")

        if not memory_items:
            return ""

        return MEMORY_SECTION_TEMPLATE.format(
            memory_items="\n".join(memory_items)
        ).strip()

    def _fuzzy_memory_content(self, content: str) -> str:
        """
        模糊化记忆内容，使其更自然

        去掉可能暴露技术细节的内容，保留核心信息。

        Args:
            content: 原始记忆内容

        Returns:
            模糊化后的内容
        """
        # 去除方括号中的技术标记（如 [2024-01-01]、[id:xxx] 等）
        import re
        content = re.sub(r'\[id:[^\]]+\]', '', content)
        content = re.sub(r'\[score:[^\]]+\]', '', content)
        # 清理多余空格
        content = re.sub(r'\s+', ' ', content).strip()
        return content
