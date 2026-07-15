"""
情绪历史追踪 — SQLite持久化存储

记录用户的情绪变化事件，支持历史查询和趋势分析。
"""

import asyncio
import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import aiosqlite

from pad_engine import EmotionalState

logger = logging.getLogger(__name__)

# 数据库路径配置
DB_DIR = os.environ.get("SQLITE_DIR", "/data/sqlite")
DB_PATH = os.path.join(DB_DIR, "emotion_history.db")


# ============================================================
# EmotionHistory — 情绪历史管理
# ============================================================

class EmotionHistory:
    """
    情绪历史追踪器

    使用SQLite存储情绪变化事件，支持：
    - 记录每次情绪变化
    - 查询最近N小时的历史
    - 情绪趋势分析
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._initialized = False

    async def initialize(self):
        """初始化数据库和表"""
        if self._initialized:
            return

        # 确保目录存在
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS emotion_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    pleasure REAL NOT NULL,
                    arousal REAL NOT NULL,
                    dominance REAL NOT NULL,
                    mood TEXT NOT NULL,
                    trust REAL NOT NULL,
                    stability REAL NOT NULL,
                    timestamp REAL NOT NULL,
                    trigger_summary TEXT DEFAULT '',
                    is_long_term INTEGER DEFAULT 0
                )
            """)
            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_user_timestamp
                ON emotion_history(user_id, timestamp DESC)
            """)
            await db.commit()

        self._initialized = True
        logger.info(f"情绪历史数据库初始化完成: {self.db_path}")

    async def record(
        self,
        user_id: str,
        state: EmotionalState,
        trigger_summary: str = "",
        is_long_term: bool = False,
    ):
        """
        记录一次情绪变化事件。

        Args:
            user_id: 用户ID
            state: 情绪状态
            trigger_summary: 触发事件简述（如用户消息摘要）
            is_long_term: 是否为长期心情记录
        """
        await self.initialize()

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO emotion_history
                    (user_id, pleasure, arousal, dominance, mood, trust, stability, timestamp, trigger_summary, is_long_term)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    state.pleasure,
                    state.arousal,
                    state.dominance,
                    state.mood,
                    state.trust,
                    state.stability,
                    datetime.utcnow().timestamp(),
                    trigger_summary,
                    1 if is_long_term else 0,
                ),
            )
            await db.commit()

        logger.debug(
            f"记录情绪历史: user={user_id} mood={state.mood} "
            f"P=({state.pleasure:.3f},{state.arousal:.3f},{state.dominance:.3f})"
        )

    async def get_history(
        self,
        user_id: str,
        hours: int = 24,
        include_long_term: bool = False,
    ) -> list[dict]:
        """
        获取最近N小时的情绪变化历史。

        Args:
            user_id: 用户ID
            hours: 查询最近多少小时的数据
            include_long_term: 是否包含长期心情记录

        Returns:
            情绪历史记录列表，按时间倒序
        """
        await self.initialize()

        cutoff = (datetime.utcnow() - timedelta(hours=hours)).timestamp()

        async with aiosqlite.connect(self.db_path) as db:
            query = """
                SELECT id, user_id, pleasure, arousal, dominance, mood, trust,
                       stability, timestamp, trigger_summary, is_long_term
                FROM emotion_history
                WHERE user_id = ? AND timestamp >= ?
            """
            if not include_long_term:
                query += " AND is_long_term = 0"

            query += " ORDER BY timestamp DESC"

            cursor = await db.execute(query, (user_id, cutoff))
            rows = await cursor.fetchall()

            records = []
            for row in rows:
                ts = datetime.utcfromtimestamp(row[8])
                records.append({
                    "id": row[0],
                    "user_id": row[1],
                    "pleasure": round(row[2], 4),
                    "arousal": round(row[3], 4),
                    "dominance": round(row[4], 4),
                    "mood": row[5],
                    "trust": round(row[6], 4),
                    "stability": round(row[7], 4),
                    "timestamp": ts.isoformat(),
                    "trigger_summary": row[9],
                    "is_long_term": bool(row[10]),
                })

            return records

    async def get_trend(
        self,
        user_id: str,
        hours: int = 6,
    ) -> dict:
        """
        获取情绪趋势分析。

        Args:
            user_id: 用户ID
            hours: 分析最近多少小时的数据

        Returns:
            趋势分析结果，包含各维度的方向和幅度
        """
        records = await self.get_history(user_id, hours=hours)

        if len(records) < 2:
            return {
                "trend": "stable",
                "direction": "无足够数据",
                "pleasure_trend": 0,
                "arousal_trend": 0,
                "dominance_trend": 0,
                "sample_count": len(records),
            }

        # 按时间正序排列
        records.reverse()

        # 计算线性趋势（简单线性回归）
        n = len(records)
        x_mean = (n - 1) / 2
        x_values = list(range(n))

        def calc_slope(values):
            y_mean = sum(values) / n
            numerator = sum(
                (x - x_mean) * (y - y_mean) for x, y in zip(x_values, values)
            )
            denominator = sum((x - x_mean) ** 2 for x in x_values)
            return numerator / denominator if denominator != 0 else 0

        pleasure_values = [r["pleasure"] for r in records]
        arousal_values = [r["arousal"] for r in records]
        dominance_values = [r["dominance"] for r in records]

        p_slope = calc_slope(pleasure_values)
        a_slope = calc_slope(arousal_values)
        d_slope = calc_slope(dominance_values)

        # 综合趋势判断
        # 主要看愉悦度趋势
        threshold = 0.01  # 斜率阈值
        if p_slope > threshold:
            trend = "rising"    # 情绪上升
        elif p_slope < -threshold:
            trend = "falling"   # 情绪下降
        else:
            trend = "stable"    # 情绪稳定

        # 趋势描述
        if trend == "rising":
            direction = "情绪正在向好发展"
        elif trend == "falling":
            direction = "情绪有下降趋势，需要关注"
        else:
            direction = "情绪保持稳定"

        # 情绪波动分析
        mood_changes = 0
        prev_mood = records[0]["mood"]
        for r in records[1:]:
            if r["mood"] != prev_mood:
                mood_changes += 1
                prev_mood = r["mood"]

        return {
            "trend": trend,
            "direction": direction,
            "pleasure_trend": round(p_slope, 6),
            "arousal_trend": round(a_slope, 6),
            "dominance_trend": round(d_slope, 6),
            "mood_changes": mood_changes,
            "sample_count": n,
            "time_range_hours": hours,
        }

    async def cleanup_old_records(self, days: int = 30):
        """
        清理超过指定天数的旧记录。

        Args:
            days: 保留最近多少天的记录
        """
        await self.initialize()

        cutoff = (datetime.utcnow() - timedelta(days=days)).timestamp()

        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "DELETE FROM emotion_history WHERE timestamp < ?", (cutoff,)
            )
            deleted = cursor.rowcount
            await db.commit()

        if deleted > 0:
            logger.info(f"清理了 {deleted} 条过期情绪历史记录（超过{days}天）")


# ============================================================
# 全局历史管理器实例
# ============================================================

_history: Optional[EmotionHistory] = None


def get_history() -> EmotionHistory:
    """获取全局EmotionHistory单例"""
    global _history
    if _history is None:
        _history = EmotionHistory()
    return _history
