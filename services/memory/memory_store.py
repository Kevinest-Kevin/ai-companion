"""
记忆存储层 - ChromaDB向量存储 + SQLite结构化存储
"""

import os
import json
import uuid
import sqlite3
import logging
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
from contextlib import contextmanager

import chromadb
from chromadb.config import Settings as ChromaSettings
import httpx

logger = logging.getLogger(__name__)

# ============================================================
# 配置
# ============================================================

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434")
EMBED_MODEL = "nomic-embed-text"
CHROMA_DATA_DIR = os.getenv("CHROMA_DATA_DIR", "/data/chroma")
SQLITE_DATA_DIR = os.getenv("SQLITE_DATA_DIR", "/data/sqlite")

# 短期记忆最大保留轮数
SHORT_TERM_MAX_ROUNDS = 20
# 超出后压缩为摘要的轮数
COMPRESS_BATCH_SIZE = 5


class MemoryStore:
    """记忆存储管理器，封装ChromaDB向量存储和SQLite结构化存储"""

    def __init__(self):
        """初始化存储层，创建ChromaDB客户端和SQLite数据库"""
        # 确保数据目录存在
        os.makedirs(CHROMA_DATA_DIR, exist_ok=True)
        os.makedirs(SQLITE_DATA_DIR, exist_ok=True)

        # 初始化ChromaDB持久化客户端
        self._chroma_client = chromadb.PersistentClient(
            path=CHROMA_DATA_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # 获取或创建memories collection
        self._collection = self._chroma_client.get_or_create_collection(
            name="memories",
            metadata={"hnsw:space": "cosine"},
        )

        # 初始化SQLite数据库
        self._sqlite_path = os.path.join(SQLITE_DATA_DIR, "memory.db")
        self._init_sqlite()

        # HTTP客户端，用于调用Ollama API
        self._http_client = httpx.Client(timeout=30.0)

        logger.info("MemoryStore初始化完成")

    def _init_sqlite(self):
        """创建SQLite表结构"""
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()

            # 主记忆表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    summary TEXT DEFAULT '',
                    memory_type TEXT NOT NULL DEFAULT 'fact',
                    category TEXT DEFAULT 'general',
                    importance REAL DEFAULT 0.5,
                    emotional_valence REAL DEFAULT 0.0,
                    emotional_intensity REAL DEFAULT 0.0,
                    strength REAL DEFAULT 1.0,
                    access_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_accessed TEXT,
                    blur_level INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'active',
                    source_session TEXT DEFAULT ''
                )
            """)

            # 语义记忆表（用户画像）
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS semantic_memory (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    entity TEXT NOT NULL,
                    attribute TEXT NOT NULL,
                    value TEXT NOT NULL,
                    confidence REAL DEFAULT 0.5,
                    valid_from TEXT NOT NULL,
                    valid_until TEXT,
                    created_at TEXT NOT NULL
                )
            """)

            # 短期记忆表（对话轮次）
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS short_term_memory (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL
                )
            """)

            # 创建索引
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_user_id
                ON memories(user_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_type
                ON memories(memory_type)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_status
                ON memories(status)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_semantic_user_id
                ON semantic_memory(user_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_short_term_user_session
                ON short_term_memory(user_id, session_id)
            """)

            conn.commit()

        logger.info("SQLite表结构初始化完成")

    @contextmanager
    def _get_sqlite_conn(self):
        """获取SQLite数据库连接（上下文管理器）"""
        conn = sqlite3.connect(self._sqlite_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    # ============================================================
    # 嵌入向量生成
    # ============================================================

    def _generate_embedding(self, text: str) -> List[float]:
        """
        通过Ollama API生成文本的嵌入向量

        Args:
            text: 待向量化的文本

        Returns:
            嵌入向量列表
        """
        try:
            response = self._http_client.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": EMBED_MODEL, "prompt": text},
            )
            response.raise_for_status()
            data = response.json()
            return data["embedding"]
        except Exception as e:
            logger.error(f"生成嵌入向量失败: {e}")
            raise

    # ============================================================
    # 记忆写入
    # ============================================================

    def write_memory(
        self,
        user_id: str,
        content: str,
        importance: float = 0.5,
        emotional_valence: float = 0.0,
        emotional_intensity: float = 0.0,
        category: str = "general",
        memory_type: str = "fact",
        source_session: str = "",
    ) -> Dict[str, Any]:
        """
        写入一条新记忆

        Args:
            user_id: 用户ID
            content: 记忆内容
            importance: 重要性评分 (0-1)
            emotional_valence: 情感效价 (-1 到 1, 负=负面, 正=正面)
            emotional_intensity: 情感强度 (0-1)
            category: 记忆分类
            memory_type: 记忆类型 (fact/strategy/assumption/failure)
            source_session: 来源会话ID

        Returns:
            创建的记忆信息
        """
        memory_id = str(uuid.uuid4())
        now = datetime.now().isoformat()

        # 生成嵌入向量
        embedding = self._generate_embedding(content)

        # 参数裁剪
        importance = max(0.0, min(1.0, importance))
        emotional_intensity = max(0.0, min(1.0, emotional_intensity))
        emotional_valence = max(-1.0, min(1.0, emotional_valence))

        # 写入SQLite
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO memories
                    (id, user_id, content, memory_type, category,
                     importance, emotional_valence, emotional_intensity,
                     strength, access_count, created_at, status, source_session)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    user_id,
                    content,
                    memory_type,
                    category,
                    importance,
                    emotional_valence,
                    emotional_intensity,
                    1.0,  # 初始strength
                    0,     # access_count
                    now,
                    "active",
                    source_session,
                ),
            )
            conn.commit()

        # 写入ChromaDB
        self._collection.add(
            ids=[memory_id],
            embeddings=[embedding],
            metadatas=[
                {
                    "user_id": user_id,
                    "memory_type": memory_type,
                    "category": category,
                    "importance": importance,
                }
            ],
            documents=[content],
        )

        logger.info(f"记忆写入成功: {memory_id}, user={user_id}, type={memory_type}")

        return {
            "memory_id": memory_id,
            "user_id": user_id,
            "content": content,
            "memory_type": memory_type,
            "category": category,
            "importance": importance,
            "emotional_valence": emotional_valence,
            "emotional_intensity": emotional_intensity,
            "strength": 1.0,
            "created_at": now,
        }

    # ============================================================
    # 记忆查询
    # ============================================================

    def get_memory_by_id(self, memory_id: str) -> Optional[Dict[str, Any]]:
        """根据ID获取单条记忆"""
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM memories WHERE id = ?", (memory_id,))
            row = cursor.fetchone()
            if row:
                return dict(row)
        return None

    def get_memories_by_user(
        self,
        user_id: str,
        memory_types: Optional[List[str]] = None,
        status: str = "active",
    ) -> List[Dict[str, Any]]:
        """获取用户的所有记忆"""
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            if memory_types:
                placeholders = ",".join(["?"] * len(memory_types))
                cursor.execute(
                    f"SELECT * FROM memories WHERE user_id = ? AND status = ? "
                    f"AND memory_type IN ({placeholders}) ORDER BY created_at DESC",
                    [user_id, status] + memory_types,
                )
            else:
                cursor.execute(
                    "SELECT * FROM memories WHERE user_id = ? AND status = ? "
                    "ORDER BY created_at DESC",
                    (user_id, status),
                )
            return [dict(row) for row in cursor.fetchall()]

    def delete_memory(self, memory_id: str) -> bool:
        """删除指定记忆（标记为deleted）"""
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE memories SET status = 'deleted' WHERE id = ?",
                (memory_id,),
            )
            conn.commit()
            if cursor.rowcount > 0:
                # 同时从ChromaDB中删除
                try:
                    self._collection.delete(ids=[memory_id])
                except Exception:
                    pass  # ChromaDB中可能不存在
                logger.info(f"记忆已删除: {memory_id}")
                return True
        return False

    def update_memory_strength(self, memory_id: str, strength: float) -> bool:
        """更新记忆strength值"""
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE memories SET strength = ? WHERE id = ?",
                (strength, memory_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def update_memory_blur_level(self, memory_id: str, blur_level: int) -> bool:
        """更新记忆模糊等级"""
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE memories SET blur_level = ? WHERE id = ?",
                (blur_level, memory_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def update_memory_summary(self, memory_id: str, summary: str) -> bool:
        """更新记忆摘要"""
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE memories SET summary = ? WHERE id = ?",
                (summary, memory_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def increment_access_count(self, memory_id: str) -> bool:
        """增加记忆访问次数并更新最后访问时间"""
        now = datetime.now().isoformat()
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE memories SET access_count = access_count + 1, "
                "last_accessed = ? WHERE id = ?",
                (now, memory_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    # ============================================================
    # 向量搜索
    # ============================================================

    def vector_search(
        self,
        query: str,
        user_id: str,
        top_k: int = 20,
        memory_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        在ChromaDB中进行向量相似度搜索

        Args:
            query: 查询文本
            user_id: 用户ID
            top_k: 返回结果数量
            memory_types: 记忆类型过滤

        Returns:
            搜索结果列表，包含id, distance, metadata, document
        """
        query_embedding = self._generate_embedding(query)

        # 构建过滤条件
        where_filter = {"user_id": user_id}
        if memory_types and len(memory_types) == 1:
            where_filter["memory_type"] = memory_types[0]
        elif memory_types and len(memory_types) > 1:
            # ChromaDB支持$or过滤
            where_filter = {
                "$and": [
                    {"user_id": user_id},
                    {"$or": [{"memory_type": t} for t in memory_types]},
                ]
            }

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count()),
            where=where_filter,
            include=["distances", "metadatas", "documents"],
        )

        # 格式化返回结果
        formatted = []
        if results["ids"] and results["ids"][0]:
            for i, mem_id in enumerate(results["ids"][0]):
                formatted.append({
                    "id": mem_id,
                    "distance": results["distances"][0][i] if results["distances"] else 0,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "document": results["documents"][0][i] if results["documents"] else "",
                })

        return formatted

    # ============================================================
    # 语义记忆（用户画像）
    # ============================================================

    def write_semantic_memory(
        self,
        user_id: str,
        entity: str,
        attribute: str,
        value: str,
        confidence: float = 0.5,
    ) -> Dict[str, Any]:
        """写入语义记忆（用户画像属性）"""
        sem_id = str(uuid.uuid4())
        now = datetime.now().isoformat()

        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            # 检查是否已有相同属性
            cursor.execute(
                "SELECT id, confidence FROM semantic_memory "
                "WHERE user_id = ? AND entity = ? AND attribute = ? "
                "AND (valid_until IS NULL OR valid_until > ?)",
                (user_id, entity, attribute, now),
            )
            existing = cursor.fetchone()

            if existing:
                # 如果新值置信度更高则更新
                if confidence > existing["confidence"]:
                    cursor.execute(
                        "UPDATE semantic_memory SET value = ?, confidence = ?, "
                        "created_at = ? WHERE id = ?",
                        (value, confidence, now, existing["id"]),
                    )
                conn.commit()
                return {
                    "id": existing["id"],
                    "user_id": user_id,
                    "entity": entity,
                    "attribute": attribute,
                    "value": value,
                    "confidence": confidence,
                    "updated": True,
                }
            else:
                cursor.execute(
                    """
                    INSERT INTO semantic_memory
                        (id, user_id, entity, attribute, value, confidence,
                         valid_from, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sem_id, user_id, entity, attribute, value, confidence, now, now),
                )
                conn.commit()
                return {
                    "id": sem_id,
                    "user_id": user_id,
                    "entity": entity,
                    "attribute": attribute,
                    "value": value,
                    "confidence": confidence,
                    "updated": False,
                }

    def get_semantic_memories(self, user_id: str) -> List[Dict[str, Any]]:
        """获取用户的所有语义记忆（用户画像）"""
        now = datetime.now().isoformat()
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM semantic_memory WHERE user_id = ? "
                "AND (valid_until IS NULL OR valid_until > ?) "
                "ORDER BY entity, attribute",
                (user_id, now),
            )
            return [dict(row) for row in cursor.fetchall()]

    # ============================================================
    # 短期记忆（对话轮次）
    # ============================================================

    def write_short_term(
        self, user_id: str, session_id: str, content: str, role: str = "user"
    ) -> Dict[str, Any]:
        """写入短期记忆（对话轮次），超出限制时触发压缩"""
        stm_id = str(uuid.uuid4())
        now = datetime.now().isoformat()

        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO short_term_memory
                    (id, user_id, session_id, content, role, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (stm_id, user_id, session_id, content, role, now),
            )
            conn.commit()

        # 检查是否需要压缩
        self._maybe_compress_short_term(user_id, session_id)

        return {
            "id": stm_id,
            "user_id": user_id,
            "session_id": session_id,
            "content": content,
            "role": role,
            "created_at": now,
        }

    def get_short_term_context(self, user_id: str) -> List[Dict[str, Any]]:
        """
        获取短期记忆上下文（最近N轮对话，N=SHORT_TERM_MAX_ROUNDS）
        返回经过压缩处理后的对话摘要列表
        """
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM short_term_memory WHERE user_id = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (user_id, SHORT_TERM_MAX_ROUNDS * 2),  # user+assistant各算一轮
            )
            rows = cursor.fetchall()

        # 反转顺序，最早的在前面
        rows = list(reversed(rows))

        # 识别摘要标记，构建上下文
        context = []
        for row in rows:
            item = dict(row)
            # 如果是摘要，标记类型
            if item["role"] == "summary":
                context.append({
                    "role": "summary",
                    "content": item["content"],
                    "created_at": item["created_at"],
                })
            else:
                context.append({
                    "role": item["role"],
                    "content": item["content"],
                    "created_at": item["created_at"],
                })

        return context

    def _maybe_compress_short_term(self, user_id: str, session_id: str):
        """
        检查短期记忆数量，超出阈值时触发摘要压缩
        将最老的COMPRESS_BATCH_SIZE轮对话压缩为一条摘要
        """
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(*) as cnt FROM short_term_memory "
                "WHERE user_id = ? AND role != 'summary'",
                (user_id,),
            )
            count = cursor.fetchone()["cnt"]

            if count > SHORT_TERM_MAX_ROUNDS:
                # 获取最老的几轮对话
                cursor.execute(
                    "SELECT * FROM short_term_memory WHERE user_id = ? "
                    "AND role IN ('user', 'assistant') "
                    "ORDER BY created_at ASC LIMIT ?",
                    (user_id, COMPRESS_BATCH_SIZE),
                )
                old_rows = cursor.fetchall()

                if old_rows:
                    # 生成摘要
                    conversation = "\n".join(
                        [f"{r['role']}: {r['content']}" for r in old_rows]
                    )
                    summary = self._generate_summary_with_llm(conversation)

                    # 删除旧轮次
                    old_ids = [r["id"] for r in old_rows]
                    placeholders = ",".join(["?"] * len(old_ids))
                    cursor.execute(
                        f"DELETE FROM short_term_memory WHERE id IN ({placeholders})",
                        old_ids,
                    )

                    # 插入摘要
                    now = datetime.now().isoformat()
                    summary_id = str(uuid.uuid4())
                    cursor.execute(
                        """
                        INSERT INTO short_term_memory
                            (id, user_id, session_id, content, role, created_at)
                        VALUES (?, ?, ?, ?, 'summary', ?)
                        """,
                        (summary_id, user_id, session_id, summary, now),
                    )

                    conn.commit()
                    logger.info(
                        f"短期记忆压缩: 用户{user_id}, 压缩{len(old_rows)}轮对话为摘要"
                    )

    def _generate_summary_with_llm(self, conversation: str) -> str:
        """
        使用LLM生成对话摘要（通过Ollama API）
        """
        prompt = (
            "请用一句话总结以下对话的核心内容：\n\n"
            f"{conversation}\n\n"
            "摘要："
        )

        try:
            response = self._http_client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": "qwen2.5:latest",
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=60.0,
            )
            response.raise_for_status()
            data = response.json()
            return data.get("response", conversation[:200])
        except Exception as e:
            logger.error(f"生成摘要失败: {e}")
            # 降级方案：取前200字符
            return f"[对话摘要] {conversation[:200]}..."

    # ============================================================
    # 统计
    # ============================================================

    def get_stats(self, user_id: str) -> Dict[str, Any]:
        """获取用户记忆统计信息"""
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()

            # 按类型统计
            cursor.execute(
                "SELECT memory_type, COUNT(*) as cnt FROM memories "
                "WHERE user_id = ? AND status = 'active' GROUP BY memory_type",
                (user_id,),
            )
            type_stats = {row["memory_type"]: row["cnt"] for row in cursor.fetchall()}

            # 按状态统计
            cursor.execute(
                "SELECT status, COUNT(*) as cnt FROM memories "
                "WHERE user_id = ? GROUP BY status",
                (user_id,),
            )
            status_stats = {row["status"]: row["cnt"] for row in cursor.fetchall()}

            # 按模糊等级统计
            cursor.execute(
                "SELECT blur_level, COUNT(*) as cnt FROM memories "
                "WHERE user_id = ? AND status = 'active' GROUP BY blur_level",
                (user_id,),
            )
            blur_stats = {
                f"level_{row['blur_level']}": row["cnt"]
                for row in cursor.fetchall()
            }

            # 平均strength
            cursor.execute(
                "SELECT AVG(strength) as avg_strength FROM memories "
                "WHERE user_id = ? AND status = 'active'",
                (user_id,),
            )
            avg_strength = cursor.fetchone()["avg_strength"] or 0

            # 总记忆数
            cursor.execute(
                "SELECT COUNT(*) as total FROM memories WHERE user_id = ?",
                (user_id,),
            )
            total = cursor.fetchone()["total"]

            # 语义记忆数
            cursor.execute(
                "SELECT COUNT(*) as cnt FROM semantic_memory WHERE user_id = ?",
                (user_id,),
            )
            semantic_count = cursor.fetchone()["cnt"]

            # 短期记忆数
            cursor.execute(
                "SELECT COUNT(*) as cnt FROM short_term_memory WHERE user_id = ?",
                (user_id,),
            )
            short_term_count = cursor.fetchone()["cnt"]

        return {
            "user_id": user_id,
            "total_memories": total,
            "active_memories": status_stats.get("active", 0),
            "deleted_memories": status_stats.get("deleted", 0),
            "by_type": type_stats,
            "by_blur_level": blur_stats,
            "average_strength": round(avg_strength, 4),
            "semantic_memory_count": semantic_count,
            "short_term_memory_count": short_term_count,
        }

    # ============================================================
    # 关键词匹配辅助方法
    # ============================================================

    def keyword_search(
        self,
        user_id: str,
        keywords: List[str],
        memory_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        基于SQLite的关键词匹配搜索
        使用LIKE进行简单关键词匹配
        """
        with self._get_sqlite_conn() as conn:
            cursor = conn.cursor()

            # 构建查询条件
            conditions = ["user_id = ?", "status = 'active'"]
            params = [user_id]

            keyword_conditions = []
            for kw in keywords:
                keyword_conditions.append("content LIKE ?")
                params.append(f"%{kw}%")

            if keyword_conditions:
                conditions.append("(" + " OR ".join(keyword_conditions) + ")")

            if memory_types:
                placeholders = ",".join(["?"] * len(memory_types))
                conditions.append(f"memory_type IN ({placeholders})")
                params.extend(memory_types)

            query = (
                "SELECT * FROM memories WHERE " + " AND ".join(conditions)
            )
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    # ============================================================
    # 资源清理
    # ============================================================

    def close(self):
        """关闭HTTP客户端等资源"""
        self._http_client.close()
        logger.info("MemoryStore资源已释放")
