"""
阅读进度追踪模块
使用SQLite持久化存储阅读进度和笔记
"""

import os
import sqlite3
import logging
from datetime import datetime
from typing import Optional

from dateutil import parser as date_parser

logger = logging.getLogger(__name__)


class ReadingProgress:
    """阅读进度管理器（SQLite存储）"""

    def __init__(self, db_path: str = "/data/sqlite/reading.db"):
        """
        初始化进度管理器
        Args:
            db_path: SQLite数据库文件路径
        """
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        """初始化数据库表"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 阅读进度表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS reading_progress (
                book_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                current_chunk_id INTEGER DEFAULT 0,
                current_chapter TEXT DEFAULT '',
                words_read INTEGER DEFAULT 0,
                total_words INTEGER DEFAULT 0,
                progress_percent REAL DEFAULT 0.0,
                last_read_time TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (book_id, user_id)
            )
        """)

        # 阅读笔记表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS reading_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                book_id TEXT NOT NULL,
                chunk_id INTEGER NOT NULL,
                chapter TEXT DEFAULT '',
                content TEXT NOT NULL,
                author TEXT DEFAULT 'user',
                emotion_tag TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        conn.close()
        logger.info("数据库初始化完成: %s", self.db_path)

    def _get_conn(self) -> sqlite3.Connection:
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_progress(self, book_id: str, user_id: str, total_words: int):
        """初始化书籍阅读进度"""
        conn = self._get_conn()
        cursor = conn.cursor()
        now = datetime.now().isoformat()
        cursor.execute("""
            INSERT OR IGNORE INTO reading_progress
                (book_id, user_id, current_chunk_id, current_chapter,
                 words_read, total_words, progress_percent, last_read_time)
            VALUES (?, ?, 0, '', 0, ?, 0.0, ?)
        """, (book_id, user_id, total_words, now))
        conn.commit()
        conn.close()

    def update_total_words(self, book_id: str, user_id: str, total_words: int):
        """更新书籍总字数"""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE reading_progress SET total_words = ? WHERE book_id = ? AND user_id = ?
        """, (total_words, book_id, user_id))
        conn.commit()
        conn.close()

    def advance(self, book_id: str, user_id: str,
                chunks: list, chunks_to_advance: int = 1) -> dict:
        """
        前进阅读进度
        Args:
            book_id: 书籍ID
            user_id: 用户ID
            chunks: 全书分段列表（用于计算进度信息）
            chunks_to_advance: 前进的段落数
        Returns:
            更新后的进度信息
        """
        conn = self._get_conn()
        cursor = conn.cursor()
        now = datetime.now().isoformat()

        # 获取当前进度
        cursor.execute("""
            SELECT * FROM reading_progress WHERE book_id = ? AND user_id = ?
        """, (book_id, user_id))
        row = cursor.fetchone()

        if not row:
            # 初始化
            total_words = sum(c.get("word_end", 0) - c.get("word_start", 0) for c in chunks)
            cursor.execute("""
                INSERT INTO reading_progress
                    (book_id, user_id, current_chunk_id, current_chapter,
                     words_read, total_words, progress_percent, last_read_time)
                VALUES (?, ?, 0, '', 0, ?, 0.0, ?)
            """, (book_id, user_id, total_words, now))
            conn.commit()
            row = {
                "current_chunk_id": 0,
                "current_chapter": "",
                "words_read": 0,
                "total_words": total_words,
                "progress_percent": 0.0,
            }

        current_chunk_id = dict(row).get("current_chunk_id", 0) if isinstance(row, sqlite3.Row) else row["current_chunk_id"]
        if isinstance(row, sqlite3.Row):
            row = dict(row)

        new_chunk_id = min(current_chunk_id + chunks_to_advance, len(chunks) - 1)
        new_chunk = chunks[new_chunk_id] if new_chunk_id < len(chunks) else None

        if new_chunk:
            new_chapter = new_chunk.get("chapter_title", "")
            # 计算已读字数
            words_read = 0
            for i in range(new_chunk_id + 1):
                if i < len(chunks):
                    words_read += chunks[i].get("word_end", 0) - chunks[i].get("word_start", 0)
            total_words = row.get("total_words", sum(
                c.get("word_end", 0) - c.get("word_start", 0) for c in chunks
            ))
            progress_percent = (words_read / total_words * 100) if total_words > 0 else 0.0
        else:
            new_chapter = row.get("current_chapter", "")
            words_read = row.get("words_read", 0)
            total_words = row.get("total_words", 0)
            progress_percent = 100.0

        cursor.execute("""
            UPDATE reading_progress
            SET current_chunk_id = ?, current_chapter = ?, words_read = ?,
                progress_percent = ?, last_read_time = ?
            WHERE book_id = ? AND user_id = ?
        """, (new_chunk_id, new_chapter, words_read, progress_percent, now, book_id, user_id))
        conn.commit()

        result = {
            "book_id": book_id,
            "user_id": user_id,
            "current_chunk_id": new_chunk_id,
            "current_chapter": new_chapter,
            "words_read": words_read,
            "total_words": total_words,
            "progress_percent": round(progress_percent, 2),
            "last_read_time": now,
        }
        conn.close()
        return result

    def get_progress(self, book_id: str, user_id: str) -> Optional[dict]:
        """获取阅读进度"""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM reading_progress WHERE book_id = ? AND user_id = ?
        """, (book_id, user_id))
        row = cursor.fetchone()
        conn.close()

        if not row:
            return None
        row = dict(row)
        row["progress_percent"] = round(row.get("progress_percent", 0.0), 2)
        return row

    def add_note(self, book_id: str, chunk_id: int, chapter: str,
                 content: str, author: str = "user",
                 emotion_tag: str = None) -> dict:
        """添加阅读笔记"""
        conn = self._get_conn()
        cursor = conn.cursor()
        now = datetime.now().isoformat()
        cursor.execute("""
            INSERT INTO reading_notes (book_id, chunk_id, chapter, content, author, emotion_tag, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (book_id, chunk_id, chapter, content, author, emotion_tag, now))
        conn.commit()
        note_id = cursor.lastrowid
        conn.close()
        return {
            "id": note_id,
            "book_id": book_id,
            "chunk_id": chunk_id,
            "chapter": chapter,
            "content": content,
            "author": author,
            "emotion_tag": emotion_tag,
            "created_at": now,
        }

    def get_notes(self, book_id: str, user_id: str = None) -> list:
        """获取书籍的所有笔记"""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM reading_notes WHERE book_id = ? ORDER BY created_at ASC
        """, (book_id,))
        rows = [dict(r) for r in cursor.fetchall()]
        conn.close()
        return rows

    def get_chunk_info(self, book_id: str, chunk_id: int) -> Optional[dict]:
        """获取指定chunk的笔记信息"""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM reading_notes WHERE book_id = ? AND chunk_id = ? ORDER BY created_at ASC
        """, (book_id, chunk_id))
        rows = [dict(r) for r in cursor.fetchall()]
        conn.close()
        return rows

    def delete_book_data(self, book_id: str) -> int:
        """删除书籍的所有进度和笔记数据"""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM reading_progress WHERE book_id = ?", (book_id,))
        cursor.execute("DELETE FROM reading_notes WHERE book_id = ?", (book_id,))
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        return deleted
