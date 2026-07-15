"""
ChromaDB RAG检索模块
使用Ollama nomic-embed-text模型生成embedding，支持混合检索
"""

import os
import re
import logging
from typing import Optional

import httpx
import chromadb

logger = logging.getLogger(__name__)


class BookRAG:
    """基于ChromaDB的书籍RAG检索系统"""

    COLLECTION_NAME = "book_chunks"

    def __init__(self, ollama_url: str = "http://localhost:11434",
                 chroma_path: str = "/data/chroma"):
        """
        初始化RAG系统
        Args:
            ollama_url: Ollama服务地址
            chroma_path: ChromaDB持久化路径
        """
        self.ollama_url = ollama_url.rstrip("/")
        self.chroma_path = chroma_path
        self._embed_model = "nomic-embed-text"

        # 初始化ChromaDB客户端（持久化）
        self.client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("ChromaDB初始化完成，路径: %s", chroma_path)

    async def _generate_embedding(self, text: str) -> list:
        """
        调用Ollama生成embedding
        Args:
            text: 待向量化文本
        Returns:
            embedding向量列表
        """
        url = f"{self.ollama_url}/api/embeddings"
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, json={
                "model": self._embed_model,
                "prompt": text,
            })
            resp.raise_for_status()
            data = resp.json()
            return data["embedding"]

    async def embed_and_store(self, book_id: str, chunks: list) -> int:
        """
        将书籍段落向量化存入ChromaDB
        Args:
            book_id: 书籍ID
            chunks: 分段列表 [{id, text, chapter, chapter_title, ...}]
        Returns:
            存储的段落数
        """
        if not chunks:
            return 0

        # 批量生成embedding
        embeddings = []
        documents = []
        metadatas = []
        ids = []

        for chunk in chunks:
            chunk_id_str = f"{book_id}_chunk_{chunk['id']}"
            try:
                emb = await self._generate_embedding(chunk["text"])
                embeddings.append(emb)
            except Exception as e:
                logger.error("生成embedding失败 chunk_id=%s: %s", chunk_id_str, e)
                continue

            documents.append(chunk["text"])
            metadatas.append({
                "book_id": book_id,
                "chunk_id": chunk["id"],
                "chapter": chunk.get("chapter", 0),
                "chapter_title": chunk.get("chapter_title", ""),
                "word_start": chunk.get("word_start", 0),
                "word_end": chunk.get("word_end", 0),
                "page_estimate": chunk.get("page_estimate", 0) or 0,
            })
            ids.append(chunk_id_str)

        if not embeddings:
            logger.error("书籍 %s 没有成功生成任何embedding", book_id)
            return 0

        # 批量写入ChromaDB
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        logger.info("书籍 %s 存储了 %d 个段落到ChromaDB", book_id, len(embeddings))
        return len(embeddings)

    async def retrieve(self, book_id: str, query: str, top_k: int = 5,
                       current_chunk_id: Optional[int] = None) -> list:
        """
        混合检索：语义相似度×0.7 + 关键词匹配×0.3
        当前阅读位置附近段落额外加权(+0.2)
        Args:
            book_id: 书籍ID
            query: 查询文本
            top_k: 返回结果数
            current_chunk_id: 当前阅读段落ID
        Returns:
            排序后的检索结果列表 [{chunk_id, text, score, chapter_title, ...}]
        """
        # 1. 语义检索
        query_embedding = await self._generate_embedding(query)

        # 从ChromaDB检索（多取一些结果用于混合排序）
        fetch_k = top_k * 4
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_k,
            where={"book_id": book_id},
        )

        if not results["ids"] or not results["ids"][0]:
            return []

        # 解析检索结果
        candidates = []
        ids_list = results["ids"][0]
        docs_list = results["documents"][0]
        metas_list = results["metadatas"][0]
        distances_list = results["distances"][0]

        for i in range(len(ids_list)):
            meta = metas_list[i]
            semantic_score = 1 - distances_list[i]  # 距离转相似度（cosine）

            # 2. 关键词匹配得分
            keyword_score = self._keyword_match_score(query, docs_list[i])

            # 混合得分
            hybrid_score = semantic_score * 0.7 + keyword_score * 0.3

            # 3. 当前位置附近段落加权
            chunk_id = meta.get("chunk_id", 0)
            if current_chunk_id is not None:
                distance = abs(chunk_id - current_chunk_id)
                if distance <= 3:  # 附近3个段落加权
                    proximity_bonus = 0.2 * (1 - distance / 3.0)
                    hybrid_score += proximity_bonus

            candidates.append({
                "chunk_id": chunk_id,
                "text": docs_list[i],
                "chapter": meta.get("chapter", 0),
                "chapter_title": meta.get("chapter_title", ""),
                "word_start": meta.get("word_start", 0),
                "word_end": meta.get("word_end", 0),
                "page_estimate": meta.get("page_estimate", 0),
                "semantic_score": semantic_score,
                "keyword_score": keyword_score,
                "hybrid_score": hybrid_score,
            })

        # 按混合得分排序
        candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)

        return candidates[:top_k]

    def get_current_context(self, book_id: str, chunk_id: int) -> dict:
        """
        获取当前段落+前后文(滑动窗口)
        返回：前一段摘要 + 当前段完整 + 后一段摘要
        """
        # 获取前一段
        prev_chunk = self._get_chunk_by_id(book_id, chunk_id - 1)
        # 获取当前段
        current_chunk = self._get_chunk_by_id(book_id, chunk_id)
        # 获取后一段
        next_chunk = self._get_chunk_by_id(book_id, chunk_id + 1)

        # 生成摘要（取前N个字符）
        def summarize(text: str, max_len: int = 200) -> str:
            if not text:
                return ""
            if len(text) <= max_len:
                return text
            return text[:max_len] + "..."

        return {
            "prev_summary": summarize(prev_chunk["text"]) if prev_chunk else "",
            "prev_chapter_title": prev_chunk.get("chapter_title", "") if prev_chunk else "",
            "current_text": current_chunk["text"] if current_chunk else "",
            "current_chapter_title": current_chunk.get("chapter_title", "") if current_chunk else "",
            "current_chunk_id": chunk_id,
            "next_summary": summarize(next_chunk["text"]) if next_chunk else "",
            "next_chapter_title": next_chunk.get("chapter_title", "") if next_chunk else "",
        }

    def _get_chunk_by_id(self, book_id: str, chunk_id: int) -> Optional[dict]:
        """从ChromaDB按ID获取单个段落"""
        target_id = f"{book_id}_chunk_{chunk_id}"
        try:
            results = self.collection.get(ids=[target_id])
            if results["ids"]:
                return {
                    "text": results["documents"][0],
                    "chapter": results["metadatas"][0].get("chapter", 0),
                    "chapter_title": results["metadatas"][0].get("chapter_title", ""),
                    "chunk_id": chunk_id,
                }
        except Exception as e:
            logger.debug("获取段落失败 %s: %s", target_id, e)
        return None

    def _keyword_match_score(self, query: str, document: str) -> float:
        """
        计算关键词匹配得分（基于TF-IDF简化版）
        Returns: 0-1之间的得分
        """
        if not query or not document:
            return 0.0

        # 分词（简化：中文按字符，英文按空格）
        query_words = self._tokenize(query)
        doc_words = self._tokenize(document)

        if not query_words or not doc_words:
            return 0.0

        # 统计匹配词数
        query_set = set(query_words)
        doc_set = set(doc_words)
        matched = query_set & doc_set

        if not matched:
            return 0.0

        # 匹配率
        match_ratio = len(matched) / len(query_set)
        return min(match_ratio, 1.0)

    def _tokenize(self, text: str) -> list:
        """简单分词：中文按字符，英文按空格"""
        tokens = []
        # 提取英文单词
        english_words = re.findall(r'[a-zA-Z]+', text)
        tokens.extend([w.lower() for w in english_words])
        # 提取中文字符（按2字组合）
        chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
        # 按双字组合
        for i in range(len(chinese_chars) - 1):
            tokens.append(chinese_chars[i] + chinese_chars[i + 1])
        if chinese_chars and len(chinese_chars) == 1:
            tokens.append(chinese_chars[0])
        return tokens

    def delete_book(self, book_id: str) -> int:
        """删除书籍的所有向量数据"""
        try:
            # 获取该书所有chunk ID
            results = self.collection.get(where={"book_id": book_id})
            count = len(results["ids"])
            if count > 0:
                self.collection.delete(ids=results["ids"])
            logger.info("删除书籍 %s 的 %d 个向量", book_id, count)
            return count
        except Exception as e:
            logger.error("删除书籍向量失败 %s: %s", book_id, e)
            return 0
