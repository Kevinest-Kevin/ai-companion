"""
文档解析模块
支持 TXT、EPUB、PDF 格式的书籍解析与文本分段
"""

import os
import re
from typing import Optional

import fitz  # PyMuPDF
import ebooklib
from ebooklib import epub


class BookParser:
    """书籍解析器，支持多种格式并统一输出分段结果"""

    # 中文章节标题正则
    CHAPTER_PATTERNS = [
        re.compile(r'^第[一二三四五六七八九十百千零\d]+[章回节卷篇]\s*.*$'),
        re.compile(r'^Chapter\s+\d+', re.IGNORECASE),
        re.compile(r'^\d+[\.、]\s*.+'),
    ]

    def parse_txt(self, file_path: str) -> dict:
        """
        解析纯文本文件
        返回：{text, chapters: [{title, start, end, text}]}
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        chapters = self._detect_chapters(text)
        return {"text": text, "chapters": chapters}

    def parse_epub(self, file_path: str) -> dict:
        """
        使用ebooklib解析EPUB，提取章节结构
        返回：{text, chapters: [{title, start, end, text}]}
        """
        book = epub.read_epub(file_path, options={"ignore_ncx": True})
        full_text_parts = []
        chapters = []
        current_pos = 0

        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            # 获取XHTML内容
            html_content = item.get_content().decode('utf-8', errors='ignore')
            # 提取纯文本
            text = self._html_to_text(html_content)
            if not text.strip():
                continue

            # 获取章节标题
            title = self._extract_title_from_html(html_content)
            if not title:
                title = f"章节 {len(chapters) + 1}"

            start = current_pos
            end = current_pos + len(text)
            chapters.append({
                "title": title,
                "start": start,
                "end": end,
                "text": text,
            })
            full_text_parts.append(text)
            current_pos = end + 1  # 加1为分隔符

        full_text = "\n".join(full_text_parts)
        # 重新计算偏移（因为join会改变实际位置）
        chapters = self._recalculate_chapter_offsets(full_text, full_text_parts)

        return {"text": full_text, "chapters": chapters}

    def parse_pdf(self, file_path: str) -> dict:
        """
        使用PyMuPDF(fitz)解析PDF，提取文本和页码
        返回：{text, chapters: [{title, start, end, text, page}]}
        """
        doc = fitz.open(file_path)
        full_text_parts = []
        chapters = []
        page_map = []  # 记录每个字符对应的页码

        current_pos = 0
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            if not text.strip():
                continue
            text = text.strip()

            # 尝试从页面提取标题
            title = self._extract_pdf_title(page, page_num)

            start = current_pos
            end = current_pos + len(text)
            chapters.append({
                "title": title,
                "start": start,
                "end": end,
                "text": text,
                "page": page_num + 1,
            })

            # 记录页码映射
            for _ in range(len(text) + 1):
                page_map.append(page_num + 1)

            full_text_parts.append(text)
            current_pos = end + 1

        doc.close()
        full_text = "\n".join(full_text_parts)
        chapters = self._recalculate_chapter_offsets(full_text, full_text_parts)

        # 重新计算页码映射
        page_map = []
        current_pos = 0
        for idx, part in enumerate(full_text_parts):
            page_num = idx + 1
            for _ in range(len(part)):
                page_map.append(page_num)
            page_map.append(page_num)
            if idx < len(full_text_parts) - 1:
                page_map.append(page_num)

        return {"text": full_text, "chapters": chapters, "page_map": page_map}

    def segment_text(self, text: str, chunk_size: int = 750, overlap: int = 150,
                     chapters: list = None, page_map: list = None) -> list:
        """
        文本分段：先按章节分割，再按词数分段，保留章节标题和页码元数据
        返回：[{id, text, chapter, chapter_title, word_start, word_end, page_estimate}]
        """
        chunks = []
        chunk_id = 0

        if chapters:
            # 按已识别的章节分割
            for ch_idx, chapter in enumerate(chapters):
                ch_text = chapter.get("text", "")
                if not ch_text.strip():
                    continue

                chapter_title = chapter.get("title", f"第{ch_idx + 1}章")
                chapter_num = ch_idx
                chapter_page = chapter.get("page")

                # 在章节内按词数分段
                seg_chunks = self._split_by_words(
                    ch_text, chunk_size, overlap
                )

                for seg in seg_chunks:
                    page_estimate = None
                    if page_map and seg["word_start"] < len(page_map):
                        page_estimate = page_map[seg["word_start"]]
                    elif chapter_page:
                        page_estimate = chapter_page

                    chunks.append({
                        "id": chunk_id,
                        "text": seg["text"],
                        "chapter": chapter_num,
                        "chapter_title": chapter_title,
                        "word_start": seg["word_start"],
                        "word_end": seg["word_end"],
                        "page_estimate": page_estimate,
                    })
                    chunk_id += 1
        else:
            # 没有章节信息，直接整体分段
            seg_chunks = self._split_by_words(text, chunk_size, overlap)
            for seg in seg_chunks:
                page_estimate = None
                if page_map and seg["word_start"] < len(page_map):
                    page_estimate = page_map[seg["word_start"]]

                chunks.append({
                    "id": chunk_id,
                    "text": seg["text"],
                    "chapter": 0,
                    "chapter_title": "全文",
                    "word_start": seg["word_start"],
                    "word_end": seg["word_end"],
                    "page_estimate": page_estimate,
                })
                chunk_id += 1

        return chunks

    def _split_by_words(self, text: str, chunk_size: int, overlap: int) -> list:
        """按词数（中文字符数）分段，支持重叠"""
        # 对中文按字符计数，对英文按空格分词
        # 简化处理：按字符数分段，保持句子完整
        sentences = self._split_sentences(text)

        chunks = []
        current_chunk = ""
        current_words = 0
        word_start = 0
        total_processed = 0

        for sentence in sentences:
            sent_len = len(sentence)

            if current_words + sent_len > chunk_size and current_chunk:
                # 当前段已满，保存
                chunks.append({
                    "text": current_chunk.strip(),
                    "word_start": word_start,
                    "word_end": word_start + current_words,
                })

                # 处理重叠：保留尾部部分文本
                if overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
                    current_chunk = overlap_text + sentence
                    current_words = len(current_chunk)
                    word_start = word_start + current_words - len(current_chunk)
                    # 修正word_start
                    word_start = total_processed - len(overlap_text) if total_processed > overlap else 0
                else:
                    current_chunk = sentence
                    current_words = sent_len
                    word_start = total_processed

                total_processed += current_words
            else:
                current_chunk += sentence
                current_words = len(current_chunk)

        # 添加最后一段
        if current_chunk.strip():
            chunks.append({
                "text": current_chunk.strip(),
                "word_start": word_start,
                "word_end": word_start + len(current_chunk),
            })

        return chunks

    def _split_sentences(self, text: str) -> list:
        """将文本分割为句子，保留标点符号"""
        # 按中文和英文标点分割
        sentence_endings = re.compile(r'([。！？.!?\n]+)')
        parts = sentence_endings.split(text)
        sentences = []
        for i in range(0, len(parts), 2):
            sentence = parts[i]
            if i + 1 < len(parts):
                sentence += parts[i + 1]
            if sentence.strip():
                sentences.append(sentence)
        return sentences

    def _detect_chapters(self, text: str) -> list:
        """检测中文文本中的章节标题"""
        lines = text.split('\n')
        chapters = []
        current_start = 0
        current_title = "开头"
        current_text_parts = []
        char_count = 0

        for line in lines:
            stripped = line.strip()
            is_chapter = any(p.match(stripped) for p in self.CHAPTER_PATTERNS)

            if is_chapter and current_text_parts:
                # 保存前一章
                ch_text = '\n'.join(current_text_parts)
                chapters.append({
                    "title": current_title,
                    "start": current_start,
                    "end": current_start + len(ch_text),
                    "text": ch_text,
                })
                current_start = current_start + len(ch_text) + 1
                current_title = stripped
                current_text_parts = [line]
            else:
                current_text_parts.append(line)

        # 添加最后一章
        if current_text_parts:
            ch_text = '\n'.join(current_text_parts)
            chapters.append({
                "title": current_title,
                "start": current_start,
                "end": current_start + len(ch_text),
                "text": ch_text,
            })

        return chapters

    def _html_to_text(self, html: str) -> str:
        """将HTML转换为纯文本"""
        # 移除标签
        text = re.sub(r'<[^>]+>', '', html)
        # 处理HTML实体
        text = text.replace('&nbsp;', ' ')
        text = text.replace('&amp;', '&')
        text = text.replace('&lt;', '<')
        text = text.replace('&gt;', '>')
        text = text.replace('&quot;', '"')
        text = text.replace('&#39;', "'")
        # 清理多余空白
        text = re.sub(r'\n\s*\n', '\n\n', text)
        return text.strip()

    def _extract_title_from_html(self, html: str) -> Optional[str]:
        """从HTML中提取标题"""
        # 尝试匹配 h1-h6 标签
        title_match = re.search(r'<h[1-6][^>]*>(.*?)</h[1-6]>', html, re.DOTALL | re.IGNORECASE)
        if title_match:
            title = re.sub(r'<[^>]+>', '', title_match.group(1)).strip()
            if title:
                return title
        return None

    def _extract_pdf_title(self, page, page_num: int) -> str:
        """从PDF页面提取标题"""
        blocks = page.get_text("dict")
        if blocks and "blocks" in blocks:
            for block in blocks["blocks"]:
                if "lines" in block:
                    for line in block["lines"]:
                        if "spans" in line:
                            for span in line["spans"]:
                                # 标题通常字号较大
                                if span.get("size", 0) > 14 and span.get("text", "").strip():
                                    return span["text"].strip()
        return f"第{page_num + 1}页"

    def _recalculate_chapter_offsets(self, full_text: str, parts: list) -> list:
        """重新计算章节在全文中的偏移量"""
        chapters = []
        pos = 0
        for idx, part in enumerate(parts):
            start = pos
            end = pos + len(part)
            chapters.append({
                "title": f"章节 {idx + 1}",
                "start": start,
                "end": end,
                "text": part,
            })
            pos = end + 1  # 换行符
        return chapters
