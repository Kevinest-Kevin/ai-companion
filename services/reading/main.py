"""
共读管理服务 - FastAPI入口
AI伴侣系统的共读功能：上传书籍、解析分段、RAG检索、共读讨论、AI主动评论
"""

import os
import uuid
import json
import logging
from typing import Optional

import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from parser import BookParser
from rag import BookRAG
from progress import ReadingProgress

# ==================== 日志配置 ====================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("reading-service")

# ==================== 环境配置 ====================
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMOTION_URL = os.environ.get("EMOTION_URL", "http://localhost:8001")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:7b")
BOOKS_DIR = os.environ.get("BOOKS_DIR", "/data/books")
SQLITE_PATH = os.environ.get("SQLITE_PATH", "/data/sqlite/reading.db")
CHROMA_PATH = os.environ.get("CHROMA_PATH", "/data/chroma")

# 确保目录存在
os.makedirs(BOOKS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(SQLITE_PATH), exist_ok=True)
os.makedirs(CHROMA_PATH, exist_ok=True)

# ==================== 全局组件 ====================
app = FastAPI(title="AI伴侣 - 共读管理服务", version="1.0.0")
parser = BookParser()
rag = BookRAG(ollama_url=OLLAMA_URL, chroma_path=CHROMA_PATH)
progress_mgr = ReadingProgress(db_path=SQLITE_PATH)

# 书籍元数据存储（JSON文件方式，简化持久化）
BOOKS_META_FILE = os.environ.get("BOOKS_META_FILE", "/data/books/_meta.json")


def load_books_meta() -> dict:
    """加载书籍元数据"""
    if os.path.exists(BOOKS_META_FILE):
        with open(BOOKS_META_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_books_meta(meta: dict):
    """保存书籍元数据"""
    with open(BOOKS_META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


# ==================== 请求模型 ====================
class StartReadingRequest(BaseModel):
    book_id: str
    user_id: str


class AdvanceRequest(BaseModel):
    book_id: str
    chunks_to_advance: int = 1


class DiscussRequest(BaseModel):
    book_id: str
    user_id: str
    question: str


class AddNoteRequest(BaseModel):
    book_id: str
    chunk_id: int
    content: str
    author: str = "user"


# ==================== 工具函数 ====================
async def call_ollama_llm(prompt: str, system_prompt: str = "") -> str:
    """调用Ollama LLM生成回复"""
    url = f"{OLLAMA_URL}/api/chat"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(url, json={
            "model": LLM_MODEL,
            "messages": messages,
            "stream": False,
        })
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"]


async def get_emotion_state(user_id: str) -> dict:
    """获取用户当前情绪状态"""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{EMOTION_URL}/emotion/state/{user_id}")
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        logger.warning("获取情绪状态失败 user_id=%s: %s", user_id, e)
        return {"emotion": "neutral", "intensity": 0.5}


def get_chunks_from_meta(book_id: str) -> list:
    """从元数据获取书籍分段信息"""
    meta = load_books_meta()
    book_info = meta.get(book_id)
    if not book_info:
        return []
    return book_info.get("chunks", [])


# ==================== API端点 ====================

@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "service": "reading-service", "version": "1.0.0"}


@app.post("/reading/upload")
async def upload_book(
    file: UploadFile = File(...),
    user_id: str = Form(...),
):
    """
    上传书籍文件(txt/epub/pdf)
    返回book_id用于后续操作
    """
    # 验证文件类型
    filename = file.filename or "unknown.txt"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".txt", ".epub", ".pdf"):
        raise HTTPException(status_code=400, detail=f"不支持的文件格式: {ext}，仅支持txt/epub/pdf")

    # 生成book_id
    book_id = str(uuid.uuid4())[:12]

    # 保存文件
    save_filename = f"{book_id}{ext}"
    save_path = os.path.join(BOOKS_DIR, save_filename)

    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    logger.info("用户 %s 上传书籍: %s -> %s", user_id, filename, save_path)

    # 记录元数据
    meta = load_books_meta()
    meta[book_id] = {
        "book_id": book_id,
        "title": os.path.splitext(filename)[0],
        "filename": filename,
        "file_path": save_path,
        "file_type": ext[1:],  # 去掉点号
        "user_id": user_id,
        "uploaded_at": str(uuid.uuid1()),
        "status": "uploaded",
        "chunks": [],
        "total_words": 0,
    }
    save_books_meta(meta)

    return {
        "book_id": book_id,
        "title": os.path.splitext(filename)[0],
        "file_type": ext[1:],
        "message": "上传成功，请调用 /reading/start 开始共读",
    }


@app.post("/reading/start")
async def start_reading(req: StartReadingRequest):
    """
    开始共读：解析+分段+向量化+存储
    """
    meta = load_books_meta()
    book_info = meta.get(req.book_id)
    if not book_info:
        raise HTTPException(status_code=404, detail=f"书籍不存在: {req.book_id}")

    file_path = book_info["file_path"]
    file_type = book_info["file_type"]
    book_title = book_info["title"]

    logger.info("开始解析书籍: %s (%s)", book_title, file_type)

    # 1. 解析文档
    try:
        if file_type == "txt":
            parsed = parser.parse_txt(file_path)
            chapters = parsed.get("chapters", [])
            page_map = None
        elif file_type == "epub":
            parsed = parser.parse_epub(file_path)
            chapters = parsed.get("chapters", [])
            page_map = None
        elif file_type == "pdf":
            parsed = parser.parse_pdf(file_path)
            chapters = parsed.get("chapters", [])
            page_map = parsed.get("page_map", None)
        else:
            raise HTTPException(status_code=400, detail=f"不支持的文件类型: {file_type}")
    except Exception as e:
        logger.error("解析书籍失败: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"解析失败: {str(e)}")

    full_text = parsed["text"]
    total_words = len(full_text)

    # 2. 文本分段
    chunks = parser.segment_text(
        full_text,
        chunk_size=750,
        overlap=150,
        chapters=chapters,
        page_map=page_map,
    )

    if not chunks:
        raise HTTPException(status_code=500, detail="分段结果为空")

    logger.info("书籍 %s 分段完成: %d 段落", book_title, len(chunks))

    # 3. 向量化存储
    stored_count = await rag.embed_and_store(req.book_id, chunks)
    logger.info("书籍 %s 向量化完成: %d 段落", book_title, stored_count)

    # 4. 初始化阅读进度
    progress_mgr.init_progress(req.book_id, req.user_id, total_words)

    # 5. 更新元数据
    # 存储分段信息（不存储完整文本到meta，太大）
    # 只存储分段元数据（用于进度计算）
    chunk_meta = []
    for c in chunks:
        chunk_meta.append({
            "id": c["id"],
            "chapter": c.get("chapter", 0),
            "chapter_title": c.get("chapter_title", ""),
            "word_start": c.get("word_start", 0),
            "word_end": c.get("word_end", 0),
            "page_estimate": c.get("page_estimate"),
        })

    book_info["chunks"] = chunk_meta
    book_info["total_words"] = total_words
    book_info["chunk_count"] = len(chunks)
    book_info["status"] = "ready"
    save_books_meta(meta)

    return {
        "book_id": req.book_id,
        "title": book_title,
        "total_words": total_words,
        "chunk_count": len(chunks),
        "stored_count": stored_count,
        "status": "ready",
        "message": "共读准备完成，可以开始阅读了",
    }


@app.get("/reading/progress/{book_id}")
async def get_reading_progress(book_id: str, user_id: str = ""):
    """获取阅读进度"""
    # 如果没有传user_id，使用默认用户
    if not user_id:
        user_id = "default"

    progress = progress_mgr.get_progress(book_id, user_id)
    if not progress:
        raise HTTPException(status_code=404, detail=f"未找到书籍进度: {book_id}")

    # 获取当前段落信息
    meta = load_books_meta()
    book_info = meta.get(book_id, {})
    chunks = book_info.get("chunks", [])
    current_chunk_id = progress.get("current_chunk_id", 0)

    current_chunk_title = ""
    if chunks and current_chunk_id < len(chunks):
        current_chunk_title = chunks[current_chunk_id].get("chapter_title", "")

    return {
        "book_id": book_id,
        "title": book_info.get("title", ""),
        "current_chunk_id": current_chunk_id,
        "current_chapter": progress.get("current_chapter", current_chunk_title),
        "words_read": progress.get("words_read", 0),
        "total_words": progress.get("total_words", 0),
        "progress_percent": progress.get("progress_percent", 0.0),
        "last_read_time": progress.get("last_read_time", ""),
        "chunk_count": len(chunks),
    }


@app.post("/reading/advance")
async def advance_reading(req: AdvanceRequest):
    """前进阅读进度"""
    meta = load_books_meta()
    book_info = meta.get(req.book_id)
    if not book_info:
        raise HTTPException(status_code=404, detail=f"书籍不存在: {req.book_id}")

    chunks = book_info.get("chunks", [])
    if not chunks:
        raise HTTPException(status_code=400, detail="书籍尚未完成解析分段")

    # 使用默认用户（也可以从header或body中传入）
    user_id = book_info.get("user_id", "default")

    new_progress = progress_mgr.advance(
        book_id=req.book_id,
        user_id=user_id,
        chunks=chunks,
        chunks_to_advance=req.chunks_to_advance,
    )

    return new_progress


@app.post("/reading/discuss")
async def discuss_reading(req: DiscussRequest):
    """
    共读讨论：基于当前阅读段落+前后段落+检索结果+情绪状态构建上下文
    返回讨论回复
    """
    meta = load_books_meta()
    book_info = meta.get(req.book_id)
    if not book_info:
        raise HTTPException(status_code=404, detail=f"书籍不存在: {req.book_id}")

    # 1. 获取当前阅读进度
    progress = progress_mgr.get_progress(req.book_id, req.user_id)
    if not progress:
        raise HTTPException(status_code=400, detail="尚未开始阅读此书")

    current_chunk_id = progress.get("current_chunk_id", 0)

    # 2. 获取当前段落上下文（滑动窗口）
    context = rag.get_current_context(req.book_id, current_chunk_id)

    # 3. RAG检索相关段落
    retrieval_results = await rag.retrieve(
        book_id=req.book_id,
        query=req.question,
        top_k=5,
        current_chunk_id=current_chunk_id,
    )

    # 4. 获取用户情绪状态
    emotion = await get_emotion_state(req.user_id)

    # 5. 构建LLM提示
    book_title = book_info.get("title", "")

    # 检索结果文本
    retrieval_text = ""
    for r in retrieval_results:
        retrieval_text += f"\n【相关段落 - {r['chapter_title']}】\n{r['text'][:300]}\n"

    system_prompt = (
        "你是一个温暖、有洞察力的读书伴侣。你正在和用户一起共读一本书。"
        "你的角色是根据当前的阅读内容，与用户进行深入的文学讨论。"
        "请用亲切、自然的方式回答用户的问题，结合当前阅读的段落提供见解。"
        "回答应该有文学深度但不过于学术，适合陪伴式阅读的对话场景。"
    )

    prompt = f"""## 当前共读信息
书籍：{book_title}
当前章节：{context.get('current_chapter_title', '未知')}
阅读进度：第{current_chunk_id + 1}段（进度{progress.get('progress_percent', 0):.1f}%）

## 上下文

### 上一段摘要
{context.get('prev_summary', '（无）')}

### 当前阅读段落
{context.get('current_text', '（无内容）')}

### 下一段摘要
{context.get('next_summary', '（无）')}

### RAG检索相关段落
{retrieval_text if retrieval_text.strip() else '（无相关检索结果）'}

### 用户当前情绪状态
情绪：{emotion.get('emotion', 'neutral')}
情绪强度：{emotion.get('intensity', 0.5)}

## 用户问题
{req.question}

## 请回答
请基于以上信息，用温暖亲切的语气回答用户的问题。回答要结合当前阅读内容，不超过500字。"""

    # 6. 调用LLM生成回复
    try:
        reply = await call_ollama_llm(prompt, system_prompt)
    except Exception as e:
        logger.error("LLM生成讨论回复失败: %s", e, exc_info=True)
        raise HTTPException(status_code=503, detail=f"LLM服务不可用: {str(e)}")

    # 7. 保存AI笔记（可选）
    try:
        progress_mgr.add_note(
            book_id=req.book_id,
            chunk_id=current_chunk_id,
            chapter=context.get("current_chapter_title", ""),
            content=reply,
            author="ai",
            emotion_tag=emotion.get("emotion"),
        )
    except Exception as e:
        logger.warning("保存AI笔记失败: %s", e)

    return {
        "book_id": req.book_id,
        "chunk_id": current_chunk_id,
        "chapter": context.get("current_chapter_title", ""),
        "question": req.question,
        "reply": reply,
        "emotion": emotion.get("emotion", "neutral"),
        "retrieval_count": len(retrieval_results),
    }


@app.get("/reading/ai-comment/{book_id}")
async def get_ai_comment(book_id: str, user_id: str = ""):
    """
    获取AI主动评论：基于当前阅读段落和情绪状态
    AI会像真人一样，主动对当前阅读内容发表看法和感想
    """
    meta = load_books_meta()
    book_info = meta.get(book_id)
    if not book_info:
        raise HTTPException(status_code=404, detail=f"书籍不存在: {book_id}")

    if not user_id:
        user_id = book_info.get("user_id", "default")

    # 1. 获取当前阅读进度
    progress = progress_mgr.get_progress(book_id, user_id)
    if not progress:
        raise HTTPException(status_code=400, detail="尚未开始阅读此书")

    current_chunk_id = progress.get("current_chunk_id", 0)

    # 2. 获取当前段落上下文
    context = rag.get_current_context(book_id, current_chunk_id)

    # 3. 获取用户情绪状态
    emotion = await get_emotion_state(user_id)

    # 4. 构建LLM提示
    book_title = book_info.get("title", "")
    progress_percent = progress.get("progress_percent", 0)

    system_prompt = (
        "你是一个温暖、有思想深度的读书伴侣。你正在和用户一起共读一本书。"
        "现在轮到你主动发表对当前阅读内容的看法和感想。"
        "你的评论应该自然、真诚，像朋友间分享读书感受一样。"
        "可以根据当前段落的内容，分享你的理解、联想或情感共鸣。"
        "注意用户的情绪状态，适当调整你的语气。"
        "评论不要太长，2-4句话即可，保持轻松自然的对话感。"
    )

    prompt = f"""## 当前共读信息
书籍：{book_title}
当前章节：{context.get('current_chapter_title', '未知')}
阅读进度：第{current_chunk_id + 1}段（{progress_percent:.1f}%）

## 当前阅读段落
{context.get('current_text', '（无内容）')}

## 上一段摘要
{context.get('prev_summary', '（无）')}

## 下一段摘要
{context.get('next_summary', '（无）')}

## 用户当前情绪状态
情绪：{emotion.get('emotion', 'neutral')}
情绪强度：{emotion.get('intensity', 0.5)}

## 请发表你的评论
请基于当前阅读内容，主动分享你的想法和感受。就像和朋友一起读书时，你突然想分享一段感想那样自然。
请直接给出你的评论，不需要前缀标签。"""

    try:
        comment = await call_ollama_llm(prompt, system_prompt)
    except Exception as e:
        logger.error("LLM生成AI评论失败: %s", e, exc_info=True)
        raise HTTPException(status_code=503, detail=f"LLM服务不可用: {str(e)}")

    # 保存AI笔记
    try:
        progress_mgr.add_note(
            book_id=book_id,
            chunk_id=current_chunk_id,
            chapter=context.get("current_chapter_title", ""),
            content=comment,
            author="ai",
            emotion_tag=emotion.get("emotion"),
        )
    except Exception as e:
        logger.warning("保存AI笔记失败: %s", e)

    return {
        "book_id": book_id,
        "title": book_title,
        "chunk_id": current_chunk_id,
        "chapter": context.get("current_chapter_title", ""),
        "progress_percent": progress_percent,
        "ai_comment": comment,
        "emotion": emotion.get("emotion", "neutral"),
    }


@app.post("/reading/note")
async def add_note(req: AddNoteRequest):
    """添加阅读笔记"""
    meta = load_books_meta()
    book_info = meta.get(req.book_id)
    if not book_info:
        raise HTTPException(status_code=404, detail=f"书籍不存在: {req.book_id}")

    # 获取章节信息
    chunks = book_info.get("chunks", [])
    chapter = ""
    if chunks and req.chunk_id < len(chunks):
        chapter = chunks[req.chunk_id].get("chapter_title", "")

    note = progress_mgr.add_note(
        book_id=req.book_id,
        chunk_id=req.chunk_id,
        chapter=chapter,
        content=req.content,
        author=req.author,
    )

    return note


@app.get("/reading/list")
async def list_books():
    """列出所有已导入书籍"""
    meta = load_books_meta()
    books = []
    for book_id, info in meta.items():
        if book_id == "_meta":
            continue
        books.append({
            "book_id": book_id,
            "title": info.get("title", ""),
            "file_type": info.get("file_type", ""),
            "status": info.get("status", "uploaded"),
            "total_words": info.get("total_words", 0),
            "chunk_count": info.get("chunk_count", 0),
            "uploaded_at": info.get("uploaded_at", ""),
        })
    return {"books": books, "total": len(books)}


# ==================== 启动 ====================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)
