FROM python:3.12-slim

# 设置工作目录
WORKDIR /app

# 安装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY pad_engine.py .
COPY emotion_history.py .
COPY main.py .

# 创建数据目录
RUN mkdir -p /data/sqlite

# 暴露端口
EXPOSE 8002

# 健康检查
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8002/health').raise_for_status()"

# 启动服务
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002"]
