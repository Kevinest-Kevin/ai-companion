FROM python:3.12-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY . .

# 创建数据持久化目录
RUN mkdir -p /data/chroma /data/sqlite

# 暴露服务端口
EXPOSE 8001

# 设置环境变量
ENV OLLAMA_URL=http://host.docker.internal:11434
ENV CHROMA_DATA_DIR=/data/chroma
ENV SQLITE_DATA_DIR=/data/sqlite
ENV PORT=8001

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8001/health || exit 1

# 启动服务
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
