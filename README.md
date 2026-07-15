# AI伴侣系统 - 使用指南

## 快速启动（Windows）

### 前置条件
1. 安装 [Docker Desktop](https://www.docker.com/products/docker-desktop) 并确保正在运行
2. 安装 [Ollama](https://ollama.com/download) (Windows版)

### 启动步骤
1. 双击 `start.bat`
2. 首次运行会自动下载：
   - Qwen3.5-9B Q4_K_M 模型 (~5GB, 需要10-30分钟)
   - nomic-embed-text 嵌入模型 (~274MB)
3. 所有服务启动后自动打开浏览器到 http://localhost:8000 (SillyTavern)

### SillyTavern首次配置
1. 在SillyTavern中点击左上角"API连接"
2. 选择"Custom (OpenAI-compatible)"
3. 填写：
   - API URL: `http://localhost:5000/v1`
   - Model: `qwen3.5:9b-q4_K_M`
4. 保存后即可开始聊天

### 停止服务
双击 `stop.bat`

### 启用微信接入
1. 编辑 `.env` 文件
2. 将 `WECHAT_MODE=none` 改为 `WECHAT_MODE=napcat`
3. 重新运行 `start.bat`
4. 在AstrBot Web界面 http://localhost:61801 配置微信扫码登录

## 服务地址一览

| 服务 | 地址 | 说明 |
|------|------|------|
| 聊天界面 | http://localhost:8000 | SillyTavern前端 |
| 对话编排 | http://localhost:5000 | OpenAI兼容API入口 |
| 记忆服务 | http://localhost:8001 | 记忆写入/检索/遗忘 |
| 情绪服务 | http://localhost:8002 | PAD情绪状态管理 |
| 共读服务 | http://localhost:8003 | 书籍上传/共读讨论 |
| Ollama LLM | http://localhost:11434 | 本地模型推理 |

## 核心功能

### 记忆与遗忘
- AI伴侣会自动记住重要对话内容
- 记忆会随时间遗忘（艾宾浩斯曲线）
- 带有强烈情感的对话记忆更持久
- 每次被回忆起的记忆会被加强
- 记忆不是完全消失，而是逐渐模糊细节

### 情绪系统
- AI伴侣有自己的情绪状态（PAD三维模型）
- 正面消息会让伴侣更开心，负面消息会低落
- 情绪会影响回复风格和语气
- 情绪有惯性，不会突变，而是平滑过渡
- 长期心情和短期情绪是分开的

### 共读书籍
- 通过共读服务API上传书籍(txt/epub/pdf)
- AI伴侣会基于当前阅读内容讨论
- 阅读进度会被追踪
- AI可以主动评论书中内容

## 自定义人设
编辑 `configs/default_persona.txt` 可以修改AI伴侣的性格和行为方式。

## 疑难解答

### Q: 首次启动很慢
A: 首次需要下载模型(~5GB)和构建Docker镜像，需要10-30分钟。后续启动只需30秒。

### Q: 聊天响应慢
A: 确保：
- Ollama正在运行（`ollama serve`）
- 模型已下载完成（`ollama list`查看）
- 没有其他GPU密集程序运行（关闭游戏等）
- 预期响应时间：首token<500ms，生成速度55-58 tok/s

### Q: 内存不足
A: 16GB RAM在运行全套服务时占用约60-70%。如果感觉卡顿：
- 关闭浏览器和游戏等大内存程序
- 考虑升级到32GB RAM（约300元）

### Q: 微信接入失败
A: 目前微信接入需要额外配置：
- NapCat方式：需要在AstrBot中配置QQ协议端
- ClawBot方式：需要微信App版本≥8.0.70
- 详细说明请参考研究报告

### Q: 想用云端LLM增强体验
A: 编辑 `.env` 文件，添加：
```
CLOUD_API_KEY=your-api-key
CLOUD_API_URL=https://api.deepseek.com/v1
CLOUD_MODEL=deepseek-chat
```
编排服务会在需要时路由到云端API。
