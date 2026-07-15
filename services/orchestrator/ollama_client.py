"""
Ollama 流式调用客户端

负责与 Ollama 服务通信，支持：
- 流式对话生成（chat_stream）
- 非流式对话生成（chat_non_stream）
- 向量嵌入生成（generate_embedding）

包含自动重试和错误处理机制。
"""

import json
import logging
import asyncio
from typing import AsyncGenerator, Dict, List, Any, Optional

import httpx

logger = logging.getLogger(__name__)

# 默认重试配置
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY = 1.0  # 秒


class OllamaClient:
    """Ollama API 客户端，支持流式和非流式对话生成"""

    def __init__(
        self,
        base_url: str = "http://host.docker.internal:11434",
        default_model: str = "qwen3.5:9b-q4_K_M",
        timeout: float = 120.0,
    ):
        """
        初始化 Ollama 客户端

        Args:
            base_url: Ollama 服务地址
            default_model: 默认模型名称
            timeout: 请求超时时间（秒）
        """
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """获取或创建 HTTP 客户端（懒加载）"""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout),
                limits=httpx.Limits(max_keepalive_connections=10),
            )
        return self._client

    async def close(self):
        """关闭 HTTP 客户端"""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _request_with_retry(
        self,
        method: str,
        url: str,
        max_retries: int = DEFAULT_MAX_RETRIES,
        **kwargs,
    ) -> httpx.Response:
        """
        带重试的 HTTP 请求

        Args:
            method: HTTP 方法
            url: 请求 URL
            max_retries: 最大重试次数
            **kwargs: 传递给 httpx 的其他参数

        Returns:
            httpx.Response 对象

        Raises:
            httpx.HTTPError: 所有重试都失败时抛出
        """
        client = await self._get_client()
        last_exception = None

        for attempt in range(max_retries + 1):
            try:
                response = await client.request(method, url, **kwargs)
                # 5xx 错误可重试，4xx 错误不重试
                if response.status_code < 500:
                    return response
                last_exception = httpx.HTTPStatusError(
                    f"Ollama 服务返回 {response.status_code}: {response.text}",
                    request=response.request,
                    response=response,
                )
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                last_exception = e

            if attempt < max_retries:
                delay = DEFAULT_RETRY_DELAY * (2 ** attempt)  # 指数退避
                logger.warning(
                    f"Ollama 请求失败 (尝试 {attempt + 1}/{max_retries + 1})，"
                    f"{delay:.1f}秒后重试: {last_exception}"
                )
                await asyncio.sleep(delay)

        raise last_exception

    async def chat_stream(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repeat_last_n: int = 64,
        num_ctx: int = 4096,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """
        流式对话生成，逐个 yield token 文本

        Args:
            messages: 对话消息列表，格式 [{"role": "user/system/assistant", "content": "..."}]
            model: 模型名称，不传则使用默认模型
            temperature: 温度参数（0-2），越高越随机
            top_p: 核采样参数（0-1）
            repeat_last_n: 防止重复的窗口大小
            num_ctx: 上下文窗口大小

        Yields:
            str: 每个生成的 token 文本
        """
        model = model or self.default_model
        url = f"{self.base_url}/api/chat"

        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "repeat_last_n": repeat_last_n,
                "num_ctx": num_ctx,
            },
        }

        logger.info(f"开始流式对话，模型: {model}，消息数: {len(messages)}")

        try:
            async with await self._get_client() as client:
                async with client.stream("POST", url, json=payload) as response:
                    if response.status_code != 200:
                        error_text = await response.aread()
                        raise httpx.HTTPStatusError(
                            f"Ollama 流式请求失败 {response.status_code}: {error_text.decode()}",
                            request=response.request,
                            response=response,
                        )

                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                            if chunk.get("done", False):
                                break
                            content = chunk.get("message", {}).get("content", "")
                            if content:
                                yield content
                        except json.JSONDecodeError:
                            logger.warning(f"无法解析 Ollama 响应行: {line}")
                            continue

        except Exception as e:
            logger.error(f"流式对话出错: {e}")
            raise

    async def chat_non_stream(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repeat_last_n: int = 64,
        num_ctx: int = 4096,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        非流式对话生成，返回完整回复

        Args:
            messages: 对话消息列表
            model: 模型名称
            temperature: 温度参数
            top_p: 核采样参数
            repeat_last_n: 防止重复的窗口大小
            num_ctx: 上下文窗口大小

        Returns:
            Ollama 原始响应字典，包含 message.content 和 done 等字段
        """
        model = model or self.default_model
        url = f"{self.base_url}/api/chat"

        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "repeat_last_n": repeat_last_n,
                "num_ctx": num_ctx,
            },
        }

        logger.info(f"开始非流式对话，模型: {model}，消息数: {len(messages)}")

        try:
            response = await self._request_with_retry(
                "POST", url, json=payload, timeout=self.timeout
            )
            return response.json()
        except Exception as e:
            logger.error(f"非流式对话出错: {e}")
            raise

    async def generate_embedding(
        self,
        text: str,
        model: Optional[str] = None,
    ) -> List[float]:
        """
        生成文本向量嵌入

        Args:
            text: 要嵌入的文本
            model: 嵌入模型名称，默认使用对话模型

        Returns:
            向量嵌入列表
        """
        model = model or self.default_model
        url = f"{self.base_url}/api/embeddings"

        payload = {
            "model": model,
            "prompt": text,
        }

        logger.debug(f"生成向量嵌入，模型: {model}，文本长度: {len(text)}")

        try:
            response = await self._request_with_retry(
                "POST", url, json=payload
            )
            data = response.json()
            return data.get("embedding", [])
        except Exception as e:
            logger.error(f"生成向量嵌入出错: {e}")
            raise

    async def health_check(self) -> bool:
        """
        检查 Ollama 服务是否可用

        Returns:
            True 表示服务正常
        """
        try:
            url = f"{self.base_url}/api/tags"
            client = await self._get_client()
            response = await client.get(url, timeout=10.0)
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"Ollama 健康检查失败: {e}")
            return False

    async def list_models(self) -> List[Dict[str, Any]]:
        """
        获取 Ollama 可用模型列表

        Returns:
            模型列表，每个包含 name, size, modified_at 等字段
        """
        try:
            url = f"{self.base_url}/api/tags"
            response = await self._request_with_retry("GET", url)
            data = response.json()
            return data.get("models", [])
        except Exception as e:
            logger.error(f"获取模型列表失败: {e}")
            return []
