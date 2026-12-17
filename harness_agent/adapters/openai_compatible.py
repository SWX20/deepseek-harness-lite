"""OpenAI Chat Completions 兼容适配器。

DeepSeek 官方接口兼容 OpenAI 的 /chat/completions 协议，因此 HTTP 请求、非流式
解析和 SSE 流式解析放在本模块，DeepSeekAdapter 只提供默认配置。
"""

# asyncio 处理超时、睡眠和异常。
import asyncio
# codecs 的增量解码器处理跨 chunk 的 UTF-8 多字节字符。
import codecs
# json 用于请求与 SSE 数据解析。
import json
# random 用于退避抖动，实际算法复用 RetryPolicy。
import re
# time 用于记录模型调用耗时。
import time
# AsyncIterator 标注流式方法。
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

# aiohttp 是异步模型请求客户端。
import aiohttp
# loguru 暴露请求耗时和重试信息。
from loguru import logger

# 内核抽象与配置。
from harness_agent.core.adapter import ModelAdapter, ModelAdapterConfig
# 统一异常。
from harness_agent.core.exceptions import (
    ModelError,
    ModelRateLimitError,
    ModelResponseError,
)
# 请求和响应模型。
from harness_agent.core.schemas import (
    ModelRequest,
    ModelResponse,
    StreamEvent,
    TokenUsage,
    ToolCall,
)
# 通用退避计算。
from harness_agent.utils.http import create_tcp_connector
from harness_agent.utils.retry import RetryPolicy

_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
_MARKDOWN_ATTACHMENT_LINK = re.compile(
    r"(!)?\[([^\]]*)\]\(((?:https?://|data:image/)[^)\s]+)\)"
)


class OpenAICompatibleAdapter(ModelAdapter):
    """通过 OpenAI 风格 HTTP 接口调用大模型。"""

    def __init__(
        self,
        config: ModelAdapterConfig,
        *,
        provider_name: str = "openai_compatible",
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        """初始化适配器并配置重试策略。"""

        # 调用基类保存配置。
        super().__init__(config)
        # 供应商名称只用于日志。
        self.provider_name = provider_name
        # 指数退避策略。
        self._retry_policy = RetryPolicy(
            max_retries=config.max_retries,
            base_delay_seconds=0.8,
            max_delay_seconds=12.0,
            jitter_ratio=0.25,
        )
        # 外部注入的 Session 由调用方关闭。
        self._external_session = session
        # Session 延迟创建。
        self._session = session
        # 防止并发初始化创建多个 Session。
        self._session_lock = asyncio.Lock()

    @property
    def endpoint(self) -> str:
        """返回 Chat Completions 完整地址。"""

        # 配置已在字段校验中去除末尾斜杠。
        return f"{self.config.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        """构造模型接口请求头。"""

        # 基础 JSON 头。
        headers = {
            # 请求体是 JSON。
            "Content-Type": "application/json",
            # 明确接受 JSON 或 SSE。
            "Accept": "application/json, text/event-stream",
        }
        # 无鉴权的本地服务可以留空 key。
        if self.config.api_key:
            # Bearer Token 是 OpenAI 兼容协议的标准鉴权方式。
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        # 返回头部。
        return headers

    def _build_payload(self, request: ModelRequest, *, stream: bool) -> dict[str, Any]:
        """把内部 ModelRequest 转换成接口请求体。"""

        messages = []
        for message in request.messages:
            serialized_message = message.to_openai_dict()
            if message.role == "user" and message.content:
                parts: list[dict[str, Any]] = []
                cursor = 0
                for match in _MARKDOWN_ATTACHMENT_LINK.finditer(message.content):
                    bang, label, url = match.groups()
                    is_image = bang == "!" or (
                        "附件" in label
                        and urlsplit(url).path.lower().endswith(_IMAGE_EXTENSIONS)
                    ) or url.startswith("data:image/")
                    if not is_image:
                        continue
                    surrounding_text = message.content[cursor : match.start()]
                    if surrounding_text:
                        parts.append({"type": "text", "text": surrounding_text})
                    if label:
                        parts.append({"type": "text", "text": label})
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": url},
                        }
                    )
                    cursor = match.end()
                if parts:
                    trailing_text = message.content[cursor:]
                    if trailing_text:
                        parts.append({"type": "text", "text": trailing_text})
                    serialized_message["content"] = parts
            messages.append(serialized_message)

        # 基础字段。
        payload: dict[str, Any] = {
            # 模型名称。
            "model": self.config.model,
            # 消息上下文。
            "messages": messages,
            # 温度。
            "temperature": request.temperature,
            # 最大输出。
            "max_tokens": request.max_tokens,
            # 流式开关。
            "stream": stream,
        }
        # 只有存在工具时才发送 tools 字段，部分服务不接受空数组。
        if request.tools:
            # 转换全部 Pydantic ToolSpec。
            payload["tools"] = [spec.to_openai_tool() for spec in request.tools]
            # 允许模型自行选择是否调用工具。
            payload["tool_choice"] = "auto"
        # 返回请求体。
        return payload

    async def _get_session(self) -> aiohttp.ClientSession:
        """惰性创建 aiohttp Session。"""

        # 检查已有 Session。
        if self._session and not self._session.closed:
            # 直接复用连接池。
            return self._session
        # 加锁创建。
        async with self._session_lock:
            # 双重检查。
            if self._session and not self._session.closed:
                # 返回已有对象。
                return self._session
            # 构造连接池。
            connector = create_tcp_connector(limit=20, ttl_dns_cache=60)
            # 总超时覆盖连接、发送和读取。
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            # 创建 Session。
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                trust_env=True,
            )
            # 返回。
            return self._session

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """执行非流式调用并解析成统一 ModelResponse。"""

        # 即使调用方误设 stream=True，complete 仍显式请求非流式响应。
        payload = self._build_payload(request, stream=False)
        # 发出带重试的 JSON 请求。
        response_data = await self._request_json(payload)
        # 解析 choices。
        return self._parse_response(response_data)

    async def _request_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        """发送非流式请求，处理网络错误、429 和 5xx 重试。"""

        # 总尝试次数。
        total_attempts = self.config.max_retries + 1
        # 逐次尝试。
        for attempt in range(1, total_attempts + 1):
            # 记录请求开始时间。
            started = time.monotonic()
            try:
                # 获取 Session。
                session = await self._get_session()
                # 发起 POST。
                async with session.post(
                    self.endpoint,
                    headers=self._headers(),
                    json=payload,
                ) as response:
                    # 读取原始文本，便于错误信息保留服务端诊断。
                    text = await response.text()
                    # 成功时解析 JSON。
                    if 200 <= response.status < 300:
                        try:
                            data = json.loads(text)
                        except json.JSONDecodeError as exc:
                            # 成功状态但非 JSON，属于协议错误。
                            raise ModelResponseError(
                                "模型接口返回了无法解析的 JSON",
                                details={
                                    "status_code": response.status,
                                    "body_preview": text[:500],
                                },
                            ) from exc
                        # 记录请求耗时、结束原因和 token 用量。
                        choices_data = data.get("choices")
                        first_choice = (
                            choices_data[0]
                            if isinstance(choices_data, list)
                            and choices_data
                            and isinstance(choices_data[0], dict)
                            else {}
                        )
                        usage_data = data.get("usage")
                        prompt_tokens = (
                            usage_data.get("prompt_tokens")
                            if isinstance(usage_data, dict)
                            else None
                        )
                        completion_tokens = (
                            usage_data.get("completion_tokens")
                            if isinstance(usage_data, dict)
                            else None
                        )
                        total_tokens = (
                            usage_data.get("total_tokens")
                            if isinstance(usage_data, dict)
                            else None
                        )
                        logger.debug(
                            "模型调用成功 provider={} model={} attempt={} finish_reason={} prompt_tokens={} completion_tokens={} total_tokens={} elapsed_ms={}",
                            self.provider_name,
                            self.config.model,
                            attempt,
                            first_choice.get("finish_reason"),
                            prompt_tokens,
                            completion_tokens,
                            total_tokens,
                            int((time.monotonic() - started) * 1000),
                        )
                        # 返回响应字典。
                        return data
                    # 非成功状态先判断是否可重试。
                    retryable = response.status == 429 or 500 <= response.status <= 599
                    # 读取 Retry-After。
                    retry_after = self._parse_retry_after(response.headers.get("Retry-After"))
                    # 429 使用专门异常。
                    if response.status == 429:
                        # 附上服务端消息。
                        error: ModelError = ModelRateLimitError(
                            "模型接口触发限流（429）",
                            details={
                                "status_code": response.status,
                                "body_preview": text[:500],
                                "retry_after": retry_after,
                            },
                        )
                    else:
                        # 其他状态统一成 ModelError。
                        error = ModelError(
                            f"模型接口返回 HTTP {response.status}",
                            details={
                                "status_code": response.status,
                                "body_preview": text[:500],
                                "retryable": retryable,
                                "retry_after": retry_after,
                            },
                        )
                    # 不可重试或次数耗尽时抛出。
                    if not retryable or attempt >= total_attempts:
                        # 直接结束。
                        raise error
                    # 计算等待时间。
                    delay = (
                        min(30.0, retry_after)
                        if retry_after is not None
                        else self._retry_policy.delay_for_attempt(attempt)
                    )
                    # 记录重试。
                    logger.warning(
                        "模型请求重试 status={} attempt={}/{} delay={:.2f}s",
                        response.status,
                        attempt,
                        total_attempts,
                        delay,
                    )
                    # 等待后继续。
                    await asyncio.sleep(delay)
            except (ModelError, ModelRateLimitError, ModelResponseError):
                # 已分类错误直接向上抛；重试逻辑已在响应分支处理。
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                # 网络错误在未耗尽重试时退避。
                if attempt >= total_attempts:
                    # 转换成统一模型错误。
                    raise ModelError(
                        f"模型网络请求失败: {exc.__class__.__name__}",
                        details={
                            "provider": self.provider_name,
                            "attempts": attempt,
                            "exception_type": exc.__class__.__name__,
                        },
                    ) from exc
                # 计算退避。
                delay = self._retry_policy.delay_for_attempt(attempt)
                # 记录 warning。
                logger.warning(
                    "模型网络重试 exception={} attempt={}/{} delay={:.2f}s",
                    exc.__class__.__name__,
                    attempt,
                    total_attempts,
                    delay,
                )
                # 睡眠后继续。
                await asyncio.sleep(delay)
        # 静态兜底。
        raise ModelError("模型请求重试后仍失败")

    @staticmethod
    def _parse_retry_after(value: Any) -> float | None:
        """解析 Retry-After 数字形式。"""

        # 转字符串并去除空白。
        text = str(value or "").strip()
        # 只处理纯数字秒数。
        if not text.isdigit():
            # HTTP 日期形式交给指数退避。
            return None
        # 返回秒数，调用方再做上限限制。
        return float(text)

    def _parse_response(self, data: dict[str, Any]) -> ModelResponse:
        """把 Chat Completions JSON 转换为内部响应。"""

        # choices 至少一条。
        choices = data.get("choices")
        # 空 choices 属于协议错误。
        if not isinstance(choices, list) or not choices:
            # 给出响应预览。
            raise ModelResponseError(
                "模型响应缺少 choices",
                details={"response_preview": json.dumps(data, ensure_ascii=False)[:500]},
            )
        # 取第一条 choice。
        first = choices[0] or {}
        # 取 message。
        message = first.get("message") or {}
        # content 可能是 None、字符串；部分服务返回分段数组。
        raw_content = message.get("content")
        # 分段数组时提取 text 字段。
        if isinstance(raw_content, list):
            # 兼容 [{"type":"text","text":"..."}] 结构。
            content = "".join(
                str(item.get("text", ""))
                for item in raw_content
                if isinstance(item, dict)
            )
        else:
            # 其他情况转为字符串或 None。
            content = str(raw_content) if raw_content is not None else None
        raw_reasoning = message.get("reasoning_content")
        reasoning_content = (
            str(raw_reasoning) if raw_reasoning is not None else None
        )
        empty_content_with_reasoning = bool(
            (content is None or not content.strip())
            and reasoning_content is not None
            and reasoning_content.strip()
        )
        if empty_content_with_reasoning:
            logger.info(
                "模型响应 content 为空但 reasoning_content 非空 provider={} model={} finish_reason={} empty_content_with_reasoning=True",
                self.provider_name,
                self.config.model,
                first.get("finish_reason"),
            )
        # 解析工具调用。
        raw_tool_calls = message.get("tool_calls") or []
        # 工具列表必须是数组。
        if not isinstance(raw_tool_calls, list):
            # 结构非法直接报错。
            raise ModelResponseError("模型 tool_calls 字段不是数组")
        # 逐条转换，单条格式错误不会拖垮其他调用。
        tool_calls: list[ToolCall] = []
        # 遍历原始工具调用。
        for item in raw_tool_calls:
            # 只处理字典。
            if not isinstance(item, dict):
                # 跳过非法项。
                continue
            # 使用统一转换方法解析 arguments JSON。
            tool_calls.append(ToolCall.from_openai_dict(item))
        # 解析 usage。
        usage_data = data.get("usage") or {}
        # 构造 TokenUsage；total 缺失时自动相加。
        prompt_tokens = int(usage_data.get("prompt_tokens") or 0)
        # 完成 token。
        completion_tokens = int(usage_data.get("completion_tokens") or 0)
        # total token。
        total_tokens = int(
            usage_data.get("total_tokens") or prompt_tokens + completion_tokens
        )
        # 返回统一模型。
        return ModelResponse(
            # 最终文本。
            content=content,
            # 推理内容。
            reasoning_content=reasoning_content,
            # 空 content 但有推理内容的诊断标记。
            empty_content_with_reasoning=empty_content_with_reasoning,
            # 工具调用。
            tool_calls=tool_calls,
            # 结束原因。
            finish_reason=first.get("finish_reason"),
            # token 用量。
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
            # 服务端实际模型名。
            model=str(data.get("model") or self.config.model),
            # 原始响应仅供调试。
            raw=data,
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """执行 SSE 流式调用并逐事件输出。"""

        # 构造流式请求体。
        payload = self._build_payload(request, stream=True)
        # 获取一条可用的流式响应。
        response = await self._open_stream_with_retries(payload)
        # 增量解码器解决 UTF-8 字符被 TCP chunk 切断的问题。
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        # 文本缓冲区。
        buffer = ""
        # 标记是否收到 DONE。
        done_sent = False
        # usage 默认空。
        usage = TokenUsage()
        # finish_reason 默认空。
        finish_reason: str | None = None
        try:
            # 逐块读取响应体。
            async for chunk in response.content.iter_any():
                # 解码增量字节。
                buffer += decoder.decode(chunk)
                # SSE 事件以换行分隔，可能一行中有多个 data。
                while "\n" in buffer:
                    # 拆分第一行。
                    line, buffer = buffer.split("\n", 1)
                    # 去掉 CR。
                    line = line.rstrip("\r")
                    # 注释心跳行以冒号开头。
                    if not line or line.startswith(":"):
                        # 继续下一行。
                        continue
                    # 只处理 data 字段。
                    if not line.startswith("data:"):
                        # event/id 等字段当前协议不需要。
                        continue
                    # 去掉 data: 前缀和空格。
                    data_text = line[5:].strip()
                    # [DONE] 表示流结束。
                    if data_text == "[DONE]":
                        # 发出 done 事件。
                        yield StreamEvent(
                            event_type="done",
                            finish_reason=finish_reason,
                            usage=usage,
                        )
                        # 标记已发送。
                        done_sent = True
                        # 跳出当前 while；外层继续读取直到连接关闭。
                        buffer = ""
                        # 停止处理剩余文本。
                        continue
                    # 尝试解析 JSON。
                    try:
                        event_data = json.loads(data_text)
                    except json.JSONDecodeError:
                        # 单个坏事件不应终止整个流，记录 warning 后跳过。
                        logger.warning("忽略无法解析的 SSE 数据: {}", data_text[:200])
                        # 处理下一行。
                        continue
                    # 解析 usage。
                    raw_usage = event_data.get("usage") or {}
                    # 只要出现 usage 就更新。
                    if raw_usage:
                        # 构造 TokenUsage。
                        usage = TokenUsage(
                            prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
                            completion_tokens=int(raw_usage.get("completion_tokens") or 0),
                            total_tokens=int(raw_usage.get("total_tokens") or 0),
                        )
                    # 读取 choices。
                    choices = event_data.get("choices") or []
                    # 部分 usage-only 事件没有 choices。
                    if not choices:
                        # 继续。
                        continue
                    # 第一条 choice。
                    first = choices[0] or {}
                    # finish_reason 可能只在最后一个 chunk 出现。
                    finish_reason = first.get("finish_reason") or finish_reason
                    # delta 是增量内容。
                    delta = first.get("delta") or {}
                    # 文本增量。
                    text_delta = delta.get("content")
                    # 只有非空文本才 yield。
                    if isinstance(text_delta, str) and text_delta:
                        # 发出文本事件。
                        yield StreamEvent(event_type="text_delta", text=text_delta)
                    # 推理内容增量。
                    reasoning_delta = delta.get("reasoning_content")
                    if isinstance(reasoning_delta, str) and reasoning_delta:
                        # 单独发送，避免推理链混入最终正文。
                        yield StreamEvent(
                            event_type="reasoning_delta",
                            text=reasoning_delta,
                        )
                    # 工具调用增量。
                    tool_delta = delta.get("tool_calls")
                    # 逐条透传原始结构，由调用方聚合。
                    if isinstance(tool_delta, list):
                        # 工具调用可能是多个，按数组顺序发送。
                        for item in tool_delta:
                            # 只接受字典。
                            if isinstance(item, dict):
                                # 发出工具增量。
                                yield StreamEvent(
                                    event_type="tool_call_delta",
                                    tool_call=item,
                                )
            # 连接关闭但服务端未发送 [DONE] 时补发 done，保证调用方结束。
            if not done_sent:
                # 补发 done 事件。
                yield StreamEvent(
                    event_type="done",
                    finish_reason=finish_reason,
                    usage=usage,
                )
        finally:
            # 无论正常结束还是异常，都释放底层响应连接。
            response.release()

    async def _open_stream_with_retries(
        self,
        payload: dict[str, Any],
    ) -> aiohttp.ClientResponse:
        """在流真正开始前对连接失败、429 和 5xx 做重试。"""

        # 总尝试次数。
        total_attempts = self.config.max_retries + 1
        # 逐次尝试。
        for attempt in range(1, total_attempts + 1):
            try:
                # 获取 Session。
                session = await self._get_session()
                # 发起流式 POST；返回响应对象由调用方管理生命周期。
                response = await session.post(
                    self.endpoint,
                    headers=self._headers(),
                    json=payload,
                )
                # 成功状态直接返回。
                if 200 <= response.status < 300:
                    # 返回未关闭的响应，供 SSE 读取。
                    return response
                # 非成功状态读取错误正文。
                text = await response.text()
                # 释放响应。
                response.release()
                # 判断是否可重试。
                retryable = response.status == 429 or 500 <= response.status <= 599
                # 构造错误。
                error: ModelError
                # 429 单独分类。
                if response.status == 429:
                    # 限流错误。
                    error = ModelRateLimitError(
                        "模型流式接口触发限流（429）",
                        details={"status_code": response.status, "body_preview": text[:500]},
                    )
                else:
                    # 其他 HTTP 错误。
                    error = ModelError(
                        f"模型流式接口返回 HTTP {response.status}",
                        details={
                            "status_code": response.status,
                            "body_preview": text[:500],
                            "retryable": retryable,
                        },
                    )
                # 不可重试或次数耗尽时抛出。
                if not retryable or attempt >= total_attempts:
                    # 结束。
                    raise error
                # 计算退避。
                delay = self._retry_policy.delay_for_attempt(attempt)
                # 日志。
                logger.warning(
                    "模型流式请求重试 status={} attempt={}/{} delay={:.2f}s",
                    response.status,
                    attempt,
                    total_attempts,
                    delay,
                )
                # 等待。
                await asyncio.sleep(delay)
            except (ModelError, ModelRateLimitError):
                # 已分类错误向上抛。
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                # 连接阶段失败可以重试，因为还没有消费任何 SSE 事件。
                if attempt >= total_attempts:
                    # 统一错误。
                    raise ModelError(
                        f"模型流式网络请求失败: {exc.__class__.__name__}",
                        details={"attempts": attempt},
                    ) from exc
                # 退避。
                delay = self._retry_policy.delay_for_attempt(attempt)
                # 日志。
                logger.warning(
                    "模型流式网络重试 exception={} attempt={}/{} delay={:.2f}s",
                    exc.__class__.__name__,
                    attempt,
                    total_attempts,
                    delay,
                )
                # 等待后重试。
                await asyncio.sleep(delay)
        # 静态兜底。
        raise ModelError("模型流式请求重试后仍失败")

    async def aggregate_stream(self, request: ModelRequest) -> ModelResponse:
        """把流式事件聚合为普通响应，便于测试和需要统一返回的调用方。"""

        # 文本片段。
        text_parts: list[str] = []
        # 推理内容片段。
        reasoning_parts: list[str] = []
        # 工具调用聚合表，key 是 index。
        tool_buffers: dict[int, dict[str, Any]] = {}
        # 最终 usage。
        usage = TokenUsage()
        # 最终结束原因。
        finish_reason: str | None = None
        # 消费全部事件。
        async for event in self.stream(request):
            # 文本直接累积。
            if event.event_type == "text_delta":
                # 保存片段。
                text_parts.append(event.text)
            elif event.event_type == "reasoning_delta":
                # 保存推理链片段，不混入 final content。
                reasoning_parts.append(event.text)
            # 聚合工具调用增量。
            elif event.event_type == "tool_call_delta" and event.tool_call:
                # index 缺省为 0。
                index = int(event.tool_call.get("index") or 0)
                # 取已有缓冲或创建。
                buffer = tool_buffers.setdefault(
                    index,
                    {"id": "", "name": "", "arguments": ""},
                )
                # 更新调用 ID。
                buffer["id"] = event.tool_call.get("id") or buffer["id"]
                # function 可能是分片对象。
                function = event.tool_call.get("function") or {}
                # 工具名可能只在第一片出现。
                buffer["name"] = function.get("name") or buffer["name"]
                # 参数 JSON 按片段拼接。
                buffer["arguments"] += str(function.get("arguments") or "")
            # done 事件携带最终状态。
            elif event.event_type == "done":
                # 保存 usage。
                usage = event.usage
                # 保存结束原因。
                finish_reason = event.finish_reason
        # 把聚合缓冲转成 ToolCall。
        tool_calls: list[ToolCall] = []
        # 按 index 排序，保持模型原始调用顺序。
        for index in sorted(tool_buffers):
            # 读取缓冲。
            buffer = tool_buffers[index]
            # 复用 ToolCall 解析逻辑。
            tool_calls.append(
                ToolCall.from_openai_dict(
                    {
                        # 调用 ID。
                        "id": buffer["id"] or f"stream-call-{index}",
                        # OpenAI function 结构。
                        "function": {
                            "name": buffer["name"],
                            "arguments": buffer["arguments"],
                        },
                    }
                )
            )
        content = "".join(text_parts) or None
        reasoning_content = "".join(reasoning_parts) or None
        empty_content_with_reasoning = bool(
            (content is None or not content.strip())
            and reasoning_content is not None
            and reasoning_content.strip()
        )
        if empty_content_with_reasoning:
            logger.info(
                "流式响应 content 为空但 reasoning_content 非空 provider={} model={} finish_reason={} empty_content_with_reasoning=True",
                self.provider_name,
                self.config.model,
                finish_reason,
            )
        # 返回统一响应。
        return ModelResponse(
            # 拼接文本；完全没有文本时为 None。
            content=content,
            # 推理链内容。
            reasoning_content=reasoning_content,
            # 空 content 但有推理内容的诊断标记。
            empty_content_with_reasoning=empty_content_with_reasoning,
            # 工具调用。
            tool_calls=tool_calls,
            # 结束原因。
            finish_reason=finish_reason,
            # token 用量。
            usage=usage,
            # 模型名。
            model=self.config.model,
        )

    async def close(self) -> None:
        """关闭内部 HTTP Session。"""

        # 只关闭由适配器创建的 Session。
        if self._session and not self._external_session and not self._session.closed:
            # 优雅关闭连接池。
            await self._session.close()
            await asyncio.sleep(0)

