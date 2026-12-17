"""搜索 HTTP 重试、熔断和限流实现。"""

import asyncio
import time

import aiohttp
from loguru import logger

from harness_agent.core.exceptions import WebSearchError, WebSearchRateLimitError
from harness_agent.utils.http import create_tcp_connector
from harness_agent.utils.retry import RetryPolicy

MAX_SEARCH_RESPONSE_BYTES = 1_000_000
MAX_EXTRACT_RESPONSE_BYTES = 4_000_000
_MAX_RETRY_DELAY_SECONDS = 3.0
_RETRY_AFTER_FAST_FAIL_SECONDS = 5.0
_AUTH_CIRCUIT_STATUSES = {401, 402, 403, 432}
_AUTH_CIRCUIT_COOLDOWN_SECONDS = 30 * 60


def _parse_retry_after(value: str | None) -> float | None:
    """解析 Retry-After 的纯数字秒数形式。"""

    text = (value or "").strip()
    if not text.isdigit():
        return None
    return float(text)


class _ClientSession:
    """搜索后端共享的惰性 aiohttp 连接池。"""

    def __init__(
        self,
        *,
        timeout_seconds: float,
        connector_limit: int = 8,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.connector_limit = connector_limit
        self._session: aiohttp.ClientSession | None = None
        self._lock = asyncio.Lock()

    async def get(self) -> aiohttp.ClientSession:
        """返回现有连接池；首次调用时完成创建。"""

        if self._session is not None and not self._session.closed:
            return self._session
        async with self._lock:
            if self._session is not None and not self._session.closed:
                return self._session
            self._session = aiohttp.ClientSession(
                connector=create_tcp_connector(
                    limit=self.connector_limit,
                    limit_per_host=max(1, min(4, self.connector_limit)),
                    ttl_dns_cache=60,
                ),
                timeout=aiohttp.ClientTimeout(total=self.timeout_seconds),
                trust_env=True,
            )
            return self._session

    async def close(self) -> None:
        """关闭由当前对象创建的连接池。"""

        if self._session is not None and not self._session.closed:
            await self._session.close()
            await asyncio.sleep(0)

    async def __aenter__(self) -> "_ClientSession":
        """作为异步上下文使用时创建会话。"""

        await self.get()
        return self

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        """退出异步上下文时关闭会话。"""

        await self.close()


class _BackendCircuit:
    """按 HTTP 状态维护单个搜索后端的进程内熔断状态。"""

    def __init__(self) -> None:
        self._auth_until = 0.0
        self._rate_limit_until = 0.0
        self._last_status: int | None = None

    def skip_reason(self) -> str | None:
        """返回应跳过该后端的原因；可用时返回 None。"""

        now = time.monotonic()
        if now < self._auth_until:
            return f"HTTP {self._last_status or 403} 熔断冷却中"
        if now < self._rate_limit_until:
            return "HTTP 429 限流冷却中"
        return None

    def ensure_available(self, backend_name: str) -> None:
        """后端处于熔断状态时直接抛出，不再发送 HTTP 请求。"""

        reason = self.skip_reason()
        if reason is not None:
            raise WebSearchError(
                f"{backend_name} {reason}",
                details={"backend_unavailable": reason},
            )

    def record_status(self, status: int, retry_after: float | None) -> None:
        """记录失败状态并设置对应冷却时间。"""

        self._last_status = status
        now = time.monotonic()
        if status in _AUTH_CIRCUIT_STATUSES:
            self._auth_until = now + _AUTH_CIRCUIT_COOLDOWN_SECONDS
            return
        if status == 429:
            cooldown = max(1.0, retry_after or _MAX_RETRY_DELAY_SECONDS)
            self._rate_limit_until = now + cooldown


async def _read_response_snippet(
    response: aiohttp.ClientResponse,
    *,
    max_chars: int = 200,
) -> str:
    """读取非成功响应正文的前 200 字符，便于定位限流或认证错误。"""

    chunks: list[bytes] = []
    total = 0
    async for chunk in response.content.iter_chunked(512):
        chunks.append(chunk)
        total += len(chunk)
        if total >= max_chars:
            break
    return b"".join(chunks)[:max_chars].decode("utf-8", errors="replace")


def _redact_values_from_text(text: str, values: tuple[str, ...]) -> str:
    """从响应摘要中移除 API Key 等敏感值。"""

    cleaned = text
    for value in values:
        if value:
            cleaned = cleaned.replace(value, "***REDACTED***")
    return cleaned


async def _get_with_retries(
    *,
    session: aiohttp.ClientSession,
    endpoint: str,
    backend_name: str,
    headers: dict[str, str],
    params: dict[str, str],
    max_response_bytes: int,
    retry_policy: RetryPolicy,
    redact_values: tuple[str, ...] = (),
    circuit: _BackendCircuit | None = None,
) -> tuple[bytes, str | None]:
    """发送 GET 搜索请求，对网络错误、429 和 5xx 做退避重试。"""

    total_attempts = retry_policy.max_retries + 1
    for attempt in range(1, total_attempts + 1):
        try:
            async with session.get(
                endpoint,
                params=params,
                headers=headers,
            ) as response:
                if 200 <= response.status < 300:
                    body = await response.read()
                    if len(body) > max_response_bytes:
                        raise WebSearchError(
                            f"{backend_name} 响应超过大小限制",
                            details={"max_bytes": max_response_bytes},
                        )
                    return body, response.charset

                snippet = _redact_values_from_text(
                    await _read_response_snippet(response),
                    redact_values,
                )
                retry_after = (
                    _parse_retry_after(response.headers.get("Retry-After"))
                    if response.status == 429
                    else None
                )
                if circuit is not None:
                    circuit.record_status(response.status, retry_after)

                if response.status == 429:
                    if retry_after is not None and retry_after > _RETRY_AFTER_FAST_FAIL_SECONDS:
                        logger.warning(
                            "{} 搜索触发长限流 status=429 retry_after={:.1f}s body={}",
                            backend_name,
                            retry_after,
                            snippet,
                        )
                        raise WebSearchRateLimitError(
                            (
                                f"{backend_name} 触发限流，等待时间过长 "
                                f"(Retry-After={retry_after:.1f}s)"
                            ),
                            details={
                                "status_code": 429,
                                "retry_after": retry_after,
                                "attempts": attempt,
                                "response_snippet": snippet,
                            },
                        )
                    if attempt >= total_attempts:
                        logger.warning(
                            "{} 搜索返回 HTTP 429 且重试已耗尽 body={}",
                            backend_name,
                            snippet,
                        )
                        raise WebSearchError(
                            f"{backend_name} 返回 HTTP 429",
                            details={
                                "status_code": 429,
                                "attempts": attempt,
                                "retryable": True,
                                "response_snippet": snippet,
                            },
                        )
                    delay = min(
                        _MAX_RETRY_DELAY_SECONDS,
                        retry_after
                        if retry_after is not None
                        else retry_policy.delay_for_attempt(attempt),
                    )
                    logger.warning(
                        "{} 搜索重试 status=429 attempt={}/{} delay={:.2f}s body={}",
                        backend_name,
                        attempt,
                        total_attempts,
                        delay,
                        snippet,
                    )
                    await asyncio.sleep(delay)
                    continue

                retryable = 500 <= response.status <= 599
                if not retryable or attempt >= total_attempts:
                    logger.warning(
                        "{} 搜索返回 HTTP {} body={}",
                        backend_name,
                        response.status,
                        snippet,
                    )
                    raise WebSearchError(
                        f"{backend_name} 返回 HTTP {response.status}",
                        details={
                            "status_code": response.status,
                            "attempts": attempt,
                            "retryable": retryable,
                            "response_snippet": snippet,
                        },
                    )
                delay = min(
                    _MAX_RETRY_DELAY_SECONDS,
                    retry_policy.delay_for_attempt(attempt),
                )
                logger.warning(
                    "{} 搜索重试 status={} attempt={}/{} delay={:.2f}s body={}",
                    backend_name,
                    response.status,
                    attempt,
                    total_attempts,
                    delay,
                    snippet,
                )
                await asyncio.sleep(delay)
        except WebSearchError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            if attempt >= total_attempts:
                raise WebSearchError(
                    f"{backend_name} 请求失败: {exc.__class__.__name__}",
                    details={
                        "exception_type": exc.__class__.__name__,
                        "attempts": attempt,
                    },
                ) from exc
            delay = min(
                _MAX_RETRY_DELAY_SECONDS,
                retry_policy.delay_for_attempt(attempt),
            )
            logger.warning(
                "{} 搜索网络重试 exception={} attempt={}/{} delay={:.2f}s",
                backend_name,
                exc.__class__.__name__,
                attempt,
                total_attempts,
                delay,
            )
            await asyncio.sleep(delay)
    raise WebSearchError(f"{backend_name} 请求重试后仍失败")


async def _post_with_retries(
    *,
    session: aiohttp.ClientSession,
    endpoint: str,
    backend_name: str,
    headers: dict[str, str],
    max_response_bytes: int,
    retry_policy: RetryPolicy,
    form_data: dict[str, str] | None = None,
    json_payload: dict[str, object] | None = None,
    redact_values: tuple[str, ...] = (),
    circuit: _BackendCircuit | None = None,
) -> tuple[bytes, str | None]:
    """发送搜索请求，对网络错误、429 和 5xx 做退避重试。"""

    total_attempts = retry_policy.max_retries + 1
    for attempt in range(1, total_attempts + 1):
        try:
            async with session.post(
                endpoint,
                data=form_data,
                json=json_payload,
                headers=headers,
            ) as response:
                if 200 <= response.status < 300:
                    if (
                        response.content_length is not None
                        and response.content_length > max_response_bytes
                    ):
                        raise WebSearchError(
                            f"{backend_name} 响应超过大小限制",
                            details={"max_bytes": max_response_bytes},
                        )
                    chunks: list[bytes] = []
                    total_bytes = 0
                    async for chunk in response.content.iter_chunked(65536):
                        total_bytes += len(chunk)
                        if total_bytes > max_response_bytes:
                            raise WebSearchError(
                                f"{backend_name} 响应超过大小限制",
                                details={"max_bytes": max_response_bytes},
                            )
                        chunks.append(chunk)
                    return b"".join(chunks), response.charset

                snippet = _redact_values_from_text(
                    await _read_response_snippet(response),
                    redact_values,
                )
                retry_after = (
                    _parse_retry_after(response.headers.get("Retry-After"))
                    if response.status == 429
                    else None
                )
                if circuit is not None:
                    circuit.record_status(response.status, retry_after)

                if response.status == 429:
                    if retry_after is not None and retry_after > _RETRY_AFTER_FAST_FAIL_SECONDS:
                        logger.warning(
                            "{} 搜索触发长限流 status=429 retry_after={:.1f}s body={}",
                            backend_name,
                            retry_after,
                            snippet,
                        )
                        raise WebSearchRateLimitError(
                            (
                                f"{backend_name} 触发限流，等待时间过长 "
                                f"(Retry-After={retry_after:.1f}s)"
                            ),
                            details={
                                "status_code": 429,
                                "retry_after": retry_after,
                                "attempts": attempt,
                                "response_snippet": snippet,
                            },
                        )
                    if attempt >= total_attempts:
                        logger.warning(
                            "{} 搜索返回 HTTP 429 且重试已耗尽 body={}",
                            backend_name,
                            snippet,
                        )
                        raise WebSearchError(
                            f"{backend_name} 返回 HTTP 429",
                            details={
                                "status_code": 429,
                                "attempts": attempt,
                                "retryable": True,
                                "response_snippet": snippet,
                            },
                        )
                    delay = min(
                        _MAX_RETRY_DELAY_SECONDS,
                        retry_after
                        if retry_after is not None
                        else retry_policy.delay_for_attempt(attempt),
                    )
                    logger.warning(
                        "{} 搜索重试 status=429 attempt={}/{} delay={:.2f}s body={}",
                        backend_name,
                        attempt,
                        total_attempts,
                        delay,
                        snippet,
                    )
                    await asyncio.sleep(delay)
                    continue

                retryable = 500 <= response.status <= 599
                if not retryable or attempt >= total_attempts:
                    logger.warning(
                        "{} 搜索返回 HTTP {} body={}",
                        backend_name,
                        response.status,
                        snippet,
                    )
                    raise WebSearchError(
                        f"{backend_name} 返回 HTTP {response.status}",
                        details={
                            "status_code": response.status,
                            "attempts": attempt,
                            "retryable": retryable,
                            "response_snippet": snippet,
                        },
                    )
                delay = min(
                    _MAX_RETRY_DELAY_SECONDS,
                    retry_policy.delay_for_attempt(attempt),
                )
                logger.warning(
                    "{} 搜索重试 status={} attempt={}/{} delay={:.2f}s body={}",
                    backend_name,
                    response.status,
                    attempt,
                    total_attempts,
                    delay,
                    snippet,
                )
                await asyncio.sleep(delay)
        except WebSearchError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            if attempt >= total_attempts:
                raise WebSearchError(
                    f"{backend_name} 请求失败: {exc.__class__.__name__}",
                    details={
                        "exception_type": exc.__class__.__name__,
                        "attempts": attempt,
                    },
                ) from exc
            delay = min(
                _MAX_RETRY_DELAY_SECONDS,
                retry_policy.delay_for_attempt(attempt),
            )
            logger.warning(
                "{} 搜索网络重试 exception={} attempt={}/{} delay={:.2f}s",
                backend_name,
                exc.__class__.__name__,
                attempt,
                total_attempts,
                delay,
            )
            await asyncio.sleep(delay)
    raise WebSearchError(f"{backend_name} 请求重试后仍失败")
