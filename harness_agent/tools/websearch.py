"""搜索后端和多源结果融合。"""

import asyncio
import base64
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Literal, Protocol
from urllib.parse import parse_qs, parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import aiohttp
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from harness_agent.core.exceptions import WebSearchError, WebSearchRateLimitError
from harness_agent.utils.html_extract import extract_focused_markdown
from harness_agent.utils.http import create_tcp_connector
from harness_agent.utils.retry import RetryPolicy

DUCKDUCKGO_HTML_URL = "https://html.duckduckgo.com/html/"
BING_SEARCH_URL = "https://cn.bing.com/search"
FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"
FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"
MAX_SEARCH_RESPONSE_BYTES = 1_000_000
MAX_EXTRACT_RESPONSE_BYTES = 4_000_000
SearchTimeRange = Literal["day", "week", "month", "year"]
_MAX_RETRY_DELAY_SECONDS = 3.0
_RETRY_AFTER_FAST_FAIL_SECONDS = 5.0
_AUTH_CIRCUIT_STATUSES = {401, 402, 403, 432}
_AUTH_CIRCUIT_COOLDOWN_SECONDS = 30 * 60
_FIRECRAWL_TIME_RANGE_TBS = {
    "day": "qdr:d",
    "week": "qdr:w",
    "month": "qdr:m",
    "year": "qdr:y",
}


class WebSearchResult(BaseModel):
    """返回给 Agent 的搜索结果。"""

    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    snippet: str = ""
    published_date: str = ""
    sources: list[str] = Field(default_factory=list)


class WebSearchResponse(BaseModel):
    """多后端搜索结果和各后端执行状态。"""

    model_config = ConfigDict(extra="forbid")

    results: list[WebSearchResult]
    searched_queries: list[str] = Field(default_factory=list)
    successful_backends: list[str]
    failed_backends: dict[str, str] = Field(default_factory=dict)
    failed_queries: dict[str, str] = Field(default_factory=dict)
    # 本次结果是否来自进程内缓存。
    cached: bool = False


class SearchBackend(Protocol):
    """统一的搜索后端接口。"""

    name: str

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        time_range: SearchTimeRange | None = None,
    ) -> list[WebSearchResult]:
        """执行一次搜索并按相关性返回结果。"""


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


@dataclass(slots=True)
class _RankedResult:
    result: WebSearchResult
    score: float
    order: int
    sources: set[str] = field(default_factory=set)


def _search_error_summary(error: BaseException) -> str:
    if not isinstance(error, WebSearchError):
        return error.__class__.__name__
    status_code = error.details.get("status_code")
    if isinstance(status_code, int):
        return f"{error.__class__.__name__} (HTTP {status_code})"
    cause_type = error.details.get("exception_type")
    if isinstance(cause_type, str):
        return f"{error.__class__.__name__} ({cause_type})"
    return error.__class__.__name__


def _parse_retry_after(value: str | None) -> float | None:
    """解析 Retry-After 的纯数字秒数形式。"""

    text = (value or "").strip()
    if not text.isdigit():
        return None
    return float(text)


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


class _DuckDuckGoParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[WebSearchResult] = []
        self._current: dict[str, str] | None = None
        self._capture: tuple[str, str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        if tag == "a" and "result__a" in classes:
            self._save_result()
            self._current = {
                "url": attributes.get("href") or "",
                "title": "",
                "snippet": "",
            }
            self._capture = ("title", tag)
        elif self._current is not None and "result__snippet" in classes:
            self._capture = ("snippet", tag)

    def handle_data(self, data: str) -> None:
        if self._current is not None and self._capture is not None:
            field, _ = self._capture
            self._current[field] += data

    def handle_endtag(self, tag: str) -> None:
        if self._capture is not None and tag == self._capture[1]:
            self._capture = None

    def close(self) -> None:
        super().close()
        self._save_result()

    def _save_result(self) -> None:
        if self._current is None:
            return

        title = " ".join(self._current["title"].split())
        snippet = " ".join(self._current["snippet"].split())
        url = _resolve_result_url(self._current["url"])
        if title and url and not any(item.url == url for item in self.results):
            self.results.append(
                WebSearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    sources=["duckduckgo"],
                )
            )
        self._current = None
        self._capture = None


def _resolve_result_url(href: str, *, allow_relative: bool = True) -> str | None:
    if not href:
        return None

    try:
        if not allow_relative:
            candidate = urlsplit(href)
            if candidate.scheme not in {"http", "https"} or not candidate.hostname:
                return None
        url = urljoin(DUCKDUCKGO_HTML_URL, href)
        parsed = urlsplit(url)
        hostname = (parsed.hostname or "").lower()
        if (
            hostname == "duckduckgo.com" or hostname.endswith(".duckduckgo.com")
        ) and parsed.path == "/l/":
            target = parse_qs(parsed.query).get("uddg", [])
            if target:
                url = target[0]
                parsed = urlsplit(url)

        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
    except ValueError:
        return None
    return url


def parse_duckduckgo_html(html: str, *, limit: int = 5) -> list[WebSearchResult]:
    """从 DuckDuckGo HTML 页面解析不重复的 HTTP(S) 结果链接。"""

    parser = _DuckDuckGoParser()
    parser.feed(html)
    parser.close()
    return parser.results[:limit]


class DuckDuckGoSearch:
    """无需额外 API Key 的 DuckDuckGo HTML 搜索客户端。"""

    name = "duckduckgo"

    def __init__(
        self,
        *,
        endpoint: str = DUCKDUCKGO_HTML_URL,
        timeout_seconds: float = 15.0,
        max_response_bytes: int = 1_000_000,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.5,
    ) -> None:
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self._retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay_seconds=retry_base_delay_seconds,
            max_delay_seconds=_MAX_RETRY_DELAY_SECONDS,
            jitter_ratio=0.2,
        )
        self._client = _ClientSession(
            timeout_seconds=timeout_seconds,
            connector_limit=4,
        )
        self._circuit = _BackendCircuit()

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        time_range: SearchTimeRange | None = None,
    ) -> list[WebSearchResult]:
        normalized_query = _validate_search_request(query, limit, time_range)
        self._circuit.ensure_available("DuckDuckGo")

        date_filter = {
            "day": "d",
            "week": "w",
            "month": "m",
            "year": "y",
        }
        form_data = {"q": normalized_query}
        if time_range is not None:
            form_data["df"] = date_filter[time_range]
        session = await self._client.get()
        body, charset = await _post_with_retries(
            session=session,
            endpoint=self.endpoint,
            backend_name="DuckDuckGo",
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (compatible; DeepSeekHarnessLite/0.1; "
                    "+https://duckduckgo.com)"
                ),
                "Accept": "text/html",
            },
            form_data=form_data,
            max_response_bytes=self.max_response_bytes,
            retry_policy=self._retry_policy,
            circuit=self._circuit,
        )
        html = body.decode(charset or "utf-8", errors="replace")

        return parse_duckduckgo_html(html, limit=limit)

    async def close(self) -> None:
        """关闭共享连接池。"""

        await self._client.close()


def _resolve_bing_url(href: str) -> str | None:
    """解析 Bing 结果链接，并还原 ck/a 重定向地址。"""

    if not href:
        return None
    try:
        url = urljoin(BING_SEARCH_URL, href)
        parsed = urlsplit(url)
        if (
            (parsed.hostname or "").lower().endswith("bing.com")
            and parsed.path.startswith("/ck/a")
        ):
            target = parse_qs(parsed.query).get("u", [""])[0]
            if target.startswith("a1"):
                target = target[2:]
            if target:
                padded = target + "=" * (-len(target) % 4)
                decoded = base64.urlsafe_b64decode(padded).decode("utf-8")
                decoded_url = urlsplit(decoded)
                if decoded_url.scheme in {"http", "https"} and decoded_url.hostname:
                    url = decoded
                    parsed = decoded_url
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        return url
    except (ValueError, UnicodeDecodeError, base64.binascii.Error):
        return None


class _BingParser(HTMLParser):
    """从 Bing 搜索结果页提取标题、链接和摘要。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[WebSearchResult] = []
        self._current: dict[str, str] | None = None
        self._capture_title = False
        self._capture_snippet = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        if tag == "li" and "b_algo" in classes:
            self._save_result()
            self._current = {"url": "", "title": "", "snippet": ""}
            return
        if self._current is None:
            return
        if tag == "a" and not self._current["url"]:
            self._current["url"] = attributes.get("href") or ""
            self._capture_title = True
        elif tag == "p" and self._current["title"]:
            self._capture_snippet = True

    def handle_data(self, data: str) -> None:
        if self._current is None:
            return
        if self._capture_title:
            self._current["title"] += data
        elif self._capture_snippet:
            self._current["snippet"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._capture_title = False
        elif tag == "p":
            self._capture_snippet = False

    def close(self) -> None:
        super().close()
        self._save_result()

    def _save_result(self) -> None:
        if self._current is None:
            return
        title = " ".join(self._current["title"].split())
        title = re.sub(
            r"^(?:[a-z0-9-]+\.)+[a-z]{2,}(?:https?://\S+)?\s*",
            "",
            title,
            flags=re.IGNORECASE,
        ).strip()
        snippet = " ".join(self._current["snippet"].split())
        url = _resolve_bing_url(self._current["url"])
        if title and url and not any(item.url == url for item in self.results):
            self.results.append(
                WebSearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    sources=["bing"],
                )
            )
        self._current = None
        self._capture_title = False
        self._capture_snippet = False


def parse_bing_html(html: str, *, limit: int = 5) -> list[WebSearchResult]:
    """解析 Bing 搜索结果页。"""

    parser = _BingParser()
    parser.feed(html)
    parser.close()
    return parser.results[:limit]


class BingSearch:
    """无需额外 API Key 的 Bing HTML 搜索客户端。"""

    name = "bing"

    def __init__(
        self,
        *,
        endpoint: str = BING_SEARCH_URL,
        timeout_seconds: float = 15.0,
        max_response_bytes: int = 2_000_000,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.5,
    ) -> None:
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self._retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay_seconds=retry_base_delay_seconds,
            max_delay_seconds=_MAX_RETRY_DELAY_SECONDS,
            jitter_ratio=0.2,
        )
        self._client = _ClientSession(
            timeout_seconds=timeout_seconds,
            connector_limit=4,
        )
        self._circuit = _BackendCircuit()

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        time_range: SearchTimeRange | None = None,
    ) -> list[WebSearchResult]:
        normalized_query = _validate_search_request(query, limit, time_range)
        self._circuit.ensure_available("Bing")
        session = await self._client.get()
        body, charset = await _get_with_retries(
            session=session,
            endpoint=self.endpoint,
            backend_name="Bing",
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
            },
            params={"q": normalized_query},
            max_response_bytes=self.max_response_bytes,
            retry_policy=self._retry_policy,
            circuit=self._circuit,
        )
        return parse_bing_html(
            body.decode(charset or "utf-8", errors="replace"),
            limit=limit,
        )

    async def close(self) -> None:
        """关闭共享连接池。"""

        await self._client.close()


_IMAGE_ONLY_LINE_RE = re.compile(
    r"^\s*(?:!\[[^\]]*\]\([^)]+\)|\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\))\s*$"
)
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]+\)")
_INVALID_PAGE_KEYWORDS = (
    "page not found",
    "404 not found",
    "404 error",
    "安全验证",
    "access denied",
    "just a moment",
    "checking your browser",
    "请开启javascript",
    "请启用javascript",
)


def _clean_extracted_markdown(text: str) -> str:
    """清理提取正文中的纯图片占位行与顶部连续导航链接菜单。"""

    kept_lines: list[str] = []
    for line in text.splitlines():
        if _IMAGE_ONLY_LINE_RE.match(line):
            continue
        links = _MARKDOWN_LINK_RE.findall(line)
        if len(links) >= 4:
            residual = _MARKDOWN_LINK_RE.sub("", line)
            residual_text = re.sub(r"[\s|*•·\-_/\\[\]()]+", "", residual)
            if len(residual_text) < 15:
                continue
        kept_lines.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()


def _looks_like_invalid_extracted_page(title: str, markdown: str) -> bool:
    """识别 404 错误页或安全验证拦截页，防止污染模型上下文。"""

    title_lower = title.strip().lower()
    if any(
        token in title_lower
        for token in ("page not found", "404", "安全验证", "access denied")
    ):
        return True
    head_lower = f"{title}\n{markdown[:350]}".lower()
    return len(markdown) < 1500 and any(
        keyword in head_lower for keyword in _INVALID_PAGE_KEYWORDS
    )


class FirecrawlSearch:
    """Firecrawl Search API 搜索客户端。"""

    name = "firecrawl"

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = FIRECRAWL_SEARCH_URL,
        timeout_seconds: float = 20.0,
        max_response_bytes: int = MAX_SEARCH_RESPONSE_BYTES,
        max_retries: int = 1,
        retry_base_delay_seconds: float = 0.5,
        concurrency: int = 1,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Firecrawl API Key 不能为空")
        if concurrency not in {1, 2}:
            raise ValueError("Firecrawl 搜索并发度只能是 1 或 2")
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self._semaphore = asyncio.Semaphore(concurrency)
        self._retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay_seconds=retry_base_delay_seconds,
            max_delay_seconds=_MAX_RETRY_DELAY_SECONDS,
            jitter_ratio=0.2,
        )
        self._client = _ClientSession(
            timeout_seconds=timeout_seconds,
            connector_limit=max(2, concurrency + 1),
        )
        self._circuit = _BackendCircuit()

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        time_range: SearchTimeRange | None = None,
    ) -> list[WebSearchResult]:
        normalized_query = _validate_search_request(query, limit, time_range)
        request_payload: dict[str, object] = {
            "query": normalized_query,
            "limit": limit,
            "sources": ["web"],
        }
        if time_range is not None:
            request_payload["tbs"] = _FIRECRAWL_TIME_RANGE_TBS[time_range]
        async with self._semaphore:
            self._circuit.ensure_available("Firecrawl")
            session = await self._client.get()
            body, _ = await _post_with_retries(
                session=session,
                endpoint=self.endpoint,
                backend_name="Firecrawl",
                headers={
                    "Accept": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                json_payload=request_payload,
                max_response_bytes=self.max_response_bytes,
                retry_policy=self._retry_policy,
                redact_values=(self.api_key,),
                circuit=self._circuit,
            )
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WebSearchError("Firecrawl 返回了无效 JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
            raise WebSearchError("Firecrawl 响应缺少 data")
        web_results = payload["data"].get("web")
        if not isinstance(web_results, list):
            raise WebSearchError("Firecrawl 响应缺少 web 结果")

        results: list[WebSearchResult] = []
        seen_urls: set[str] = set()
        for item in web_results:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            url = _resolve_result_url(
                str(item.get("url") or ""),
                allow_relative=False,
            )
            if not isinstance(title, str) or not title.strip() or url is None:
                continue
            key = _canonical_url(url)
            if key in seen_urls:
                continue
            seen_urls.add(key)
            results.append(
                WebSearchResult(
                    title=" ".join(title.split()),
                    url=url,
                    snippet=str(item.get("description") or "").strip(),
                    sources=[self.name],
                )
            )
            if len(results) >= limit:
                break
        return results

    async def close(self) -> None:
        """关闭共享连接池。"""

        await self._client.close()


class FirecrawlExtractor:
    """基于 Firecrawl Scrape API 的网页正文回退提取器。"""

    name = "firecrawl"

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = FIRECRAWL_SCRAPE_URL,
        timeout_seconds: float = 20.0,
        max_response_bytes: int = MAX_EXTRACT_RESPONSE_BYTES,
        max_retries: int = 1,
        retry_base_delay_seconds: float = 0.5,
        cache_ttl_seconds: float = 300.0,
        cache_size: int = 64,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Firecrawl API Key 不能为空")
        if cache_ttl_seconds < 0 or cache_size < 0:
            raise ValueError("提取缓存参数不能为负数")
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self.cache_ttl_seconds = cache_ttl_seconds
        self.cache_size = cache_size
        self._cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay_seconds=retry_base_delay_seconds,
            max_delay_seconds=_MAX_RETRY_DELAY_SECONDS,
            jitter_ratio=0.2,
        )
        self._client = _ClientSession(
            timeout_seconds=timeout_seconds,
            connector_limit=4,
        )
        self._circuit = _BackendCircuit()

    def _cache_get(self, url: str) -> dict[str, Any] | None:
        if self.cache_ttl_seconds <= 0 or self.cache_size <= 0:
            return None
        item = self._cache.get(url)
        if item is None:
            return None
        stored_at, payload = item
        if time.monotonic() - stored_at > self.cache_ttl_seconds:
            del self._cache[url]
            return None
        self._cache.move_to_end(url)
        return dict(payload)

    def _cache_put(self, url: str, payload: dict[str, Any]) -> None:
        if self.cache_ttl_seconds <= 0 or self.cache_size <= 0:
            return
        self._cache[url] = (time.monotonic(), dict(payload))
        self._cache.move_to_end(url)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    async def extract(
        self,
        url: str,
        *,
        max_chars: int = 12000,
        focus: str | None = None,
    ) -> dict[str, Any] | None:
        """提取页面正文；失败或无有效正文时返回 None。"""

        cached = self._cache_get(url)
        if cached is not None:
            markdown, truncated = extract_focused_markdown(
                str(cached.get("markdown") or ""),
                focus,
                max_chars,
            )
            return {
                "url": str(cached.get("url") or url),
                "title": str(cached.get("title") or ""),
                "markdown": markdown,
                "truncated": truncated,
                "cached": True,
                "fallback": "firecrawl_scrape",
            }

        request_payload = {
            "url": url,
            "formats": ["markdown"],
            "onlyMainContent": True,
        }
        try:
            self._circuit.ensure_available("FirecrawlScrape")
            session = await self._client.get()
            body, _ = await _post_with_retries(
                session=session,
                endpoint=self.endpoint,
                backend_name="FirecrawlScrape",
                headers={
                    "Accept": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                json_payload=request_payload,
                max_response_bytes=self.max_response_bytes,
                retry_policy=self._retry_policy,
                redact_values=(self.api_key,),
                circuit=self._circuit,
            )
            payload = json.loads(body)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Firecrawl 提取失败 url={} error={}", url, exc)
            return None

        if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
            logger.warning("Firecrawl 响应缺少 data url={}", url)
            return None
        data = payload["data"]
        markdown = data.get("markdown")
        if not isinstance(markdown, str) or not markdown.strip():
            return None
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        markdown, truncated = extract_focused_markdown(
            markdown,
            focus,
            max_chars,
        )
        result = {
            "url": str(data.get("url") or url),
            "title": str(metadata.get("title") or ""),
            "markdown": markdown,
            "truncated": truncated,
            "cached": False,
            "fallback": "firecrawl_scrape",
        }
        self._cache_put(url, result)
        return result

    async def close(self) -> None:
        """关闭共享连接池。"""

        await self._client.close()


class TavilySearch:
    """Tavily JSON 搜索客户端。"""

    name = "tavily"

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = TAVILY_SEARCH_URL,
        search_depth: Literal["basic", "advanced"] = "advanced",
        chunks_per_source: int = 3,
        timeout_seconds: float = 15.0,
        max_response_bytes: int = MAX_SEARCH_RESPONSE_BYTES,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.5,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Tavily API Key 不能为空")
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.search_depth = search_depth
        self.chunks_per_source = max(1, min(5, int(chunks_per_source)))
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self._retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay_seconds=retry_base_delay_seconds,
            max_delay_seconds=_MAX_RETRY_DELAY_SECONDS,
            jitter_ratio=0.2,
        )
        self._client = _ClientSession(
            timeout_seconds=timeout_seconds,
            connector_limit=5,
        )
        self._circuit = _BackendCircuit()

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        time_range: SearchTimeRange | None = None,
        search_depth: Literal["basic", "advanced"] | None = None,
    ) -> list[WebSearchResult]:
        normalized_query = _validate_search_request(query, limit, time_range)
        self._circuit.ensure_available("Tavily")
        depth = search_depth or self.search_depth
        request_payload: dict[str, object] = {
            "api_key": self.api_key,
            "query": normalized_query,
            "search_depth": depth,
            "max_results": limit,
        }
        if depth == "advanced":
            request_payload["chunks_per_source"] = self.chunks_per_source
        if time_range is not None:
            request_payload["time_range"] = time_range
        session = await self._client.get()
        body, _ = await _post_with_retries(
            session=session,
            endpoint=self.endpoint,
            backend_name="Tavily",
            headers={"Accept": "application/json"},
            json_payload=request_payload,
            max_response_bytes=self.max_response_bytes,
            retry_policy=self._retry_policy,
            redact_values=(self.api_key,),
            circuit=self._circuit,
        )

        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WebSearchError("Tavily 返回了无效 JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise WebSearchError("Tavily 响应缺少 results 数组")

        logger.debug("Tavily 搜索完成 depth={} query={}", depth, normalized_query[:60])
        results: list[WebSearchResult] = []
        seen_urls: set[str] = set()
        for item in payload["results"]:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            url = _resolve_result_url(
                str(item.get("url") or ""),
                allow_relative=False,
            )
            snippet = item.get("content")
            published_date = item.get("published_date")
            if not isinstance(title, str) or not title.strip() or url is None:
                continue
            key = _canonical_url(url)
            if key in seen_urls:
                continue
            seen_urls.add(key)
            results.append(
                WebSearchResult(
                    title=" ".join(title.split()),
                    url=url,
                    snippet=" ".join(snippet.split()) if isinstance(snippet, str) else "",
                    published_date=(
                        " ".join(published_date.split())
                        if isinstance(published_date, str)
                        else ""
                    ),
                    sources=[self.name],
                )
            )
            if len(results) >= limit:
                break
        return results

    async def close(self) -> None:
        """关闭共享连接池。"""

        await self._client.close()


class TavilyExtractor:
    """基于 Tavily Extract API 的网页正文回退提取器。"""

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = TAVILY_EXTRACT_URL,
        timeout_seconds: float = 20.0,
        max_response_bytes: int = MAX_EXTRACT_RESPONSE_BYTES,
        max_retries: int = 1,
        retry_base_delay_seconds: float = 0.5,
        cache_ttl_seconds: float = 300.0,
        cache_size: int = 64,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Tavily API Key 不能为空")
        if cache_ttl_seconds < 0 or cache_size < 0:
            raise ValueError("提取缓存参数不能为负数")
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self.cache_ttl_seconds = cache_ttl_seconds
        self.cache_size = cache_size
        self._cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay_seconds=retry_base_delay_seconds,
            max_delay_seconds=_MAX_RETRY_DELAY_SECONDS,
            jitter_ratio=0.2,
        )
        self._client = _ClientSession(
            timeout_seconds=timeout_seconds,
            connector_limit=5,
        )
        self._circuit = _BackendCircuit()

    @staticmethod
    def _truncate_markdown(
        text: str,
        max_chars: int,
        focus: str | None = None,
    ) -> tuple[str, bool]:
        """按焦点关键词窗口或段落边界截断提取文本，避免超过模型上下文预算。"""

        return extract_focused_markdown(text, focus, max_chars)

    def _cache_get(self, url: str) -> dict[str, Any] | None:
        if self.cache_ttl_seconds <= 0 or self.cache_size <= 0:
            return None
        item = self._cache.get(url)
        if item is None:
            return None
        stored_at, payload = item
        if time.monotonic() - stored_at > self.cache_ttl_seconds:
            del self._cache[url]
            return None
        self._cache.move_to_end(url)
        return dict(payload)

    def _cache_put(self, url: str, payload: dict[str, Any]) -> None:
        if self.cache_ttl_seconds <= 0 or self.cache_size <= 0:
            return
        self._cache[url] = (time.monotonic(), dict(payload))
        self._cache.move_to_end(url)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    async def extract(
        self,
        url: str,
        *,
        max_chars: int = 12000,
        focus: str | None = None,
    ) -> dict[str, Any] | None:
        """提取指定 URL 的清洗正文；失败或无有效正文时返回 None。"""

        cached = self._cache_get(url)
        if cached is not None:
            markdown, truncated = self._truncate_markdown(
                str(cached.get("markdown") or ""),
                max_chars,
                focus,
            )
            return {
                "url": str(cached.get("url") or url),
                "title": str(cached.get("title") or ""),
                "markdown": markdown,
                "truncated": truncated,
                "cached": True,
            }

        request_payload: dict[str, object] = {
            "api_key": self.api_key,
            "urls": [url],
            "extract_depth": "advanced",
            "format": "markdown",
        }
        try:
            self._circuit.ensure_available("TavilyExtract")
            session = await self._client.get()
            body, _ = await _post_with_retries(
                session=session,
                endpoint=self.endpoint,
                backend_name="TavilyExtract",
                headers={"Accept": "application/json"},
                json_payload=request_payload,
                max_response_bytes=self.max_response_bytes,
                retry_policy=self._retry_policy,
                redact_values=(self.api_key,),
                circuit=self._circuit,
            )
            payload = json.loads(body)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Tavily Extract 提取失败 url={} error={}", url, exc)
            return None

        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            logger.warning("Tavily Extract 响应缺少 results 数组 url={}", url)
            return None

        for item in payload["results"]:
            if not isinstance(item, dict):
                continue
            raw_content = item.get("raw_content")
            if not isinstance(raw_content, str):
                continue
            title = " ".join(str(item.get("title") or "").split())
            cleaned = _clean_extracted_markdown(raw_content)
            if not cleaned:
                continue
            if _looks_like_invalid_extracted_page(title, cleaned):
                logger.info(
                    "Tavily Extract 返回错误页或验证页，已忽略 url={} title={}",
                    url,
                    title,
                )
                return None
            extracted_item = {
                "url": str(item.get("url") or url),
                "title": title,
                "markdown": cleaned,
            }
            self._cache_put(url, extracted_item)
            markdown, truncated = self._truncate_markdown(cleaned, max_chars, focus)
            return {
                "url": extracted_item["url"],
                "title": extracted_item["title"],
                "markdown": markdown,
                "truncated": truncated,
                "cached": False,
            }
        return None

    async def close(self) -> None:
        """关闭共享连接池。"""

        await self._client.close()


class MultiBackendSearch:
    """并发查询多个搜索后端，并用 Reciprocal Rank Fusion 合并结果。"""

    def __init__(
        self,
        backends: list[SearchBackend],
        *,
        rrf_k: int = 60,
        cache_ttl_seconds: float = 300.0,
        cache_size: int = 128,
        max_per_domain: int = 2,
    ) -> None:
        if not backends:
            raise ValueError("至少需要配置一个搜索后端")
        names = [backend.name for backend in backends]
        if len(set(names)) != len(names):
            raise ValueError("搜索后端名称不能重复")
        if rrf_k < 1:
            raise ValueError("rrf_k 必须大于 0")
        if cache_ttl_seconds < 0 or cache_size < 0:
            raise ValueError("搜索缓存参数不能为负数")
        if max_per_domain < 1:
            raise ValueError("max_per_domain 必须大于 0")
        self.backends = backends
        self.rrf_k = rrf_k
        self.cache_ttl_seconds = cache_ttl_seconds
        self.cache_size = cache_size
        self.max_per_domain = max_per_domain
        self._cache: OrderedDict[str, tuple[float, WebSearchResponse]] = OrderedDict()

    def _cache_key(
        self,
        queries: list[str],
        limit: int,
        time_range: SearchTimeRange | None,
    ) -> str:
        """用规范化查询和参数生成稳定缓存键。"""

        normalized = "|".join(" ".join(query.split()).casefold() for query in queries)
        return f"{normalized}|limit={limit}|range={time_range}"

    def _cache_get(self, key: str) -> WebSearchResponse | None:
        """读取未过期的缓存结果。"""

        if self.cache_ttl_seconds <= 0 or self.cache_size <= 0:
            return None
        item = self._cache.get(key)
        if item is None:
            return None
        stored_at, response = item
        if time.monotonic() - stored_at > self.cache_ttl_seconds:
            del self._cache[key]
            return None
        self._cache.move_to_end(key)
        return response.model_copy(deep=True)

    def _cache_put(self, key: str, response: WebSearchResponse) -> None:
        """写入缓存并按 LRU 淘汰。"""

        if self.cache_ttl_seconds <= 0 or self.cache_size <= 0:
            return
        self._cache[key] = (time.monotonic(), response.model_copy(deep=True))
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    @staticmethod
    async def _backend_search(
        backend: SearchBackend,
        query: str,
        *,
        limit: int,
        time_range: SearchTimeRange | None,
        secondary: bool,
    ) -> list[WebSearchResult]:
        """第 3 条查询对支持深度参数的后端（Tavily）降级为 basic，节省搜索额度。"""

        if secondary and isinstance(backend, TavilySearch):
            return await backend.search(
                query,
                limit=limit,
                time_range=time_range,
                search_depth="basic",
            )
        return await backend.search(query, limit=limit, time_range=time_range)

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        time_range: SearchTimeRange | None = None,
        additional_queries: list[str] | None = None,
    ) -> WebSearchResponse:
        normalized_query = _validate_search_request(query, limit, time_range)
        if additional_queries is None:
            additional_queries = []
        if len(additional_queries) > 2:
            raise WebSearchError("最多允许 2 个补充搜索关键词")

        queries = [normalized_query]
        seen_queries = {" ".join(normalized_query.split()).casefold()}
        for additional_query in additional_queries:
            normalized_additional = _validate_search_request(
                additional_query,
                limit,
                time_range,
            )
            query_key = " ".join(normalized_additional.split()).casefold()
            if query_key not in seen_queries:
                seen_queries.add(query_key)
                queries.append(normalized_additional)

        cache_key = self._cache_key(queries, limit, time_range)
        cached_response = self._cache_get(cache_key)
        if cached_response is not None:
            return cached_response.model_copy(update={"cached": True})

        skipped_backends: dict[str, str] = {}
        active_backends: list[SearchBackend] = []
        for backend in self.backends:
            circuit = getattr(backend, "_circuit", None)
            skip_reason = circuit.skip_reason() if circuit is not None else None
            if skip_reason:
                skipped_backends[backend.name] = skip_reason
            else:
                active_backends.append(backend)
        if not active_backends:
            raise WebSearchError(
                "所有搜索后端均处于熔断冷却中",
                details={"backend_errors": skipped_backends},
            )

        # 向单个后端适当过采样，避免单一高噪域名按 max_per_domain 限流后挤占异源结果。
        backend_limit = min(10, max(limit, limit + 4))
        requests = [
            (query_index, search_query, backend)
            for query_index, search_query in enumerate(queries, start=1)
            for backend in active_backends
        ]
        outcomes = await asyncio.gather(
            *(
                self._backend_search(
                    backend,
                    search_query,
                    limit=backend_limit,
                    time_range=time_range,
                    secondary=query_index > 2,
                )
                for query_index, search_query, backend in requests
            ),
            return_exceptions=True,
        )

        successful_backend_names: set[str] = set()
        failed_attempts: dict[str, list[tuple[int, str]]] = {}
        ranked_results: dict[str, _RankedResult] = {}
        encounter_order = 0

        for (query_index, search_query, backend), outcome in zip(
            requests,
            outcomes,
            strict=True,
        ):
            if isinstance(outcome, BaseException):
                if isinstance(outcome, asyncio.CancelledError):
                    raise outcome
                failed_attempts.setdefault(backend.name, []).append(
                    (query_index, _search_error_summary(outcome))
                )
                logger.warning(
                    "网页搜索请求失败 backend={} query_index={} error={}",
                    backend.name,
                    query_index,
                    _search_error_summary(outcome),
                )
                continue

            successful_backend_names.add(backend.name)
            seen_on_backend: set[str] = set()
            for rank, result in enumerate(outcome, start=1):
                key = _canonical_url(result.url)
                if not key or key in seen_on_backend:
                    continue
                seen_on_backend.add(key)
                entry = ranked_results.get(key)
                if entry is None:
                    entry = _RankedResult(
                        result=result,
                        score=0.0,
                        order=encounter_order,
                    )
                    ranked_results[key] = entry
                    encounter_order += 1
                entry.score += 1 / (self.rrf_k + rank)
                entry.sources.update(result.sources or [backend.name])
                best_snippet = max(
                    (entry.result.snippet, result.snippet),
                    key=len,
                )
                entry.result = entry.result.model_copy(
                    update={
                        "title": entry.result.title or result.title,
                        "snippet": best_snippet,
                        "published_date": (
                            entry.result.published_date or result.published_date
                        ),
                    }
                )

        successful_backends = [
            backend.name
            for backend in self.backends
            if backend.name in successful_backend_names
        ]
        failed_backends: dict[str, str] = dict(skipped_backends)
        failed_queries: dict[str, str] = {}
        for backend in self.backends:
            failures = failed_attempts.get(backend.name, [])
            if backend.name not in successful_backend_names and failures:
                failed_backends[backend.name] = failures[0][1]
            elif backend.name in successful_backend_names:
                failed_queries.update(
                    {
                        f"{backend.name}:query_{query_index}": error_type
                        for query_index, error_type in failures
                    }
                )

        if not successful_backends:
            raise WebSearchError(
                "所有搜索后端均请求失败",
                details={
                    "backend_errors": failed_backends,
                    "failed_queries": failed_queries,
                },
            )

        ordered = sorted(
            ranked_results.values(),
            key=lambda item: (-item.score, item.order),
        )
        fused_results: list[WebSearchResult] = []
        selected: set[str] = set()
        domain_counts: dict[str, int] = {}
        for entry in ordered:
            if len(fused_results) >= limit:
                break
            key = _canonical_url(entry.result.url)
            domain = (urlsplit(entry.result.url).hostname or "").lower()
            if not key or key in selected:
                continue
            if domain_counts.get(domain, 0) >= self.max_per_domain:
                continue
            selected.add(key)
            domain_counts[domain] = domain_counts.get(domain, 0) + 1
            fused_results.append(
                entry.result.model_copy(update={"sources": sorted(entry.sources)})
            )
        # 结果不足时再补同域条目，避免因为去重导致返回数量过少。
        if len(fused_results) < limit:
            for entry in ordered:
                if len(fused_results) >= limit:
                    break
                key = _canonical_url(entry.result.url)
                if not key or key in selected:
                    continue
                selected.add(key)
                fused_results.append(
                    entry.result.model_copy(update={"sources": sorted(entry.sources)})
                )

        response = WebSearchResponse(
            results=fused_results,
            searched_queries=queries,
            successful_backends=successful_backends,
            failed_backends=failed_backends,
            failed_queries=failed_queries,
        )
        self._cache_put(cache_key, response)
        return response

    async def close(self) -> None:
        """统一关闭所有底层后端共享的连接池。"""

        closed_ids: set[int] = set()
        for backend in self.backends:
            close = getattr(backend, "close", None)
            if close is not None and id(backend) not in closed_ids:
                closed_ids.add(id(backend))
                await close()


def _validate_search_request(
    query: str,
    limit: int,
    time_range: SearchTimeRange | None,
) -> str:
    normalized_query = query.strip()
    if not normalized_query:
        raise WebSearchError("搜索关键词不能为空")
    if not 1 <= limit <= 10:
        raise WebSearchError("搜索结果数量必须在 1 到 10 之间")
    if time_range not in {None, "day", "week", "month", "year"}:
        raise WebSearchError("搜索时间范围必须是 day、week、month 或 year")
    return normalized_query


def _canonical_url(url: str) -> str:
    """移除 fragment 和常见跟踪参数，生成跨后端去重键。"""

    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return ""
        tracking_keys = {"fbclid", "gclid", "ref", "source"}
        query = [
            (key, value)
            for key, value in parse_qsl(parsed.query, keep_blank_values=True)
            if key.lower() not in tracking_keys and not key.lower().startswith("utm_")
        ]
        hostname = parsed.hostname.lower()
        port = parsed.port
        netloc = hostname if port is None else f"{hostname}:{port}"
        path = parsed.path.rstrip("/") or "/"
        return urlunsplit(
            (parsed.scheme.lower(), netloc, path, urlencode(sorted(query)), "")
        )
    except ValueError:
        return ""
