"""搜索后端和多源结果融合。"""

import asyncio
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Literal, Protocol
from urllib.parse import parse_qs, parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import aiohttp
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from harness_agent.core.exceptions import WebSearchError
from harness_agent.utils.retry import RetryPolicy

DUCKDUCKGO_HTML_URL = "https://html.duckduckgo.com/html/"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
MAX_SEARCH_RESPONSE_BYTES = 1_000_000
SearchTimeRange = Literal["day", "week", "month", "year"]


class WebSearchResult(BaseModel):
    """返回给 Agent 的搜索结果。"""

    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    snippet: str = ""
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

                retryable = response.status == 429 or 500 <= response.status <= 599
                if not retryable or attempt >= total_attempts:
                    raise WebSearchError(
                        f"{backend_name} 返回 HTTP {response.status}",
                        details={
                            "status_code": response.status,
                            "attempts": attempt,
                            "retryable": retryable,
                        },
                    )
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                delay = (
                    min(30.0, retry_after)
                    if retry_after is not None
                    else retry_policy.delay_for_attempt(attempt)
                )
                logger.warning(
                    "{} 搜索重试 status={} attempt={}/{} delay={:.2f}s",
                    backend_name,
                    response.status,
                    attempt,
                    total_attempts,
                    delay,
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
            delay = retry_policy.delay_for_attempt(attempt)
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
            max_delay_seconds=8.0,
            jitter_ratio=0.2,
        )

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        time_range: SearchTimeRange | None = None,
    ) -> list[WebSearchResult]:
        normalized_query = _validate_search_request(query, limit, time_range)

        timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
        date_filter = {
            "day": "d",
            "week": "w",
            "month": "m",
            "year": "y",
        }
        form_data = {"q": normalized_query}
        if time_range is not None:
            form_data["df"] = date_filter[time_range]
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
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
            )
        html = body.decode(charset or "utf-8", errors="replace")

        return parse_duckduckgo_html(html, limit=limit)


class TavilySearch:
    """Tavily JSON 搜索客户端。"""

    name = "tavily"

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = TAVILY_SEARCH_URL,
        timeout_seconds: float = 15.0,
        max_response_bytes: int = MAX_SEARCH_RESPONSE_BYTES,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.5,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Tavily API Key 不能为空")
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self._retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay_seconds=retry_base_delay_seconds,
            max_delay_seconds=8.0,
            jitter_ratio=0.2,
        )

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        time_range: SearchTimeRange | None = None,
    ) -> list[WebSearchResult]:
        normalized_query = _validate_search_request(query, limit, time_range)
        timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
        request_payload: dict[str, object] = {
            "api_key": self.api_key,
            "query": normalized_query,
            "search_depth": "basic",
            "max_results": limit,
        }
        if time_range is not None:
            request_payload["time_range"] = time_range
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
            body, _ = await _post_with_retries(
                session=session,
                endpoint=self.endpoint,
                backend_name="Tavily",
                headers={"Accept": "application/json"},
                json_payload=request_payload,
                max_response_bytes=self.max_response_bytes,
                retry_policy=self._retry_policy,
            )

        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WebSearchError("Tavily 返回了无效 JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise WebSearchError("Tavily 响应缺少 results 数组")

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
                    sources=[self.name],
                )
            )
            if len(results) >= limit:
                break
        return results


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

        requests = [
            (query_index, search_query, backend)
            for query_index, search_query in enumerate(queries, start=1)
            for backend in self.backends
        ]
        outcomes = await asyncio.gather(
            *(
                backend.search(
                    search_query,
                    limit=limit,
                    time_range=time_range,
                )
                for _, search_query, backend in requests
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
                    }
                )

        successful_backends = [
            backend.name
            for backend in self.backends
            if backend.name in successful_backend_names
        ]
        failed_backends: dict[str, str] = {}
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
