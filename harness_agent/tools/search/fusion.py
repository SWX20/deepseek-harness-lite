"""多后端搜索数据模型、结果融合与去重。"""

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
import time
from typing import Literal, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from harness_agent.core.exceptions import WebSearchError

SearchTimeRange = Literal["day", "week", "month", "year"]


def _resolve_http_result_url(value: str) -> str | None:
    """校验 JSON 后端返回的绝对 HTTP(S) 链接，避免 javascript 或带认证地址。"""

    if not value:
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    return value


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

        if secondary and getattr(backend, "name", "") == "tavily":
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

    async def __aenter__(self) -> "MultiBackendSearch":
        """作为异步上下文使用时返回自身。"""

        return self

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        """退出异步上下文时关闭全部子后端。"""

        await self.close()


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
