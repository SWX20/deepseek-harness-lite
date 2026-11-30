"""搜索后端和多源结果融合。"""

import asyncio
import json
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Literal, Protocol
from urllib.parse import parse_qs, parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import aiohttp
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from harness_agent.core.exceptions import WebSearchError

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
    successful_backends: list[str]
    failed_backends: dict[str, str] = Field(default_factory=dict)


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
    ) -> None:
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes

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
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                async with session.post(
                    self.endpoint,
                    data=form_data,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (compatible; DeepSeekHarnessLite/0.1; "
                            "+https://duckduckgo.com)"
                        ),
                        "Accept": "text/html",
                    },
                ) as response:
                    if not 200 <= response.status < 300:
                        raise WebSearchError(
                            f"DuckDuckGo 返回 HTTP {response.status}",
                            details={"status_code": response.status},
                        )
                    if (
                        response.content_length is not None
                        and response.content_length > self.max_response_bytes
                    ):
                        raise WebSearchError(
                            "DuckDuckGo 响应超过大小限制",
                            details={"max_bytes": self.max_response_bytes},
                        )
                    chunks: list[bytes] = []
                    total_bytes = 0
                    async for chunk in response.content.iter_chunked(65536):
                        total_bytes += len(chunk)
                        if total_bytes > self.max_response_bytes:
                            raise WebSearchError(
                                "DuckDuckGo 响应超过大小限制",
                                details={"max_bytes": self.max_response_bytes},
                            )
                        chunks.append(chunk)
                    encoding = response.charset or "utf-8"
                    html = b"".join(chunks).decode(encoding, errors="replace")
        except WebSearchError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            raise WebSearchError(
                f"DuckDuckGo 请求失败: {exc.__class__.__name__}",
                details={"exception_type": exc.__class__.__name__},
            ) from exc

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
    ) -> None:
        if not api_key.strip():
            raise ValueError("Tavily API Key 不能为空")
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes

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
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                async with session.post(
                    self.endpoint,
                    json=request_payload,
                    headers={"Accept": "application/json"},
                ) as response:
                    if not 200 <= response.status < 300:
                        raise WebSearchError(
                            f"Tavily 返回 HTTP {response.status}",
                            details={"status_code": response.status},
                        )
                    if (
                        response.content_length is not None
                        and response.content_length > self.max_response_bytes
                    ):
                        raise WebSearchError(
                            "Tavily 响应超过大小限制",
                            details={"max_bytes": self.max_response_bytes},
                        )
                    body = await response.content.read(self.max_response_bytes + 1)
                    if len(body) > self.max_response_bytes:
                        raise WebSearchError(
                            "Tavily 响应超过大小限制",
                            details={"max_bytes": self.max_response_bytes},
                        )
        except WebSearchError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            raise WebSearchError(
                f"Tavily 请求失败: {exc.__class__.__name__}",
                details={"exception_type": exc.__class__.__name__},
            ) from exc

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

    def __init__(self, backends: list[SearchBackend], *, rrf_k: int = 60) -> None:
        if not backends:
            raise ValueError("至少需要配置一个搜索后端")
        names = [backend.name for backend in backends]
        if len(set(names)) != len(names):
            raise ValueError("搜索后端名称不能重复")
        if rrf_k < 1:
            raise ValueError("rrf_k 必须大于 0")
        self.backends = backends
        self.rrf_k = rrf_k

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        time_range: SearchTimeRange | None = None,
    ) -> WebSearchResponse:
        normalized_query = _validate_search_request(query, limit, time_range)
        outcomes = await asyncio.gather(
            *(
                backend.search(
                    normalized_query,
                    limit=limit,
                    time_range=time_range,
                )
                for backend in self.backends
            ),
            return_exceptions=True,
        )

        successful_backends: list[str] = []
        failed_backends: dict[str, str] = {}
        ranked_results: dict[str, _RankedResult] = {}
        encounter_order = 0

        for backend, outcome in zip(self.backends, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                if isinstance(outcome, asyncio.CancelledError):
                    raise outcome
                failed_backends[backend.name] = outcome.__class__.__name__
                logger.warning(
                    "网页搜索后端失败 backend={} exception_type={}",
                    backend.name,
                    outcome.__class__.__name__,
                )
                continue

            successful_backends.append(backend.name)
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
                entry.result = entry.result.model_copy(
                    update={
                        "title": entry.result.title or result.title,
                        "snippet": entry.result.snippet or result.snippet,
                    }
                )

        if not successful_backends:
            raise WebSearchError(
                "所有搜索后端均请求失败",
                details={"backend_errors": failed_backends},
            )

        ordered = sorted(
            ranked_results.values(),
            key=lambda item: (-item.score, item.order),
        )
        fused_results: list[WebSearchResult] = []
        for entry in ordered[:limit]:
            fused_results.append(
                entry.result.model_copy(update={"sources": sorted(entry.sources)})
            )

        return WebSearchResponse(
            results=fused_results,
            successful_backends=successful_backends,
            failed_backends=failed_backends,
        )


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
