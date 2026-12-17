"""DuckDuckGo HTML 搜索后端。"""

from html.parser import HTMLParser
from urllib.parse import parse_qs, urljoin, urlsplit

from harness_agent.tools.search.fusion import (
    SearchTimeRange,
    WebSearchResult,
    _validate_search_request,
)
from harness_agent.tools.search.http_retry import (
    _MAX_RETRY_DELAY_SECONDS,
    _BackendCircuit,
    _ClientSession,
    _post_with_retries,
)
from harness_agent.utils.retry import RetryPolicy

DUCKDUCKGO_HTML_URL = "https://html.duckduckgo.com/html/"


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

    async def __aenter__(self) -> "DuckDuckGoSearch":
        """作为异步上下文使用时返回自身。"""

        return self

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        """退出异步上下文时关闭连接池。"""

        await self.close()
