"""Bing HTML 搜索后端。"""

import base64
import re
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
    _get_with_retries,
)
from harness_agent.utils.retry import RetryPolicy

BING_SEARCH_URL = "https://cn.bing.com/search"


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

    async def __aenter__(self) -> "BingSearch":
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
