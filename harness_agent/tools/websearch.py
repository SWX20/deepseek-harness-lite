"""DuckDuckGo HTML 搜索客户端。"""

import asyncio
from html.parser import HTMLParser
from urllib.parse import parse_qs, urljoin, urlsplit

import aiohttp
from pydantic import BaseModel, ConfigDict, Field

from harness_agent.core.exceptions import WebSearchError

DUCKDUCKGO_HTML_URL = "https://html.duckduckgo.com/html/"


class WebSearchResult(BaseModel):
    """返回给 Agent 的搜索结果。"""

    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    snippet: str = ""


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
            self.results.append(WebSearchResult(title=title, url=url, snippet=snippet))
        self._current = None
        self._capture = None


def _resolve_result_url(href: str) -> str | None:
    if not href:
        return None

    try:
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

    async def search(self, query: str, *, limit: int = 5) -> list[WebSearchResult]:
        normalized_query = query.strip()
        if not normalized_query:
            raise WebSearchError("搜索关键词不能为空")
        if not 1 <= limit <= 10:
            raise WebSearchError("搜索结果数量必须在 1 到 10 之间")

        timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                async with session.post(
                    self.endpoint,
                    data={"q": normalized_query},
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
