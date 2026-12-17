"""网页正文提取回退实现。"""

import asyncio
from collections import OrderedDict
import json
import re
import time
from typing import Any
from urllib.parse import urljoin, urlsplit

from loguru import logger

from harness_agent.tools.search.http_retry import (
    MAX_EXTRACT_RESPONSE_BYTES,
    _MAX_RETRY_DELAY_SECONDS,
    _BackendCircuit,
    _ClientSession,
    _post_with_retries,
)
from harness_agent.utils.html_extract import extract_focused_markdown
from harness_agent.utils.retry import RetryPolicy

FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"

_IMAGE_ONLY_LINE_RE = re.compile(
    r"^\s*(?:!\[[^\]]*\]\([^)]+\)|\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\))\s*$"
)
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]+\)")
_MARKDOWN_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
_IMAGE_BLOCKED_TOKENS = {
    "avatar",
    "badge",
    "icon",
    "icons",
    "logo",
    "pixel",
    "pixelated",
    "spacer",
}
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


def _image_tokens(alt: str, url: str) -> set[str]:
    """从图片 alt 和 URL 中提取用于装饰图过滤的小写词元。"""

    raw = f"{alt}\n{url}"
    return set(re.split(r"[^a-z0-9]+", raw.lower()))


def extract_markdown_images(
    markdown: str,
    page_url: str,
    *,
    limit: int = 8,
) -> list[dict[str, str]]:
    """从原始 Markdown 提取关键图片，返回绝对 HTTP(S) URL 并过滤装饰图。"""

    images: list[dict[str, str]] = []
    seen: set[str] = set()
    for alt, raw_url in _MARKDOWN_IMAGE_RE.findall(markdown or ""):
        try:
            absolute_url = urljoin(page_url, raw_url.strip())
            parsed = urlsplit(absolute_url)
        except ValueError:
            continue
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            continue
        if absolute_url in seen:
            continue
        tokens = _image_tokens(alt, absolute_url)
        if tokens & _IMAGE_BLOCKED_TOKENS:
            continue
        path = parsed.path.lower()
        if "1x1" in path or ".ico" in path:
            continue

        seen.add(absolute_url)
        images.append({"url": absolute_url, "alt": " ".join(alt.split())})
        if len(images) >= limit:
            break
    return images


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
            cached_images = cached.get("images")
            images = (
                list(cached_images)
                if isinstance(cached_images, list)
                else extract_markdown_images(
                    str(cached.get("markdown") or ""),
                    url,
                )
            )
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
                "images": images,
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
        images = extract_markdown_images(
            markdown,
            str(data.get("url") or url),
        )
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
            "images": images,
        }
        self._cache_put(url, result)
        return result

    async def close(self) -> None:
        """关闭共享连接池。"""

        await self._client.close()

    async def __aenter__(self) -> "FirecrawlExtractor":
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
            cached_images = cached.get("images")
            images = (
                list(cached_images)
                if isinstance(cached_images, list)
                else extract_markdown_images(
                    str(cached.get("markdown") or ""),
                    url,
                )
            )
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
                "fallback": "tavily_extract",
                "images": images,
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
            images = extract_markdown_images(
                raw_content,
                str(item.get("url") or url),
            )
            extracted_item = {
                "url": str(item.get("url") or url),
                "title": title,
                "markdown": cleaned,
                "images": images,
            }
            self._cache_put(url, extracted_item)
            markdown, truncated = self._truncate_markdown(cleaned, max_chars, focus)
            return {
                "url": extracted_item["url"],
                "title": extracted_item["title"],
                "markdown": markdown,
                "truncated": truncated,
                "cached": False,
                "fallback": "tavily_extract",
                "images": images,
            }
        return None

    async def close(self) -> None:
        """关闭共享连接池。"""

        await self._client.close()

    async def __aenter__(self) -> "TavilyExtractor":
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


def _extractor_source_name(extractor: object, result: dict[str, Any]) -> str:
    """优先保留结果中的实际提取来源，缺少时按类型映射。"""

    configured = result.get("fallback")
    if isinstance(configured, str) and configured:
        return configured
    if isinstance(extractor, FirecrawlExtractor):
        return "firecrawl_scrape"
    if isinstance(extractor, TavilyExtractor):
        return "tavily_extract"
    return str(getattr(extractor, "name", "unknown_extractor"))


class ChainedExtractor:
    """按顺序尝试多个正文提取器，并在前序提取失败时自动降级。"""

    def __init__(self, extractors: list[FirecrawlExtractor | TavilyExtractor]) -> None:
        if not extractors:
            raise ValueError("ChainedExtractor 至少需要一个提取器")
        self.extractors = list(extractors)

    async def extract(
        self,
        url: str,
        *,
        max_chars: int = 12000,
        focus: str | None = None,
    ) -> dict[str, Any] | None:
        """逐个尝试子提取器，返回首个包含有效正文的结果。"""

        for extractor in self.extractors:
            label = str(getattr(extractor, "name", extractor.__class__.__name__))
            try:
                extracted = await extractor.extract(
                    url,
                    max_chars=max_chars,
                    focus=focus,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "正文回退提取器 {} 失败 url={} error={}，尝试下一个提取器",
                    label,
                    url,
                    exc,
                )
                continue

            if not extracted or not extracted.get("markdown"):
                logger.info(
                    "正文回退提取器 {} 未返回有效正文 url={}，尝试下一个提取器",
                    label,
                    url,
                )
                continue

            source_name = _extractor_source_name(extractor, extracted)
            extracted = dict(extracted)
            extracted["fallback"] = source_name
            return extracted
        return None

    async def close(self) -> None:
        """关闭所有子提取器。"""

        for extractor in self.extractors:
            close = getattr(extractor, "close", None)
            if callable(close):
                await close()

    async def __aenter__(self) -> "ChainedExtractor":
        """作为异步上下文使用时返回自身。"""

        return self

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        """退出异步上下文时关闭全部子提取器。"""

        await self.close()
