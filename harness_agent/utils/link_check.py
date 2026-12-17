"""轻量链接可用性检查。

只用于最终回答里的引用链接，不抓取正文。优先 HEAD，遇到 403/405/429
或网络错误时回退到小范围 GET，并把结果缓存一段时间，避免重复探测。
"""

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass
from urllib.parse import urlsplit

import aiohttp

from harness_agent.utils.http import create_tcp_connector


@dataclass(slots=True)
class LinkCheckResult:
    """单个链接的可用性结果。"""

    url: str
    ok: bool
    status_code: int | None = None
    final_url: str = ""
    reason: str = ""


class LinkChecker:
    """并发检查链接是否返回可访问的成功状态。"""

    def __init__(
        self,
        *,
        timeout_seconds: float = 5.0,
        concurrency: int = 4,
        cache_ttl_seconds: float = 600.0,
        cache_size: int = 256,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("链接检查超时必须大于 0")
        if concurrency < 1:
            raise ValueError("链接检查并发必须大于 0")
        if cache_ttl_seconds < 0 or cache_size < 0:
            raise ValueError("链接检查缓存参数不能为负数")
        self.timeout_seconds = timeout_seconds
        self._semaphore = asyncio.Semaphore(concurrency)
        self.cache_ttl_seconds = cache_ttl_seconds
        self.cache_size = cache_size
        self._cache: OrderedDict[str, tuple[float, LinkCheckResult]] = OrderedDict()
        self._external_session = session
        self._session = session
        self._session_lock = asyncio.Lock()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session and not self._session.closed:
            return self._session
        async with self._session_lock:
            if self._session and not self._session.closed:
                return self._session
            connector = create_tcp_connector(limit=8, ttl_dns_cache=60)
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=aiohttp.ClientTimeout(total=self.timeout_seconds),
                trust_env=True,
            )
            return self._session

    @staticmethod
    def _headers() -> dict[str, str]:
        return {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
        }

    def _cache_get(self, url: str) -> LinkCheckResult | None:
        if self.cache_ttl_seconds <= 0 or self.cache_size <= 0:
            return None
        item = self._cache.get(url)
        if item is None:
            return None
        stored_at, result = item
        if time.monotonic() - stored_at > self.cache_ttl_seconds:
            del self._cache[url]
            return None
        self._cache.move_to_end(url)
        return result

    def _cache_put(self, url: str, result: LinkCheckResult) -> None:
        # 只缓存确认可访问的结果；失败可能是瞬时网络问题，下次必须重新探测。
        if not result.ok or self.cache_ttl_seconds <= 0 or self.cache_size <= 0:
            return
        self._cache[url] = (time.monotonic(), result)
        self._cache.move_to_end(url)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    async def check(self, url: str) -> LinkCheckResult:
        """检查一个链接，返回 2xx/3xx 即视为可打开。"""

        cached = self._cache_get(url)
        if cached is not None:
            return cached
        try:
            parsed = urlsplit(url)
        except ValueError:
            return LinkCheckResult(url=url, ok=False, reason="invalid-url")
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return LinkCheckResult(url=url, ok=False, reason="invalid-url")

        async with self._semaphore:
            session = await self._get_session()
            timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
            result = await self._check_once(session, url, timeout, use_head=True)
            if not result.ok and result.reason in {"HTTP 403", "HTTP 405", "HTTP 429", "network"}:
                result = await self._check_once(session, url, timeout, use_head=False)
        self._cache_put(url, result)
        return result

    async def _check_once(
        self,
        session: aiohttp.ClientSession,
        url: str,
        timeout: aiohttp.ClientTimeout,
        *,
        use_head: bool,
    ) -> LinkCheckResult:
        method = session.head if use_head else session.get
        try:
            async with method(
                url,
                allow_redirects=True,
                timeout=timeout,
                headers=self._headers(),
            ) as response:
                status = response.status
                final_url = str(response.url)
                if 200 <= status < 400:
                    if not use_head:
                        # 读取少量内容后立即释放，确认不是空连接。
                        await response.content.read(1024)
                    return LinkCheckResult(
                        url=url,
                        ok=True,
                        status_code=status,
                        final_url=final_url,
                    )
                return LinkCheckResult(
                    url=url,
                    ok=False,
                    status_code=status,
                    final_url=final_url,
                    reason=f"HTTP {status}",
                )
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            return LinkCheckResult(
                url=url,
                ok=False,
                reason=("network" if use_head else exc.__class__.__name__),
            )

    async def check_many(self, urls: list[str]) -> dict[str, LinkCheckResult]:
        """并发检查一组链接，自动去重。"""

        unique = list(dict.fromkeys(urls))
        if not unique:
            return {}
        results = await asyncio.gather(
            *(self.check(url) for url in unique),
            return_exceptions=True,
        )
        output: dict[str, LinkCheckResult] = {}
        for url, result in zip(unique, results, strict=True):
            if isinstance(result, LinkCheckResult):
                output[url] = result
            else:
                output[url] = LinkCheckResult(
                    url=url,
                    ok=False,
                    reason=result.__class__.__name__,
                )
        return output

    async def close(self) -> None:
        """关闭内部 HTTP Session。"""

        if self._session and not self._external_session and not self._session.closed:
            await self._session.close()
            await asyncio.sleep(0)
