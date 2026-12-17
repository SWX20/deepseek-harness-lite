"""异步网页抓取服务。

功能覆盖：UA 轮换、超时、指数退避重试、429/5xx 处理、403/404 分类、逐跳重定向
安全校验、按域名限速、并发上限、响应大小限制、编码识别和反爬页识别。
"""

# asyncio 提供并发信号量、睡眠和超时。
import asyncio
# hashlib 用于生成 URL 和正文指纹。
import hashlib
# importlib.util 用于检测当前虚拟环境是否安装了 brotli 解压库。
import importlib.util
# random 用于随机选择 User-Agent 和重试抖动。
import random
# re 用于从 HTML meta 中识别编码。
import re
# time 用于记录请求耗时。
import time
from collections import OrderedDict
# dataclass 用于限速器内部状态。
from dataclasses import dataclass
# datetime 和 timezone 生成抓取时间。
from datetime import datetime, timezone
# Any 和 Awaitable 用于类型标注。
from typing import Any
# urljoin 已完成重定向后的最终 URL 拼接。
from urllib.parse import urlsplit

# aiohttp 是唯一网页 HTTP 客户端，避免 requests 阻塞事件循环。
import aiohttp
# loguru 记录重试、状态码和异常。
from loguru import logger
# Pydantic 校验爬虫配置和返回结构。
from pydantic import BaseModel, Field

# 项目异常按网络、状态码和反爬场景分类。
from harness_agent.core.exceptions import (
    CrawlAntiBotError,
    CrawlError,
    CrawlForbiddenError,
    CrawlHTTPError,
    CrawlNotFoundError,
    CrawlUnsupportedContentError,
)
# 复用重试策略。
from harness_agent.utils.http import create_tcp_connector
from harness_agent.utils.retry import RetryPolicy
# HTML 转 Markdown。
from harness_agent.utils.html_extract import (
    ExtractedContent,
    extract_focused_markdown,
    html_to_markdown,
)
# URL 规范化、安全校验和重定向解析。
from harness_agent.utils.url_guard import (
    URLSafetyValidator,
    normalize_url,
    resolve_redirect,
)


# User-Agent 轮换池：统一使用标准桌面浏览器标识，避免畸形指纹触发 WAF 或跳转移动端简版页面。
USER_AGENTS = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
)

# 仅在安装了 brotli/brotlicffi 解码库时声明 br，避免 aiohttp 解码失败抛出 ContentEncodingError。
_SUPPORTS_BROTLI = bool(
    importlib.util.find_spec("brotli") or importlib.util.find_spec("brotlicffi")
)
_ACCEPT_ENCODING = "gzip, deflate, br" if _SUPPORTS_BROTLI else "gzip, deflate"


class CrawlerConfig(BaseModel):
    """爬虫运行参数。"""

    # 单次 HTTP 请求超时。
    timeout_seconds: float = Field(default=15.0, gt=0, le=120)
    # 网络错误与可重试状态码的最大重试次数。
    max_retries: int = Field(default=3, ge=0, le=10)
    # 进程内最大并发网页请求数。
    max_concurrency: int = Field(default=8, ge=1, le=100)
    # 同域名最小请求间隔。
    host_interval_seconds: float = Field(default=1.0, ge=0, le=60)
    # 最大重定向次数。
    max_redirects: int = Field(default=5, ge=0, le=20)
    # 最大响应字节数。
    max_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    # 返回正文最大字符数。
    max_chars: int = Field(default=12000, ge=1000, le=100000)
    # 是否允许访问私网，仅测试环境开启。
    allow_private_network: bool = False
    # 是否校验 robots.txt，当前版本保留扩展点。
    respect_robots: bool = False
    # 重试基础延迟。
    retry_base_delay_seconds: float = Field(default=0.5, gt=0, le=30)
    # 重试最大延迟。
    retry_max_delay_seconds: float = Field(default=8.0, gt=0, le=120)


class CrawlPage(BaseModel):
    """成功抓取并清洗后的页面结构。"""

    # 用户请求的原始 URL 经规范化后的结果。
    requested_url: str
    # 跟随重定向后的最终 URL。
    final_url: str
    # HTTP 状态码。
    status_code: int
    # 页面标题。
    title: str
    # meta description。
    description: str
    # 干净 Markdown 正文。
    markdown: str
    # 正文是否截断。
    truncated: bool
    # 抓取时间。
    fetched_at: datetime
    # 总耗时毫秒。
    elapsed_ms: int
    # 本次请求使用的 User-Agent。
    user_agent: str
    # URL 的 SHA-256 指纹，用于数据库唯一键。
    url_hash: str
    # 正文 SHA-256 指纹，用于判断内容是否变化。
    content_hash: str
    # 原始响应字节数。
    response_bytes: int
    # 本次结果是否来自进程内缓存。
    cached: bool = False
    # 正文区保留的关键图片元数据。
    images: list[dict[str, Any]] = Field(default_factory=list)

    @classmethod
    def from_extracted(
        cls,
        *,
        requested_url: str,
        final_url: str,
        status_code: int,
        extracted: ExtractedContent,
        fetched_at: datetime,
        elapsed_ms: int,
        user_agent: str,
        response_bytes: int,
    ) -> "CrawlPage":
        """从提取结果构造页面对象。"""

        # URL 指纹用于安全长键。
        url_hash = hashlib.sha256(final_url.encode("utf-8")).hexdigest()
        # 内容指纹用于变更检测。
        content_hash = hashlib.sha256(extracted.markdown.encode("utf-8")).hexdigest()
        # 返回 Pydantic 校验后的对象。
        return cls(
            # 请求 URL。
            requested_url=requested_url,
            # 最终 URL。
            final_url=final_url,
            # HTTP 状态码。
            status_code=status_code,
            # 标题。
            title=extracted.title,
            # 描述。
            description=extracted.description,
            # 正文。
            markdown=extracted.markdown,
            # 截断状态。
            truncated=extracted.truncated,
            # 抓取时间。
            fetched_at=fetched_at,
            # 耗时。
            elapsed_ms=elapsed_ms,
            # UA。
            user_agent=user_agent,
            # URL 指纹。
            url_hash=url_hash,
            # 内容指纹。
            content_hash=content_hash,
            # 响应字节数。
            response_bytes=response_bytes,
            # 正文关键图片。
            images=extracted.images,
        )


@dataclass(slots=True)
class _HostState:
    """单域名限速状态。"""

    # 保证同一域名的检查与更新时间是原子的。
    lock: asyncio.Lock
    # 上一次请求开始时间，monotonic 不受系统时钟调整影响。
    last_started: float = 0.0


class HostRateLimiter:
    """简单的按域名令牌间隔限速器。"""

    def __init__(self, interval_seconds: float) -> None:
        """保存最小请求间隔。"""

        # 间隔为 0 时实际上不限速。
        self.interval_seconds = max(0.0, interval_seconds)
        # 每个域名一个状态对象。
        self._states: dict[str, _HostState] = {}
        # 保护 states 字典本身。
        self._dict_lock = asyncio.Lock()

    async def acquire(self, hostname: str) -> None:
        """等待到允许发起下一次请求的时间。"""

        # 无间隔配置时直接返回。
        if self.interval_seconds <= 0:
            # 不做额外锁竞争。
            return
        # 获取域名状态。
        async with self._dict_lock:
            # setdefault 原子地创建状态。
            state = self._states.setdefault(
                hostname,
                _HostState(lock=asyncio.Lock()),
            )
        # 锁定该域名，其他请求等待。
        async with state.lock:
            # 计算距离上次请求已经过的时间。
            elapsed = time.monotonic() - state.last_started
            # 不足间隔时补睡。
            remaining = self.interval_seconds - elapsed
            # 只有正数才需要 sleep。
            if remaining > 0:
                # 等待剩余时间。
                await asyncio.sleep(remaining)
            # 更新本次请求开始时间。
            state.last_started = time.monotonic()


class CrawlService:
    """网页抓取服务，管理 HTTP Session、并发和重试。"""

    def __init__(
        self,
        config: CrawlerConfig,
        *,
        session: aiohttp.ClientSession | None = None,
        cache_ttl_seconds: float = 300.0,
        cache_size: int = 64,
    ) -> None:
        """创建抓取服务。"""

        # 保存已校验配置。
        self.config = config
        # 并发信号量限制同时进行的完整抓取任务。
        self._semaphore = asyncio.Semaphore(config.max_concurrency)
        # 按域名限速。
        self._rate_limiter = HostRateLimiter(config.host_interval_seconds)
        # URL 安全校验器。
        self._url_validator = URLSafetyValidator(
            allow_private_network=config.allow_private_network
        )
        # 重试策略复用通用实现。
        self._retry_policy = RetryPolicy(
            max_retries=config.max_retries,
            base_delay_seconds=config.retry_base_delay_seconds,
            max_delay_seconds=config.retry_max_delay_seconds,
        )
        # 外部注入的 Session 由调用方负责关闭。
        self._external_session = session
        # 内部 Session 延迟创建。
        self._session = session
        # 防止并发初始化创建多个 Session。
        self._session_lock = asyncio.Lock()
        if cache_ttl_seconds < 0 or cache_size < 0:
            raise ValueError("页面缓存参数不能为负数")
        # 已抓取页面按 URL 和正文上限缓存，避免重复请求同一页面。
        self.cache_ttl_seconds = cache_ttl_seconds
        self.cache_size = cache_size
        self._page_cache: OrderedDict[str, tuple[float, CrawlPage]] = OrderedDict()
        # 同一规范化 URL 的并发抓取合并为一个真实网络请求。
        self._inflight: dict[str, asyncio.Future[CrawlPage]] = {}
        self._inflight_tasks: set[asyncio.Task[None]] = set()

    async def _get_session(self) -> aiohttp.ClientSession:
        """惰性创建共享 aiohttp Session。"""

        # 已存在时直接返回。
        if self._session and not self._session.closed:
            # 返回现有连接池。
            return self._session
        # 加锁创建。
        async with self._session_lock:
            # 双重检查，避免等待锁期间其他协程已经创建。
            if self._session and not self._session.closed:
                # 返回现有 Session。
                return self._session
            # 配置连接池大小和 DNS 缓存。
            connector = create_tcp_connector(
                limit=self.config.max_concurrency,
                limit_per_host=max(1, min(4, self.config.max_concurrency)),
                ttl_dns_cache=60,
            )
            # 总超时覆盖连接、读取全过程。
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            # 创建 Session；不允许自动重定向，安全校验需要逐跳控制。
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                trust_env=True,
            )
            # 返回新 Session。
            return self._session

    async def close(self) -> None:
        """关闭内部 Session；外部注入的 Session 不在这里关闭。"""

        for task in list(self._inflight_tasks):
            if not task.done():
                task.cancel()
        if self._inflight_tasks:
            await asyncio.gather(*self._inflight_tasks, return_exceptions=True)
        self._inflight_tasks.clear()
        # 只关闭由本服务创建的 Session。
        if self._session and not self._external_session and not self._session.closed:
            # 等待连接池优雅关闭。
            await self._session.close()
            await asyncio.sleep(0)

    def _headers(self, user_agent: str) -> dict[str, str]:
        """构造带有常见浏览器请求头的 headers。"""

        # Accept 告诉服务器优先返回 HTML。
        return {
            # UA 每次请求可轮换。
            "User-Agent": user_agent,
            # 优先 HTML/XHTML。
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
            # 中文站点优先中文，同时兼容英文。
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
            # 根据环境解码能力动态声明压缩格式，避免无 brotli 时请求失败。
            "Accept-Encoding": _ACCEPT_ENCODING,
            # keep-alive 复用连接。
            "Connection": "keep-alive",
            # 明确拒绝旧版追踪头。
            "DNT": "1",
        }

    async def validate_url(self, raw_url: str) -> str:
        """规范化 URL 并执行 SSRF 安全校验，供外部提取回退前调用。"""

        normalized = normalize_url(raw_url)
        await self._url_validator.validate(normalized)
        return normalized

    async def crawl(
        self,
        raw_url: str,
        *,
        max_chars: int | None = None,
        max_retries_override: int | None = None,
        focus: str | None = None,
    ) -> CrawlPage:
        """抓取并清洗一个页面；缓存命中时按本次参数切片后返回。"""

        # 规范化输入 URL，normalize_url 会移除 fragment。
        requested_url = normalize_url(raw_url)
        # 限制字符数不能超过全局配置上限，避免模型请求指定超大值。
        effective_max_chars = min(
            self.config.max_chars,
            max_chars or self.config.max_chars,
        )
        normalized_focus = (focus or "").strip()
        cache_key = requested_url

        cached = self._cache_get(cache_key)
        if cached is not None:
            return self._slice_cached_page(
                cached,
                max_chars=effective_max_chars,
                focus=normalized_focus or None,
                cached=True,
            )

        future = self._inflight.get(cache_key)
        if future is None:
            future = asyncio.get_running_loop().create_future()
            self._inflight[cache_key] = future
            task = asyncio.create_task(
                self._run_inflight_task(
                    cache_key,
                    future,
                    max_retries_override=max_retries_override,
                )
            )
            self._inflight_tasks.add(task)
            task.add_done_callback(self._inflight_tasks.discard)
        full_page = await asyncio.shield(future)
        return self._slice_cached_page(
            full_page,
            max_chars=effective_max_chars,
            focus=normalized_focus or None,
            cached=False,
        )

    def _cache_get(self, cache_key: str) -> CrawlPage | None:
        """读取未过期的整页缓存并维护 LRU 顺序。"""

        if self.cache_ttl_seconds <= 0 or self.cache_size <= 0:
            return None
        cached = self._page_cache.get(cache_key)
        if cached is None:
            return None
        stored_at, page = cached
        if time.monotonic() - stored_at > self.cache_ttl_seconds:
            del self._page_cache[cache_key]
            return None
        self._page_cache.move_to_end(cache_key)
        return page

    def _cache_put(self, cache_key: str, page: CrawlPage) -> None:
        """写入完整提取页并淘汰最早的缓存项。"""

        if self.cache_ttl_seconds <= 0 or self.cache_size <= 0:
            return
        self._page_cache[cache_key] = (time.monotonic(), page.model_copy(deep=True))
        self._page_cache.move_to_end(cache_key)
        while len(self._page_cache) > self.cache_size:
            self._page_cache.popitem(last=False)

    def _slice_cached_page(
        self,
        full_page: CrawlPage,
        *,
        max_chars: int,
        focus: str | None,
        cached: bool,
    ) -> CrawlPage:
        """从整页 Markdown 中按本次 focus 和 max_chars 做内存切片。"""

        markdown, truncated = extract_focused_markdown(
            full_page.markdown,
            focus,
            max_chars,
        )
        return full_page.model_copy(
            update={
                "markdown": markdown,
                "truncated": truncated,
                "cached": cached,
                "elapsed_ms": 0 if cached else full_page.elapsed_ms,
            }
        )

    async def _run_inflight_task(
        self,
        cache_key: str,
        future: asyncio.Future[CrawlPage],
        *,
        max_retries_override: int | None,
    ) -> None:
        """执行真实抓取并唤醒所有等待同一 URL 的调用方。"""

        try:
            full_page = await self._fetch_full_page(
                cache_key,
                max_retries_override=max_retries_override,
            )
            self._cache_put(cache_key, full_page)
            future.set_result(full_page)
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
        finally:
            self._inflight.pop(cache_key, None)

    async def _fetch_full_page(
        self,
        requested_url: str,
        *,
        max_retries_override: int | None = None,
    ) -> CrawlPage:
        """真实抓取、提取并返回完整的整页结果，不按单次请求切片。"""

        started = time.monotonic()
        async with self._semaphore:
            final_url, status_code, body, content_type, user_agent = (
                await self._crawl_with_redirects(
                    requested_url,
                    max_retries_override=max_retries_override,
                )
            )
        lowered_type = content_type.lower()
        is_html_content = any(
            allowed in lowered_type
            for allowed in ("text/html", "application/xhtml+xml", "application/xml", "text/xml")
        )
        is_plain_or_json = any(
            allowed in lowered_type
            for allowed in ("text/plain", "text/markdown", "application/json")
        )
        # 只处理文本、HTML 或公开 JSON 接口，其余二进制内容交由回退或拒绝。
        if content_type and not (is_html_content or is_plain_or_json):
            raise CrawlUnsupportedContentError(
                "目标 URL 返回了不支持的 Content-Type",
                details={"url": final_url, "content_type": content_type},
            )
        decoded_text = self._decode_body(body, content_type)
        if is_plain_or_json and not is_html_content:
            stripped = decoded_text.strip()
            if not stripped:
                raise CrawlError(
                    "页面未提取到有效正文",
                    details={
                        "url": final_url,
                        "status_code": status_code,
                        "content_type": content_type,
                    },
                )
            extracted = ExtractedContent(
                title="",
                description="",
                markdown=stripped,
                raw_text_length=len(stripped),
                truncated=False,
            )
        else:
            extracted = html_to_markdown(
                decoded_text,
                base_url=final_url,
                max_chars=max(self.config.max_chars * 4, 80_000),
            )
            if self._looks_like_anti_bot(extracted):
                raise CrawlAntiBotError(
                    "页面疑似验证码或 JavaScript 访问挑战",
                    details={"url": final_url, "status_code": status_code},
                )
            if extracted.raw_text_length < 10:
                raise CrawlError(
                    "页面未提取到有效正文",
                    details={
                        "url": final_url,
                        "status_code": status_code,
                        "content_type": content_type,
                    },
                )
        elapsed_ms = int((time.monotonic() - started) * 1000)
        return CrawlPage.from_extracted(
            requested_url=requested_url,
            final_url=final_url,
            status_code=status_code,
            extracted=extracted,
            fetched_at=datetime.now(timezone.utc),
            elapsed_ms=elapsed_ms,
            user_agent=user_agent,
            response_bytes=len(body),
        )

    async def _crawl_with_redirects(
        self,
        initial_url: str,
        *,
        max_retries_override: int | None = None,
    ) -> tuple[str, int, bytes, str, str]:
        """手动跟随重定向，并对每一跳重新做 SSRF 校验。"""

        # 当前 URL 从规范化结果开始。
        current_url = initial_url
        # 最多允许 max_redirects 次跳转。
        for redirect_index in range(self.config.max_redirects + 1):
            # 每一跳都校验协议和 DNS 地址，防止跳转到内网。
            await self._url_validator.validate(current_url)
            # 发起请求并处理网络重试。
            status, headers, body, user_agent = await self._request_with_retries(
                current_url,
                max_retries_override=max_retries_override,
            )
            # 判断是否重定向。
            if status in {301, 302, 303, 307, 308}:
                # 超过允许跳数时停止。
                if redirect_index >= self.config.max_redirects:
                    # 返回通用 HTTP 错误。
                    raise CrawlHTTPError(
                        "重定向次数超过上限",
                        details={
                            "url": current_url,
                            "status_code": status,
                            "max_redirects": self.config.max_redirects,
                        },
                    )
                # 读取 Location。
                location = headers.get("Location", "")
                # 解析并规范化下一跳。
                next_url = resolve_redirect(current_url, location)
                # 记录重定向链。
                logger.debug("爬虫重定向 {} -> {}", current_url, next_url)
                # 更新当前 URL。
                current_url = next_url
                # 继续下一跳。
                continue
            # Content-Type 取分号前的 MIME 类型，保留 charset。
            content_type = headers.get("Content-Type", "")
            # 返回最终结果。
            return current_url, status, body, content_type, user_agent
        # 理论上循环一定返回或抛错，这里做静态兜底。
        raise CrawlHTTPError(
            "重定向处理异常",
            details={"url": initial_url},
        )

    async def _request_with_retries(
        self,
        url: str,
        *,
        max_retries_override: int | None = None,
    ) -> tuple[int, dict[str, str], bytes, str]:
        """请求单个 URL，对网络错误、429 和 5xx 做指数退避重试。"""

        # 保存最后一次异常，所有重试失败后抛出。
        last_error: Exception | None = None
        # 总尝试次数 = 首次 + 重试。
        max_retries = (
            self.config.max_retries
            if max_retries_override is None
            else max_retries_override
        )
        total_attempts = max_retries + 1
        # 逐次尝试。
        for attempt in range(1, total_attempts + 1):
            # 每次尝试轮换 UA，降低单一指纹被识别概率。
            user_agent = random.choice(USER_AGENTS)
            # 按目标域名限速。
            await self._rate_limiter.acquire(urlsplit(url).hostname or "")
            try:
                # 记录单次请求开始时间。
                request_started = time.monotonic()
                # 获取共享 Session。
                session = await self._get_session()
                # 禁止自动重定向，由上层逐跳校验。
                async with session.get(
                    url,
                    headers=self._headers(user_agent),
                    allow_redirects=False,
                ) as response:
                    # 读取状态码。
                    status = response.status
                    # 将响应头转成大小写不敏感的普通字典。
                    response_headers = {key: value for key, value in response.headers.items()}
                    # 检查 Content-Length，超限时提前拒绝。
                    self._check_content_length(response_headers)
                    # 读取最多 max_bytes + 1 字节，多一个字节用于判断是否超限。
                    body = await response.content.read(self.config.max_bytes + 1)
                    # 超过上限时停止处理，避免内存继续增长。
                    if len(body) > self.config.max_bytes:
                        # 抛出明确错误。
                        raise CrawlError(
                            "响应体超过大小限制",
                            details={"url": url, "max_bytes": self.config.max_bytes},
                        )
                    # 记录每次请求的状态和耗时。
                    logger.debug(
                        "爬虫请求 attempt={} status={} elapsed_ms={} url={}",
                        attempt,
                        status,
                        int((time.monotonic() - request_started) * 1000),
                        url,
                    )
                    # 403 单独抛出，通常由反爬拦截导致。
                    if status == 403:
                        # 不进行无意义重试。
                        raise CrawlForbiddenError(
                            "目标网站拒绝访问（403）",
                            details={"url": url, "status_code": status},
                        )
                    # 404 属于永久性错误。
                    if status == 404:
                        # 不重试。
                        raise CrawlNotFoundError(
                            "目标页面不存在（404）",
                            details={"url": url, "status_code": status},
                        )
                    # 429 稍后重试，并尽量遵守 Retry-After。
                    if status == 429:
                        # 抛出模型层可识别的 HTTP 错误供重试分支捕获。
                        raise CrawlHTTPError(
                            "请求过于频繁（429）",
                            details={
                                "url": url,
                                "status_code": status,
                                "retry_after": response_headers.get("Retry-After", ""),
                                "retryable": True,
                            },
                        )
                    # 5xx 通常是临时故障，可重试。
                    if 500 <= status <= 599:
                        # 保留状态码。
                        raise CrawlHTTPError(
                            f"目标服务器错误（{status}）",
                            details={
                                "url": url,
                                "status_code": status,
                                "retryable": True,
                            },
                        )
                    # 其他 4xx 不重试。
                    if status >= 400:
                        # 统一成 HTTP 错误。
                        raise CrawlHTTPError(
                            f"目标返回 HTTP {status}",
                            details={"url": url, "status_code": status},
                        )
                    # 2xx 和 3xx 返回给重定向层。
                    return status, response_headers, body, user_agent
            except CrawlForbiddenError:
                # 403 不重试，直接向上抛。
                raise
            except CrawlNotFoundError:
                # 404 不重试。
                raise
            except CrawlHTTPError as exc:
                # 只重试明确标记 retryable 的状态。
                retryable = bool(exc.details.get("retryable"))
                # 保存最后错误。
                last_error = exc
                # 不可重试或次数用尽时抛出。
                if not retryable or attempt >= total_attempts:
                    # 直接结束。
                    raise
                # 如果服务端提供 Retry-After，优先使用。
                retry_after = self._parse_retry_after(exc.details.get("retry_after", ""))
                # 没有 Retry-After 时使用指数退避。
                delay = (
                    retry_after
                    if retry_after is not None
                    else self._retry_policy.delay_for_attempt(attempt)
                )
                # 记录重试日志。
                logger.warning(
                    "爬虫重试 status={} attempt={}/{} delay={:.2f}s url={}",
                    exc.details.get("status_code"),
                    attempt,
                    total_attempts,
                    delay,
                    url,
                )
                # 等待后继续。
                await asyncio.sleep(delay)
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                # 网络类异常可以重试。
                last_error = exc
                # 次数用尽时转换统一错误。
                if attempt >= total_attempts:
                    # 抛出带上下文的爬虫异常。
                    raise CrawlError(
                        f"网络请求失败: {exc.__class__.__name__}",
                        details={
                            "url": url,
                            "attempts": attempt,
                            "exception_type": exc.__class__.__name__,
                        },
                    ) from exc
                # 计算指数退避。
                delay = self._retry_policy.delay_for_attempt(attempt)
                # 网络错误记录 warning。
                logger.warning(
                    "爬虫网络重试 exception={} attempt={}/{} delay={:.2f}s url={}",
                    exc.__class__.__name__,
                    attempt,
                    total_attempts,
                    delay,
                    url,
                )
                # 等待后重试。
                await asyncio.sleep(delay)
        # 理论上不可达，保留统一异常便于静态检查。
        raise CrawlError(
            "网页请求重试后仍失败",
            details={"url": url, "last_error": str(last_error or "")},
        )

    def _check_content_length(self, headers: dict[str, str]) -> None:
        """根据 Content-Length 提前拒绝超大响应。"""

        # 读取头，找不到时返回空。
        raw_length = headers.get("Content-Length", "")
        # 非数字头直接忽略，实际读取时仍会检查。
        if not raw_length.isdigit():
            # 提前返回。
            return
        # 转整数比较。
        if int(raw_length) > self.config.max_bytes:
            # 抛出明确限制错误。
            raise CrawlError(
                "响应 Content-Length 超过大小限制",
                details={
                    "content_length": int(raw_length),
                    "max_bytes": self.config.max_bytes,
                },
            )

    @staticmethod
    def _parse_retry_after(value: Any) -> float | None:
        """解析 Retry-After 的秒数形式。"""

        # 转字符串并去空格。
        text = str(value or "").strip()
        # 仅支持数字秒数，HTTP 日期形式交给指数退避兜底。
        if not text.isdigit():
            # 无法解析时返回 None。
            return None
        # 限制最大等待 30 秒，避免恶意响应卡住任务。
        return min(30.0, float(text))

    @staticmethod
    def _decode_body(body: bytes, content_type: str) -> str:
        """识别 charset 并把响应体解码成字符串。"""

        # 先从 Content-Type 中读取 charset。
        match = re.search(r"charset=([\w-]+)", content_type, flags=re.IGNORECASE)
        # 没有响应头 charset 时，从 HTML meta 前 4096 字节中寻找。
        if not match:
            # 只扫描开头，避免大页面全量正则。
            head = body[:4096].decode("ascii", errors="ignore")
            # 支持 charset="gbk" 和 charset=gbk 两种形式。
            match = re.search(
                r"<meta[^>]+charset=[\"']?([\w-]+)",
                head,
                flags=re.IGNORECASE,
            )
        # 默认使用 UTF-8。
        encoding = match.group(1) if match else "utf-8"
        # 常见错误别名修正。
        normalized = encoding.lower()
        # gb2312 页面常包含 gbk 字符，使用 gbk 更稳。
        if normalized in {"gb2312", "gbk"}:
            # 统一为 gbk。
            encoding = "gbk"
        # 尝试解码，失败时使用替换字符，保证正文仍可分析。
        try:
            # errors=replace 不因少量坏字节丢弃整页。
            return body.decode(encoding, errors="replace")
        except LookupError:
            # 未知编码退回 UTF-8。
            return body.decode("utf-8", errors="replace")

    @staticmethod
    def _looks_like_anti_bot(extracted: ExtractedContent) -> bool:
        """根据正文长度和关键词识别常见访问挑战页。"""

        # 长正文通常不是纯验证码页；关键词可能只是文章讨论内容。
        if extracted.raw_text_length > 300:
            # 不判定为反爬。
            return False
        # 合并标题和正文并转小写。
        text = f"{extracted.title}\n{extracted.markdown}".lower()
        # 常见验证、Cloudflare 和中文站点拦截提示。
        patterns = (
            "captcha",
            "cf-chl",
            "checking your browser",
            "verify you are human",
            "access denied",
            "访问验证",
            "安全验证",
            "人机验证",
            "请开启javascript",
            "请启用javascript",
            "访问过于频繁",
            "环境异常",
        )
        # 任意关键词命中即判定。
        return any(pattern in text for pattern in patterns)

