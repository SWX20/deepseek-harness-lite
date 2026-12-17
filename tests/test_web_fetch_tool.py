"""网页读取工具测试。"""

import asyncio
import unittest
from types import SimpleNamespace

from harness_agent.core.presets import get_tool_preset
from harness_agent.core.registry import ToolContext, ToolRegistry
from harness_agent.core.exceptions import CrawlBlockedURLError, CrawlForbiddenError
from harness_agent.tools.crawler import CrawlService, CrawlerConfig
from tests.helpers import LocalTestServer


class NoopTracer:
    async def emit(self, event: str, **payload):
        return None


class WebFetchToolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.server = LocalTestServer()
        await self.server.start()
        self.crawler = CrawlService(
            CrawlerConfig(
                timeout_seconds=3,
                max_retries=0,
                host_interval_seconds=0,
                allow_private_network=True,
            )
        )

    async def asyncTearDown(self) -> None:
        await self.crawler.close()
        await self.server.stop()

    async def test_web_fetch_reads_page_without_persisting(self) -> None:
        registry = ToolRegistry()
        registry.discover("harness_agent.tools")
        registry.activate_preset(get_tool_preset("research"))

        result = await registry.execute(
            "web_fetch",
            {"url": self.server.url("/article"), "max_chars": 2000},
            ToolContext(
                session_id="web-fetch-test",
                tracer=NoopTracer(),
                services={"crawler": self.crawler, "storage": None},
            ),
        )

        self.assertIn("测试文章标题", result.content)
        self.assertIn("Agent 工程实践", result.content)
        self.assertEqual(result.structured_data["status_code"], 200)
        self.assertEqual(result.structured_data["final_url"], self.server.url("/article"))

    async def test_web_fetch_rejects_non_http_urls(self) -> None:
        registry = ToolRegistry()
        registry.discover("harness_agent.tools")
        registry.activate_preset(get_tool_preset("research"))

        with self.assertRaises(CrawlBlockedURLError):
            await registry.execute(
                "web_fetch",
                {"url": "file:///etc/passwd"},
                ToolContext(
                    session_id="web-fetch-test",
                    tracer=NoopTracer(),
                    services={"crawler": self.crawler},
                ),
            )

    async def test_web_fetch_reports_effective_server_limit(self) -> None:
        """请求正文上限高于服务端配置时，返回内容应说明实际截断上限。"""

        crawler = CrawlService(
            CrawlerConfig(
                timeout_seconds=3,
                max_retries=0,
                host_interval_seconds=0,
                allow_private_network=True,
                max_chars=1000,
            )
        )
        registry = ToolRegistry()
        registry.discover("harness_agent.tools")
        registry.activate_preset(get_tool_preset("research"))
        try:
            result = await registry.execute(
                "web_fetch",
                {"url": self.server.url("/article"), "max_chars": 5000},
                ToolContext(
                    session_id="web-fetch-limit-test",
                    tracer=NoopTracer(),
                    services={"crawler": crawler, "storage": None},
                ),
            )
        finally:
            await crawler.close()

        self.assertEqual(result.structured_data["requested_max_chars"], 5000)
        self.assertEqual(result.structured_data["effective_max_chars"], 1000)
        self.assertIn("服务端正文上限为 1000 字符", result.content)

    async def test_crawler_cache_reuses_recent_page(self) -> None:
        """同一 URL 在 TTL 内第二次读取应命中页面缓存。"""

        url = self.server.url("/article")
        first = await self.crawler.crawl(url)
        second = await self.crawler.crawl(url)

        self.assertEqual(self.server.counters.get("article"), 1)
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(second.markdown, first.markdown)

    async def test_web_fetch_falls_back_to_extractor_on_403(self) -> None:
        """直连遇到 403 拒绝访问时，应自动通过提取回退服务获取正文。"""

        class ForbiddenCrawler:
            config = CrawlerConfig(allow_private_network=True)

            async def validate_url(self, raw_url: str) -> str:
                return raw_url

            async def crawl(self, raw_url: str, *, max_chars: int | None = None):
                raise CrawlForbiddenError("目标网站拒绝访问（403）")

        class FakeExtractor:
            def __init__(self) -> None:
                self.calls: list[tuple[str, int]] = []

            async def extract(self, url: str, *, max_chars: int = 12000):
                self.calls.append((url, max_chars))
                return {
                    "url": url,
                    "title": "回退页面标题",
                    "markdown": "这是通过提取回退拿到的正文内容。",
                    "truncated": False,
                    "cached": False,
                }

        extractor = FakeExtractor()
        registry = ToolRegistry()
        registry.discover("harness_agent.tools")
        registry.activate_preset(get_tool_preset("research"))

        result = await registry.execute(
            "web_fetch",
            {"url": "https://example.org/protected", "max_chars": 4000},
            ToolContext(
                session_id="fallback-403-test",
                tracer=NoopTracer(),
                services={"crawler": ForbiddenCrawler(), "url_extractor": extractor},
            ),
        )

        self.assertEqual(extractor.calls, [("https://example.org/protected", 4000)])
        self.assertEqual(result.structured_data["fallback"], "tavily_extract")
        self.assertIn("回退页面标题", result.content)
        self.assertIn("这是通过提取回退拿到的正文内容。", result.content)

    async def test_web_fetch_fallback_includes_page_image_urls(self) -> None:
        """提取回退返回 images 时，web_fetch 应在正文末尾透出关键图片列表。"""

        class ForbiddenCrawler:
            config = CrawlerConfig(allow_private_network=True)

            async def validate_url(self, raw_url: str) -> str:
                return raw_url

            async def crawl(self, raw_url: str, *, max_chars: int | None = None):
                raise CrawlForbiddenError("目标网站拒绝访问（403）")

        class ImageExtractor:
            async def extract(self, url: str, *, max_chars: int = 12000):
                return {
                    "url": url,
                    "title": "图表页",
                    "markdown": "正文中包含关键经营数据。",
                    "truncated": False,
                    "cached": False,
                    "fallback": "tavily_extract",
                    "images": [
                        {"url": "https://example.org/charts/revenue.png", "alt": "营收趋势图"},
                        {"url": "https://example.org/charts/logo.png", "alt": "Logo"},
                    ],
                }

        registry = ToolRegistry()
        registry.discover("harness_agent.tools")
        registry.activate_preset(get_tool_preset("research"))
        result = await registry.execute(
            "web_fetch",
            {"url": "https://example.org/protected", "max_chars": 2000},
            ToolContext(
                session_id="fallback-image-list-test",
                tracer=NoopTracer(),
                services={
                    "crawler": ForbiddenCrawler(),
                    "url_extractor": ImageExtractor(),
                },
            ),
        )

        self.assertEqual(result.structured_data["fallback"], "tavily_extract")
        self.assertIn("页面关键图片：", result.content)
        self.assertIn("[营收趋势图](https://example.org/charts/revenue.png)", result.content)
        self.assertEqual(
            result.structured_data["images"],
            [
                {"url": "https://example.org/charts/revenue.png", "alt": "营收趋势图"},
                {"url": "https://example.org/charts/logo.png", "alt": "Logo"},
            ],
        )

    async def test_web_fetch_blocks_image_attachment_without_external_extractor(self) -> None:
        """图片附件链接应提示直接观察视觉输入，且绝不外发给第三方提取接口。"""

        class FakeExtractor:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def extract(self, url: str, *, max_chars: int = 12000):
                self.calls.append(url)
                return None

        extractor = FakeExtractor()
        attachment_url = "https://example.org/private/card.png?sig=secret"
        registry = ToolRegistry()
        registry.discover("harness_agent.tools")
        registry.activate_preset(get_tool_preset("research"))

        result = await registry.execute(
            "web_fetch",
            {"url": attachment_url},
            ToolContext(
                session_id="image-attachment-test",
                tracer=NoopTracer(),
                services={
                    "crawler": self.crawler,
                    "url_extractor": extractor,
                    "runner_attachment_urls": {attachment_url},
                },
            ),
        )

        self.assertTrue(result.is_error)
        self.assertTrue(result.structured_data["is_image_attachment"])
        self.assertIn("视觉输入", result.content)
        self.assertEqual(extractor.calls, [])

    async def test_web_fetch_does_not_fallback_on_blocked_ssrf_url(self) -> None:
        """命中内网 SSRF 安全限制时，必须直接拒绝且不触发外部提取回退。"""

        class FakeExtractor:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def extract(self, url: str, *, max_chars: int = 12000):
                self.calls.append(url)
                return {"url": url, "title": "不应返回", "markdown": "不应返回"}

        extractor = FakeExtractor()
        strict_crawler = CrawlService(
            CrawlerConfig(
                timeout_seconds=3,
                max_retries=0,
                host_interval_seconds=0,
                allow_private_network=False,
            )
        )
        registry = ToolRegistry()
        registry.discover("harness_agent.tools")
        registry.activate_preset(get_tool_preset("research"))
        try:
            with self.assertRaises(CrawlBlockedURLError):
                await registry.execute(
                    "web_fetch",
                    {"url": "http://127.0.0.1:8080/internal"},
                    ToolContext(
                        session_id="ssrf-no-fallback-test",
                        tracer=NoopTracer(),
                        services={
                            "crawler": strict_crawler,
                            "url_extractor": extractor,
                        },
                    ),
                )
        finally:
            await strict_crawler.close()

        self.assertEqual(extractor.calls, [])

    async def test_web_fetch_falls_back_to_extractor_on_direct_timeout(self) -> None:
        """直连请求超时时，应快速回退到提取服务获取正文而不是拖满整个工具超时。"""

        class SlowCrawler:
            config = CrawlerConfig(timeout_seconds=0.05, allow_private_network=True)

            async def validate_url(self, raw_url: str) -> str:
                return raw_url

            async def crawl(
                self,
                raw_url: str,
                *,
                max_chars: int | None = None,
                max_retries_override: int | None = None,
            ):
                await asyncio.sleep(0.5)
                raise AssertionError("不应走到此处")

        class FakeExtractor:
            def __init__(self) -> None:
                self.calls: list[tuple[str, int]] = []

            async def extract(self, url: str, *, max_chars: int = 12000):
                self.calls.append((url, max_chars))
                return {
                    "url": url,
                    "title": "慢站点回退标题",
                    "markdown": "直连超时后通过提取服务拿到的正文。",
                    "truncated": False,
                    "cached": False,
                }

        extractor = FakeExtractor()
        registry = ToolRegistry()
        registry.discover("harness_agent.tools")
        registry.activate_preset(get_tool_preset("research"))

        result = await registry.execute(
            "web_fetch",
            {"url": "https://example.org/slow-page", "max_chars": 3000},
            ToolContext(
                session_id="timeout-fallback-test",
                tracer=NoopTracer(),
                services={"crawler": SlowCrawler(), "url_extractor": extractor},
            ),
        )

        self.assertEqual(extractor.calls, [("https://example.org/slow-page", 3000)])
        self.assertEqual(result.structured_data["fallback"], "tavily_extract")
        self.assertIn("直连超时后通过提取服务拿到的正文。", result.content)

    async def test_web_fetch_forwards_focus_when_supported_and_keeps_legacy_stubs_compatible(
        self,
    ) -> None:
        """web_fetch 应在直连与回退服务支持 focus 时透传该参数，同时兼容无 focus 签名的实现。"""

        class FocusAwareCrawler:
            config = CrawlerConfig(allow_private_network=True, max_chars=12000)

            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            async def validate_url(self, raw_url: str) -> str:
                return raw_url

            async def crawl(
                self,
                raw_url: str,
                *,
                max_chars: int | None = None,
                max_retries_override: int | None = None,
                focus: str | None = None,
            ):
                self.calls.append(
                    {
                        "url": raw_url,
                        "max_chars": max_chars,
                        "focus": focus,
                    }
                )
                if raw_url.endswith("/blocked"):
                    raise CrawlForbiddenError("403")
                from datetime import datetime, timezone
                from harness_agent.tools.crawler import CrawlPage
                from harness_agent.utils.html_extract import ExtractedContent

                return CrawlPage.from_extracted(
                    requested_url=raw_url,
                    final_url=raw_url,
                    status_code=200,
                    extracted=ExtractedContent(
                        title="直连焦点页面",
                        markdown=f"焦点命中：{focus}",
                        raw_text_length=40,
                        truncated=True,
                    ),
                    fetched_at=datetime.now(timezone.utc),
                    elapsed_ms=1,
                    user_agent="test-ua",
                    response_bytes=40,
                )

        class FocusAwareExtractor:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            async def extract(
                self,
                url: str,
                *,
                max_chars: int = 12000,
                focus: str | None = None,
            ):
                self.calls.append({"url": url, "max_chars": max_chars, "focus": focus})
                return {
                    "url": url,
                    "title": "回退焦点页面",
                    "markdown": f"回退命中：{focus}",
                    "truncated": True,
                    "cached": False,
                }

        crawler = FocusAwareCrawler()
        extractor = FocusAwareExtractor()
        registry = ToolRegistry()
        registry.discover("harness_agent.tools")
        registry.activate_preset(get_tool_preset("research"))

        direct = await registry.execute(
            "web_fetch",
            {"url": "https://example.org/direct", "max_chars": 3500, "focus": "上市开支"},
            ToolContext(
                session_id="focus-direct",
                tracer=NoopTracer(),
                services={"crawler": crawler, "url_extractor": extractor},
            ),
        )
        fallback = await registry.execute(
            "web_fetch",
            {"url": "https://example.org/blocked", "max_chars": 3500, "focus": "Listing expenses"},
            ToolContext(
                session_id="focus-fallback",
                tracer=NoopTracer(),
                services={"crawler": crawler, "url_extractor": extractor},
            ),
        )

        self.assertEqual(crawler.calls[0]["focus"], "上市开支")
        self.assertIn("焦点命中：上市开支", direct.content)
        self.assertEqual(extractor.calls[0]["focus"], "Listing expenses")
        self.assertIn("回退命中：Listing expenses", fallback.content)

    async def test_web_fetch_content_includes_page_image_urls(self) -> None:
        """web_fetch 返回文本应列出页面关键图片，供模型决定是否继续 inspect_image。"""

        class ImageCrawler:
            config = CrawlerConfig(allow_private_network=True, max_chars=12000)

            async def validate_url(self, raw_url: str) -> str:
                return raw_url

            async def crawl(self, raw_url, *, max_chars=None, focus=None, max_retries_override=None):
                return SimpleNamespace(
                    requested_url=raw_url,
                    final_url=raw_url,
                    status_code=200,
                    title="图片页面",
                    markdown="页面正文。",
                    truncated=False,
                    cached=False,
                    elapsed_ms=1,
                    images=[
                        {"url": "https://img.example/chart.png", "alt": "营收图表"},
                    ],
                )

        registry = ToolRegistry()
        registry.discover("harness_agent.tools")
        registry.activate_preset(get_tool_preset("research"))
        result = await registry.execute(
            "web_fetch",
            {"url": "https://example.org/report", "max_chars": 2000},
            ToolContext(
                session_id="image-list-test",
                tracer=NoopTracer(),
                services={"crawler": ImageCrawler()},
            ),
        )

        self.assertIn("页面关键图片", result.content)
        self.assertIn("[营收图表](https://img.example/chart.png)", result.content)


if __name__ == "__main__":
    unittest.main()
