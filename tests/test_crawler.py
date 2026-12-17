"""爬虫工具测试。"""

from aiohttp import web

# asyncio 用于验证并发 singleflight 请求合并。
import asyncio
# unittest 标准库。
import unittest

# 异常类型。
from harness_agent.core.exceptions import (
    CrawlAntiBotError,
    CrawlNotFoundError,
)
# 爬虫服务与配置。
from harness_agent.tools.crawler import (
    USER_AGENTS,
    CrawlService,
    CrawlerConfig,
    _SUPPORTS_BROTLI,
)
# 本地测试服务。
from tests.helpers import LocalTestServer


class CrawlerTests(unittest.IsolatedAsyncioTestCase):
    """验证抓取、清洗、重定向、重试和错误分类。"""

    async def asyncSetUp(self) -> None:
        """启动本地服务。"""

        # 创建服务。
        self.server = LocalTestServer()
        # 启动。
        await self.server.start()

    async def asyncTearDown(self) -> None:
        """关闭本地服务。"""

        # 清理连接。
        await self.server.stop()

    def _crawler(self, retries: int = 1) -> CrawlService:
        """创建允许私网、无限速的测试爬虫。"""

        # 测试需要访问 127.0.0.1。
        return CrawlService(
            CrawlerConfig(
                timeout_seconds=3,
                max_retries=retries,
                max_concurrency=4,
                host_interval_seconds=0,
                max_redirects=3,
                max_bytes=1024 * 1024,
                max_chars=12000,
                allow_private_network=True,
                retry_base_delay_seconds=0.01,
                retry_max_delay_seconds=0.05,
            )
        )

    async def test_crawl_clean_article(self) -> None:
        """抓取正文并过滤导航、广告和 footer。"""

        # 创建爬虫。
        crawler = self._crawler()
        try:
            # 抓取文章。
            page = await crawler.crawl(self.server.url("/article"))
        finally:
            # 释放 Session。
            await crawler.close()
        # 状态码正确。
        self.assertEqual(page.status_code, 200)
        # 标题正确。
        self.assertEqual(page.title, "测试文章标题")
        # 正文包含核心段落。
        self.assertIn("这是正文第一段", page.markdown)
        # 过滤导航。
        self.assertNotIn("导航链接", page.markdown)
        # 过滤广告。
        self.assertNotIn("立即购买", page.markdown)
        # 指纹长度为 SHA-256。
        self.assertEqual(len(page.url_hash), 64)
        # 内容指纹长度正确。
        self.assertEqual(len(page.content_hash), 64)

    async def test_redirect_followed(self) -> None:
        """302 重定向后的最终 URL 会被记录。"""

        # 创建爬虫。
        crawler = self._crawler()
        try:
            # 抓取重定向链接。
            page = await crawler.crawl(self.server.url("/redirect"))
        finally:
            # 关闭。
            await crawler.close()
        # 最终 URL 指向文章页。
        self.assertTrue(page.final_url.endswith("/article"))
        # 内容已经抓取。
        self.assertIn("Agent 工程实践", page.markdown)

    async def test_retry_on_temporary_503(self) -> None:
        """两次 503 后通过重试成功。"""

        # 重试 2 次，足够覆盖两次 503。
        crawler = self._crawler(retries=2)
        try:
            # 请求故障页面。
            page = await crawler.crawl(self.server.url("/flaky"))
        finally:
            # 关闭。
            await crawler.close()
        # 最终成功。
        self.assertEqual(page.status_code, 200)
        # 服务端实际请求三次。
        self.assertEqual(self.server.counters["flaky"], 3)

    async def test_404_is_classified_without_retry(self) -> None:
        """404 抛出专用异常且不会重试。"""

        # 创建爬虫。
        crawler = self._crawler(retries=3)
        try:
            # 期望 CrawlNotFoundError。
            with self.assertRaises(CrawlNotFoundError):
                # 请求不存在页面。
                await crawler.crawl(self.server.url("/missing"))
        finally:
            # 关闭。
            await crawler.close()

    async def test_anti_bot_page_is_detected(self) -> None:
        """验证码关键词页被识别为反爬。"""

        # 创建爬虫。
        crawler = self._crawler()
        try:
            # 期望 CrawlAntiBotError。
            with self.assertRaises(CrawlAntiBotError):
                # 请求挑战页。
                await crawler.crawl(self.server.url("/challenge"))
        finally:
            # 关闭。
            await crawler.close()

    def test_accept_encoding_matches_brotli_availability(self) -> None:
        """请求头压缩编码应匹配运行环境解压能力，且 UA 池全部为合法桌面标识。"""

        crawler = self._crawler()
        headers = crawler._headers(USER_AGENTS[0])
        if _SUPPORTS_BROTLI:
            self.assertIn("br", headers["Accept-Encoding"])
        else:
            self.assertEqual(headers["Accept-Encoding"], "gzip, deflate")

        for ua in USER_AGENTS:
            self.assertNotIn("iPhone", ua)
            self.assertFalse("AppleWebKit" in ua and "Firefox/" in ua)

    async def test_crawl_accepts_json_api_and_supports_focus(self) -> None:
        """公开 application/json 接口应可直接抓取，且支持 focus 定位超长文本。"""

        app = web.Application()

        async def json_handler(_request: web.Request) -> web.Response:
            return web.json_response({"name": "赵泠", "answer_count": 21477})

        async def long_html_handler(_request: web.Request) -> web.Response:
            filler = "".join(f"<p>第 {i} 段冗长背景叙述，用于填充 HTML 页面正文长度以便触发焦点截取。</p>" for i in range(1, 50))
            return web.Response(
                text=(
                    "<html><head><title>长文档</title></head><body>"
                    f"<p>开头单位说明：千美元</p>{filler}"
                    "<p>末段核心数据：上市开支 5,733 千美元。</p>"
                    "</body></html>"
                ),
                content_type="text/html",
                charset="utf-8",
            )

        app.router.add_get("/api/member", json_handler)
        app.router.add_get("/long", long_html_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        crawler = self._crawler()
        try:
            json_page = await crawler.crawl(f"http://127.0.0.1:{port}/api/member")
            focused_page = await crawler.crawl(
                f"http://127.0.0.1:{port}/long",
                max_chars=1000,
                focus="上市开支",
            )
        finally:
            await crawler.close()
            await runner.cleanup()

        self.assertEqual(json_page.status_code, 200)
        self.assertIn("21477", json_page.markdown)
        self.assertTrue(focused_page.truncated)
        self.assertIn("5,733 千美元", focused_page.markdown)

    async def test_concurrent_focus_requests_share_single_network_fetch(self) -> None:
        """同一 URL 不同 focus/max_chars 并发请求应只产生一次真实 HTTP 抓取。"""

        app = web.Application()
        calls = 0

        async def long_html_handler(_request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            filler = "".join(
                f"<p>第 {index} 段常规披露内容，用于扩充页面长度，不包含核心关键词。</p>"
                for index in range(1, 60)
            )
            return web.Response(
                text=(
                    "<html><head><title>并发抓取缓存测试</title></head><body>"
                    f"{filler}"
                    "<p>研发开支：296,870 千美元。</p>"
                    f"{filler}"
                    "<p>上市开支：5,733 千美元。</p>"
                    "</body></html>"
                ),
                content_type="text/html",
                charset="utf-8",
            )

        app.router.add_get("/long", long_html_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        crawler = self._crawler()
        url = f"http://127.0.0.1:{port}/long#section"
        try:
            research_page, listing_page = await asyncio.gather(
                crawler.crawl(
                    url,
                    max_chars=900,
                    focus="研发开支",
                ),
                crawler.crawl(
                    url,
                    max_chars=1400,
                    focus="上市开支",
                ),
            )
        finally:
            await crawler.close()
            await runner.cleanup()

        self.assertEqual(calls, 1)
        self.assertIn("296,870 千美元", research_page.markdown)
        self.assertIn("5,733 千美元", listing_page.markdown)

    async def test_singleflight_waiter_cancel_does_not_cancel_first_request(self) -> None:
        """并发等待方取消时，不应连带取消共享抓取任务。"""

        app = web.Application()
        calls = 0

        async def slow_handler(_request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.12)
            return web.Response(
                text="<article><p>共享抓取结果正文内容足够长，可以正常提取页面。</p></article>",
                content_type="text/html",
                charset="utf-8",
            )

        app.router.add_get("/slow", slow_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        crawler = self._crawler()
        try:
            first = asyncio.create_task(crawler.crawl(f"http://127.0.0.1:{port}/slow"))
            await asyncio.sleep(0.02)
            second = asyncio.create_task(crawler.crawl(f"http://127.0.0.1:{port}/slow"))
            await asyncio.sleep(0.02)
            second.cancel()
            page = await first
        finally:
            await crawler.close()
            await runner.cleanup()

        self.assertEqual(calls, 1)
        self.assertIn("共享抓取结果正文", page.markdown)

    async def test_long_page_first_small_request_keeps_tail_for_later_focus(self) -> None:
        """首次用小 max_chars 抓取后，页尾内容仍应保留供后续 focus 请求命中。"""

        app = web.Application()

        async def long_handler(_request: web.Request) -> web.Response:
            filler = "".join(
                f"<p>第 {index} 段普通内容，用于让页面超过首次请求截断长度。</p>"
                for index in range(1, 60)
            )
            return web.Response(
                text=(
                    "<article>"
                    f"{filler}"
                    "<p>页尾关键数据：上市开支 5,733 千美元。</p>"
                    "</article>"
                ),
                content_type="text/html",
                charset="utf-8",
            )

        app.router.add_get("/long", long_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        crawler = self._crawler()
        try:
            first = await crawler.crawl(
                f"http://127.0.0.1:{port}/long",
                max_chars=1000,
            )
            second = await crawler.crawl(
                f"http://127.0.0.1:{port}/long",
                max_chars=1200,
                focus="上市开支",
            )
        finally:
            await crawler.close()
            await runner.cleanup()

        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertIn("5,733 千美元", second.markdown)


if __name__ == "__main__":
    # 直接运行。
    unittest.main()

