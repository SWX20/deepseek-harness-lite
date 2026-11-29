"""爬虫工具测试。"""

# unittest 标准库。
import unittest

# 异常类型。
from harness_agent.core.exceptions import (
    CrawlAntiBotError,
    CrawlNotFoundError,
)
# 爬虫服务与配置。
from harness_agent.tools.crawler import CrawlService, CrawlerConfig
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


if __name__ == "__main__":
    # 直接运行。
    unittest.main()

