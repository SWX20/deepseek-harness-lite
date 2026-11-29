"""网页读取工具测试。"""

import unittest

from harness_agent.core.presets import get_tool_preset
from harness_agent.core.registry import ToolContext, ToolRegistry
from harness_agent.core.exceptions import CrawlBlockedURLError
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


if __name__ == "__main__":
    unittest.main()
