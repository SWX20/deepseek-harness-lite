"""多查询搜索深度选择的单元测试。"""

from types import SimpleNamespace
import unittest

from harness_agent.core.exceptions import CrawlForbiddenError
from harness_agent.core.registry import ToolContext
from harness_agent.tools.websearch import MultiBackendSearch, TavilySearch, WebSearchResult
from harness_agent.tools.websearch_tool import WebSearchArgs, websearch


class _RecordingTavily(TavilySearch):
    """记录每次调用深度的 Tavily 替身，不发起真实网络请求。"""

    def __init__(self) -> None:
        super().__init__(api_key="dummy-key")
        self.calls: list[tuple[str, str]] = []

    async def search(self, query, *, limit=5, time_range=None, search_depth=None):  # type: ignore[override]
        depth = search_depth or self.search_depth
        self.calls.append((query, depth))
        return [
            WebSearchResult(
                title=f"结果 {query}",
                url=f"https://example.com/{len(self.calls)}",
                snippet="摘要",
                sources=[self.name],
            )
        ]


class SecondaryDepthTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_additional_query_uses_advanced_and_second_uses_basic_depth(
        self,
    ) -> None:
        """主查询和首个补充查询使用 advanced，第二条补充查询降级为 basic。"""

        backend = _RecordingTavily()
        search = MultiBackendSearch([backend], cache_ttl_seconds=0)
        await search.search("主查询", limit=3, additional_queries=["补充一", "补充二"])
        depths = dict(backend.calls)
        self.assertEqual(depths["主查询"], "advanced")
        self.assertEqual(depths["补充一"], "advanced")
        self.assertEqual(depths["补充二"], "basic")

    async def test_websearch_skips_extractor_fallback_when_snippet_already_rich(self) -> None:
        """首条高级搜索摘要已超过 500 字时，直连受限后不应额外消耗 Tavily Extract 额度。"""

        class RichBackend:
            name = "tavily"

            async def search(self, query, *, limit=5, time_range=None):
                return [
                    WebSearchResult(
                        title="充实摘要条目",
                        url="https://example.com/rich",
                        snippet="甲" * 600,
                        sources=["tavily"],
                    )
                ]

        class BlockedCrawler:
            async def crawl(self, url, **kwargs):
                raise CrawlForbiddenError("403")

        extract_calls: list[str] = []

        class SpyExtractor:
            async def extract(self, url, **kwargs):
                extract_calls.append(url)
                return {"url": url, "title": "t", "markdown": "正文"}

        result = await websearch(
            WebSearchArgs(query="rich snippet test"),
            ToolContext(
                session_id="rich-test",
                tracer=None,
                services={
                    "websearch": MultiBackendSearch([RichBackend()], cache_ttl_seconds=0),
                    "crawler": BlockedCrawler(),
                    "url_extractor": SpyExtractor(),
                    "websearch_prefetch_results": 1,
                },
            ),
        )
        self.assertFalse(result.is_error)
        self.assertEqual(extract_calls, [])


if __name__ == "__main__":
    unittest.main()
