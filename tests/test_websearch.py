"""网页搜索工具测试。"""

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web

from harness_agent.core.agent import Agent, AgentConfig
from harness_agent.core.exceptions import WebSearchError
from harness_agent.core.presets import get_tool_preset
from harness_agent.core.registry import ToolContext, ToolRegistry
from harness_agent.core.schemas import ModelResponse, ToolCall
from harness_agent.core.session import SessionManager
from harness_agent.core.tracing import TraceRecorder
from harness_agent.tools.websearch_tool import WebSearchArgs, websearch
from harness_agent.tools.websearch import (
    DuckDuckGoSearch,
    MultiBackendSearch,
    TavilySearch,
    WebSearchResult,
    parse_duckduckgo_html,
)
from tests.helpers import ScriptedModelAdapter


SEARCH_HTML = """
<div class="result">
  <a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Farticle">
    Example <b>Article</b>
  </a>
  <a class="result__snippet">An <b>useful</b> snippet.</a>
</div>
<div class="result">
  <a class="result__a" href="javascript:alert(1)">Invalid result</a>
</div>
"""


class WebSearchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.received_query: str | None = None
        self.received_time_filter: str | None = None
        self.received_tavily_payload: dict[str, object] | None = None
        self.flaky_attempts = 0
        self.missing_attempts = 0
        app = web.Application()
        app.router.add_post("/html/", self.search_handler)
        app.router.add_post("/html/flaky/", self.flaky_handler)
        app.router.add_post("/html/missing/", self.missing_handler)
        app.router.add_post("/api/search", self.tavily_handler)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.endpoint = f"http://127.0.0.1:{port}/html/"

    async def asyncTearDown(self) -> None:
        await self.runner.cleanup()

    async def search_handler(self, request: web.Request) -> web.Response:
        form = await request.post()
        self.received_query = str(form.get("q", ""))
        self.received_time_filter = str(form.get("df")) if form.get("df") else None
        return web.Response(text=SEARCH_HTML, content_type="text/html", charset="utf-8")

    async def tavily_handler(self, request: web.Request) -> web.Response:
        self.received_tavily_payload = await request.json()
        return web.json_response(
            {
                "results": [
                    {
                        "title": "Tavily Article",
                        "url": "https://example.com/article?utm_source=tavily",
                        "content": "A useful Tavily result.",
                    },
                    {
                        "title": "Invalid URL",
                        "url": "javascript:alert(1)",
                        "content": "Must be filtered.",
                    },
                ]
            }
        )

    async def flaky_handler(self, request: web.Request) -> web.Response:
        """前两次返回 503，第三次返回正常搜索结果。"""

        self.flaky_attempts += 1
        if self.flaky_attempts < 3:
            return web.Response(
                status=503,
                text="temporary",
                headers={"Retry-After": "0"},
            )
        return web.Response(text=SEARCH_HTML, content_type="text/html", charset="utf-8")

    async def missing_handler(self, request: web.Request) -> web.Response:
        """始终返回不可重试的 404。"""

        self.missing_attempts += 1
        return web.Response(status=404, text="not found")

    def test_parser_decodes_redirect_and_rejects_non_http_results(self) -> None:
        results = parse_duckduckgo_html(SEARCH_HTML)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "Example Article")
        self.assertEqual(results[0].url, "https://example.com/article")
        self.assertEqual(results[0].snippet, "An useful snippet.")

    async def test_search_posts_query_and_parses_results(self) -> None:
        service = DuckDuckGoSearch(endpoint=self.endpoint, timeout_seconds=2)

        results = await service.search("  example query  ", limit=3, time_range="week")

        self.assertEqual(self.received_query, "example query")
        self.assertEqual(self.received_time_filter, "w")
        self.assertEqual(results[0].url, "https://example.com/article")

    async def test_tavily_posts_query_and_filters_invalid_result_urls(self) -> None:
        service = TavilySearch(
            api_key="test-key",
            endpoint=self.endpoint.replace("/html/", "/api/search"),
            timeout_seconds=2,
        )

        results = await service.search("  example query  ", limit=3, time_range="month")

        self.assertEqual(self.received_tavily_payload["query"], "example query")
        self.assertEqual(self.received_tavily_payload["api_key"], "test-key")
        self.assertEqual(self.received_tavily_payload["time_range"], "month")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].sources, ["tavily"])
        self.assertTrue(results[0].url.startswith("https://example.com/"))

    async def test_duckduckgo_retries_503_and_then_succeeds(self) -> None:
        """搜索后端遇到 503 时按 Retry-After 重试。"""

        service = DuckDuckGoSearch(
            endpoint=self.endpoint.replace("/html/", "/html/flaky/"),
            timeout_seconds=2,
            max_retries=2,
            retry_base_delay_seconds=0.001,
        )

        results = await service.search("example query", limit=3)

        self.assertEqual(self.flaky_attempts, 3)
        self.assertEqual(results[0].url, "https://example.com/article")

    async def test_duckduckgo_does_not_retry_client_errors(self) -> None:
        """404 属于不可重试错误，只请求一次。"""

        service = DuckDuckGoSearch(
            endpoint=self.endpoint.replace("/html/", "/html/missing/"),
            timeout_seconds=2,
            max_retries=3,
            retry_base_delay_seconds=0.001,
        )

        with self.assertRaises(WebSearchError):
            await service.search("example query", limit=3)

        self.assertEqual(self.missing_attempts, 1)

    async def test_multi_backend_fuses_duplicate_results_and_rrf_ranks(self) -> None:
        class FakeBackend:
            def __init__(self, name: str, results: list[WebSearchResult]) -> None:
                self.name = name
                self.results = results

            async def search(
                self,
                query: str,
                *,
                limit: int = 5,
                time_range: str | None = None,
            ):
                return self.results[:limit]

        result_a = WebSearchResult(
            title="A",
            url="https://example.com/a",
            sources=["duckduckgo"],
        )
        result_b = WebSearchResult(
            title="B",
            url="https://example.com/b",
            sources=["duckduckgo"],
        )
        duplicate_b = WebSearchResult(
            title="B from Tavily",
            url="https://example.com/b?utm_source=tavily",
            snippet="Found by both.",
            sources=["tavily"],
        )
        result_c = WebSearchResult(
            title="C",
            url="https://example.com/c",
            sources=["tavily"],
        )
        service = MultiBackendSearch(
            [
                FakeBackend("duckduckgo", [result_a, result_b]),
                FakeBackend("tavily", [duplicate_b, result_c]),
            ]
        )

        response = await service.search("example query", limit=3, time_range="week")

        self.assertEqual(response.successful_backends, ["duckduckgo", "tavily"])
        self.assertEqual(response.failed_backends, {})
        self.assertEqual(response.results[0].url, "https://example.com/b")
        self.assertEqual(response.results[0].sources, ["duckduckgo", "tavily"])
        self.assertEqual(response.results[0].snippet, "Found by both.")
        self.assertEqual(
            sum(
                item.url.startswith("https://example.com/b")
                for item in response.results
            ),
            1,
        )

    async def test_multi_backend_cache_avoids_duplicate_search(self) -> None:
        """相同查询在 TTL 内应直接命中缓存。"""

        class CountingBackend:
            name = "test"

            def __init__(self) -> None:
                self.calls = 0

            async def search(self, query, *, limit=5, time_range=None):
                self.calls += 1
                return [
                    WebSearchResult(
                        title="Cached result",
                        url="https://example.com/cache",
                        sources=[self.name],
                    )
                ]

        backend = CountingBackend()
        service = MultiBackendSearch(
            [backend],
            cache_ttl_seconds=60,
            cache_size=8,
        )

        first = await service.search("cache query", limit=3)
        second = await service.search("  cache   query  ", limit=3)

        self.assertEqual(backend.calls, 1)
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(second.results[0].url, "https://example.com/cache")

    async def test_multi_backend_limits_results_per_domain(self) -> None:
        """融合结果应限制单域名占比，优先保留其他来源。"""

        class StaticBackend:
            name = "test"

            async def search(self, query, *, limit=5, time_range=None):
                return [
                    WebSearchResult(
                        title=f"Same {index}",
                        url=f"https://same.example.com/{index}",
                        sources=[self.name],
                    )
                    for index in range(3)
                ] + [
                    WebSearchResult(
                        title="Other",
                        url="https://other.example.org/article",
                        sources=[self.name],
                    )
                ]

        service = MultiBackendSearch([StaticBackend()], max_per_domain=2)
        response = await service.search("domain diversity", limit=3)
        urls = [result.url for result in response.results]

        self.assertEqual(len(urls), 3)
        self.assertIn("https://other.example.org/article", urls)
        self.assertLessEqual(
            sum("same.example.com" in url for url in urls),
            2,
        )

    async def test_websearch_expands_queries_concurrently_and_fuses_results(self) -> None:
        class MultiQueryBackend:
            name = "test"

            def __init__(self) -> None:
                self.queries: list[str] = []
                self.both_started = asyncio.Event()

            async def search(
                self,
                query: str,
                *,
                limit: int = 5,
                time_range: str | None = None,
            ):
                self.queries.append(query)
                if len(self.queries) == 2:
                    self.both_started.set()
                await asyncio.wait_for(self.both_started.wait(), timeout=0.5)
                if query == "main question":
                    return [
                        WebSearchResult(
                            title="Shared result",
                            url="https://example.com/shared",
                            snippet="short",
                            sources=[self.name],
                        )
                    ]
                return [
                    WebSearchResult(
                        title="Shared result",
                        url="https://example.com/shared",
                        snippet="A longer, more useful supporting summary.",
                        sources=[self.name],
                    ),
                    WebSearchResult(
                        title="Variant result",
                        url="https://example.com/variant",
                        sources=[self.name],
                    ),
                ]

        backend = MultiQueryBackend()
        service = MultiBackendSearch([backend])
        args = WebSearchArgs(
            query="main question",
            additional_queries=["related angle", " MAIN   QUESTION "],
        )
        result = await websearch(
            args,
            ToolContext(
                session_id="multi-query-test",
                tracer=None,
                services={"websearch": service},
            ),
        )

        self.assertCountEqual(backend.queries, ["main question", "related angle"])
        self.assertEqual(
            result.structured_data["searched_queries"],
            ["main question", "related angle"],
        )
        merged = result.structured_data["results"][0]
        self.assertEqual(merged["url"], "https://example.com/shared")
        self.assertEqual(
            merged["snippet"],
            "A longer, more useful supporting summary.",
        )

    async def test_multi_backend_rejects_too_many_additional_queries(self) -> None:
        service = MultiBackendSearch(
            [
                DuckDuckGoSearch(
                    endpoint=self.endpoint,
                    timeout_seconds=2,
                )
            ]
        )

        with self.assertRaises(WebSearchError):
            await service.search(
                "main question",
                additional_queries=["one", "two", "three"],
            )

    async def test_websearch_tool_falls_back_to_model_knowledge(self) -> None:
        """搜索整体失败时，工具应要求模型基于已有知识回答。"""

        class FailingSearch:
            async def search(self, *args, **kwargs):
                raise WebSearchError(
                    "所有搜索后端均请求失败",
                    details={"backend_errors": {"duckduckgo": "TimeoutError"}},
                )

        result = await websearch(
            WebSearchArgs(query="今天的新闻"),
            ToolContext(
                session_id="search-fallback-test",
                tracer=None,
                services={"websearch": FailingSearch()},
            ),
        )

        self.assertTrue(result.is_error)
        self.assertTrue(result.structured_data["search_unavailable"])
        self.assertEqual(
            result.structured_data["failed_backends"],
            {"duckduckgo": "TimeoutError"},
        )
        self.assertIn("基于你已有的知识", result.content)
        self.assertIn("未能联网核实", result.content)

    async def test_websearch_prefetches_top_page(self) -> None:
        """搜索工具应自动预读最相关页面的正文。"""

        class StaticBackend:
            name = "test"

            async def search(self, query, *, limit=5, time_range=None):
                return [
                    WebSearchResult(
                        title="Top result",
                        url="https://example.com/top",
                        snippet="short summary",
                        sources=[self.name],
                    )
                ]

        class FakeCrawler:
            def __init__(self) -> None:
                self.calls: list[tuple[str, int | None]] = []

            async def crawl(self, url, *, max_chars=None, max_retries_override=None):
                self.calls.append((url, max_chars))
                return SimpleNamespace(
                    title="Fetched page",
                    final_url=url,
                    status_code=200,
                    markdown="这是预读得到的正文内容。" * 30,
                    truncated=False,
                    cached=False,
                    requested_url=url,
                    elapsed_ms=1,
                )

        crawler = FakeCrawler()
        result = await websearch(
            WebSearchArgs(query="prefetch test"),
            ToolContext(
                session_id="prefetch-test",
                tracer=None,
                services={
                    "websearch": MultiBackendSearch([StaticBackend()]),
                    "crawler": crawler,
                    "websearch_prefetch_results": 1,
                    "websearch_prefetch_timeout_seconds": 1,
                    "websearch_prefetch_max_chars": 500,
                },
            ),
        )

        self.assertEqual(crawler.calls, [("https://example.com/top", 500)])
        self.assertIn("深层正文摘录", result.content)
        self.assertIn("这是预读得到的正文内容", result.content)
        self.assertEqual(
            result.structured_data["prefetched_pages"][0]["title"],
            "Fetched page",
        )

    async def test_multiquery_partial_failure_keeps_successful_backend(self) -> None:
        class PartiallyFailingBackend:
            name = "test"

            async def search(
                self,
                query: str,
                *,
                limit: int = 5,
                time_range: str | None = None,
            ):
                if query == "variant":
                    raise WebSearchError(
                        "temporary failure",
                        details={"status_code": 429},
                    )
                return [
                    WebSearchResult(
                        title="Available result",
                        url="https://example.com/available",
                        sources=[self.name],
                    )
                ]

        response = await MultiBackendSearch(
            [PartiallyFailingBackend()]
        ).search("main", additional_queries=["variant"])

        self.assertEqual(response.successful_backends, ["test"])
        self.assertEqual(response.failed_backends, {})
        self.assertEqual(
            response.failed_queries,
            {"test:query_2": "WebSearchError (HTTP 429)"},
        )
        self.assertEqual(len(response.results), 1)

    async def test_multi_backend_returns_partial_results_when_one_backend_fails(self) -> None:
        class SuccessfulBackend:
            name = "duckduckgo"

            async def search(
                self,
                query: str,
                *,
                limit: int = 5,
                time_range: str | None = None,
            ):
                return [
                    WebSearchResult(
                        title="Available result",
                        url="https://example.com",
                        sources=[self.name],
                    )
                ]

        class FailedBackend:
            name = "tavily"

            async def search(
                self,
                query: str,
                *,
                limit: int = 5,
                time_range: str | None = None,
            ):
                raise WebSearchError("provider unavailable")

        response = await MultiBackendSearch(
            [SuccessfulBackend(), FailedBackend()]
        ).search("example query")

        self.assertEqual(len(response.results), 1)
        self.assertEqual(response.failed_backends, {"tavily": "WebSearchError"})

    async def test_multi_backend_fails_explicitly_when_all_backends_fail(self) -> None:
        class FailedBackend:
            def __init__(self, name: str) -> None:
                self.name = name

            async def search(
                self,
                query: str,
                *,
                limit: int = 5,
                time_range: str | None = None,
            ):
                raise WebSearchError("provider unavailable")

        with self.assertRaises(WebSearchError) as raised:
            await MultiBackendSearch(
                [FailedBackend("duckduckgo"), FailedBackend("tavily")]
            ).search("example query")

        self.assertEqual(
            raised.exception.details["backend_errors"],
            {
                "duckduckgo": "WebSearchError",
                "tavily": "WebSearchError",
            },
        )

    async def test_agent_calls_websearch_and_uses_its_result(self) -> None:
        registry = ToolRegistry()
        registry.discover("harness_agent.tools")
        registry.activate_preset(get_tool_preset("research"))
        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(
                            id="search-call-1",
                            name="websearch",
                            arguments={"query": "example query", "max_results": 3},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="Example Article 是搜索到的页面。", finish_reason="stop"),
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=3, timeout_seconds=5),
                services={
                    "websearch": MultiBackendSearch(
                        [
                            DuckDuckGoSearch(
                                endpoint=self.endpoint,
                                timeout_seconds=2,
                            )
                        ]
                    )
                },
            )

            result = await agent.run("搜索 example query")

        self.assertTrue(result.success)
        self.assertEqual(result.tool_call_count, 1)
        self.assertEqual(self.received_query, "example query")
        self.assertEqual(adapter.requests[1].messages[-1].role, "tool")
        self.assertIn("https://example.com/article", adapter.requests[1].messages[-1].content or "")
        self.assertIn("websearch", [spec.name for spec in adapter.requests[0].tools])
        self.assertIn("web_fetch", [spec.name for spec in adapter.requests[0].tools])


if __name__ == "__main__":
    unittest.main()
