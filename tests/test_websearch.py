"""网页搜索工具测试。"""

import asyncio
import tempfile
import time
import unittest
from types import SimpleNamespace

from aiohttp import web

from harness_agent.core.agent import Agent, AgentConfig
from harness_agent.core.exceptions import (
    CrawlForbiddenError,
    WebSearchError,
)
from harness_agent.core.presets import get_tool_preset
from harness_agent.core.registry import ToolContext, ToolRegistry
from harness_agent.core.schemas import ModelResponse, ToolCall
from harness_agent.core.session import SessionManager
from harness_agent.core.tracing import TraceRecorder
from harness_agent.tools.websearch_tool import WebSearchArgs, _clean_search_snippet, websearch
from harness_agent.tools.websearch import (
    BaiduSearch,
    ChainedExtractor,
    DuckDuckGoSearch,
    FirecrawlExtractor,
    FirecrawlSearch,
    MultiBackendSearch,
    TavilyExtractor,
    TavilySearch,
    WebSearchResult,
    parse_bing_html,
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

BING_HTML = """
<ol id="b_results">
  <li class="b_algo">
    <h2><a href="https://cn.bing.com/ck/a?u=a1aHR0cHM6Ly9leGFtcGxlLmNvbS9iaW5n">Bing Example</a></h2>
    <p>A Bing snippet.</p>
  </li>
  <li class="b_algo">
    <h2><a href="https://example.org/second">Second Result</a></h2>
    <p>Second snippet.</p>
  </li>
</ol>
"""


class WebSearchTests(unittest.IsolatedAsyncioTestCase):
    def track_client(self, client: object) -> object:
        """把网络客户端挂到异步清理钩子，避免测试结束时泄漏连接池。"""

        close = getattr(client, "close", None)
        if callable(close):
            self.addAsyncCleanup(close)
        return client

    async def asyncSetUp(self) -> None:
        self.received_query: str | None = None
        self.received_time_filter: str | None = None
        self.received_tavily_payload: dict[str, object] | None = None
        self.received_baidu_payload: dict[str, object] | None = None
        self.received_baidu_auth: str | None = None
        self.flaky_attempts = 0
        self.missing_attempts = 0
        app = web.Application()
        app.router.add_post("/html/", self.search_handler)
        app.router.add_post("/html/flaky/", self.flaky_handler)
        app.router.add_post("/html/missing/", self.missing_handler)
        app.router.add_post("/api/baidu", self.baidu_handler)
        app.router.add_post("/api/search", self.tavily_handler)
        app.router.add_post("/api/extract", self.tavily_extract_handler)
        app.router.add_post("/api/firecrawl", self.firecrawl_handler)
        app.router.add_post("/api/firecrawl-scrape", self.firecrawl_scrape_handler)
        self.extract_calls = 0
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.endpoint = f"http://127.0.0.1:{port}/html/"

    async def asyncTearDown(self) -> None:
        await self.runner.cleanup()

    def test_parse_bing_html_restores_redirect_and_snippet(self) -> None:
        """Bing 结果应还原 ck/a 跳转链接并保留摘要。"""

        results = parse_bing_html(BING_HTML)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].url, "https://example.com/bing")
        self.assertEqual(results[0].title, "Bing Example")
        self.assertEqual(results[0].snippet, "A Bing snippet.")
        self.assertEqual(results[0].sources, ["bing"])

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
                        "published_date": "2026-12-01",
                    },
                    {
                        "title": "Invalid URL",
                        "url": "javascript:alert(1)",
                        "content": "Must be filtered.",
                    },
                ]
            }
        )

    async def baidu_handler(self, request: web.Request) -> web.Response:
        self.received_baidu_payload = await request.json()
        self.received_baidu_auth = request.headers.get("Authorization")
        return web.json_response(
            {
                "request_id": "baidu-test",
                "references": [
                    {
                        "title": "Baidu Article",
                        "url": "https://example.com/baidu?utm_source=baidu",
                        "snippet": "A useful Baidu result.",
                        "date": "2026-12-17 10:00:00",
                    },
                    {
                        "title": "Invalid URL",
                        "url": "javascript:alert(1)",
                        "snippet": "Must be filtered.",
                    },
                    {
                        "title": "Duplicate",
                        "url": "https://example.com/baidu",
                        "snippet": "Duplicate result.",
                    },
                ],
            }
        )

    async def firecrawl_handler(self, request: web.Request) -> web.Response:
        payload = await request.json()
        self.received_tavily_payload = payload
        return web.json_response(
            {
                "success": True,
                "data": {
                    "web": [
                        {
                            "url": "https://example.com/firecrawl",
                            "title": "Firecrawl Article",
                            "description": "A Firecrawl result.",
                        }
                    ]
                },
            }
        )

    async def firecrawl_scrape_handler(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "success": True,
                "data": {
                    "url": "https://example.com/firecrawl-page",
                    "markdown": "前文\n\nArundel frame 6559 Layout 8.1.B.a\n\n后文",
                    "metadata": {"title": "Firecrawl Page"},
                },
            }
        )

    async def tavily_extract_handler(self, request: web.Request) -> web.Response:
        """模拟 Tavily Extract 接口返回。"""

        self.extract_calls += 1
        payload = await request.json()
        urls = payload.get("urls") or []
        return web.json_response(
            {
                "results": [
                    {
                        "url": urls[0],
                        "title": "Extracted Article",
                        "raw_content": "这是通过提取接口获得的完整正文内容。",
                    }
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
        service = self.track_client(DuckDuckGoSearch(endpoint=self.endpoint, timeout_seconds=2))

        results = await service.search("  example query  ", limit=3, time_range="week")

        self.assertEqual(self.received_query, "example query")
        self.assertEqual(self.received_time_filter, "w")
        self.assertEqual(results[0].url, "https://example.com/article")

    async def test_baidu_posts_query_and_filters_invalid_result_urls(self) -> None:
        """百度搜索应发送 Bearer 鉴权和千帆请求结构，并保留日期与来源。"""

        service = self.track_client(
            BaiduSearch(
                api_key="test-key",
                endpoint=self.endpoint.replace("/html/", "/api/baidu"),
                timeout_seconds=2,
            )
        )

        results = await service.search(" 南京邮电大学  ", limit=3)

        self.assertEqual(self.received_baidu_auth, "Bearer test-key")
        self.assertEqual(
            self.received_baidu_payload["messages"][0]["content"],
            "南京邮电大学",
        )
        self.assertEqual(
            self.received_baidu_payload["search_source"],
            "baidu_search_v2",
        )
        self.assertEqual(
            self.received_baidu_payload["resource_type_filter"],
            [{"type": "web", "top_k": 3}],
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].sources, ["baidu"])
        self.assertEqual(results[0].published_date, "2026-12-17 10:00:00")
        self.assertEqual(results[0].url, "https://example.com/baidu?utm_source=baidu")

    async def test_tavily_posts_query_and_filters_invalid_result_urls(self) -> None:
        service = self.track_client(TavilySearch(
            api_key="test-key",
            endpoint=self.endpoint.replace("/html/", "/api/search"),
            timeout_seconds=2,
        ))

        results = await service.search("  example query  ", limit=3, time_range="month")

        self.assertEqual(self.received_tavily_payload["query"], "example query")
        self.assertEqual(self.received_tavily_payload["api_key"], "test-key")
        self.assertEqual(self.received_tavily_payload["time_range"], "month")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].sources, ["tavily"])
        self.assertTrue(results[0].url.startswith("https://example.com/"))

    async def test_firecrawl_parses_web_results(self) -> None:
        service = self.track_client(FirecrawlSearch(
            api_key="test-key",
            endpoint=self.endpoint.replace("/html/", "/api/firecrawl"),
            timeout_seconds=2,
        ))

        results = await service.search("firecrawl query", limit=3)

        self.assertEqual(self.received_tavily_payload["query"], "firecrawl query")
        self.assertEqual(results[0].url, "https://example.com/firecrawl")
        self.assertEqual(results[0].title, "Firecrawl Article")
        self.assertEqual(results[0].snippet, "A Firecrawl result.")

    async def test_firecrawl_time_range_maps_week_to_tbs(self) -> None:
        """Firecrawl v2 应使用 tbs=qdr:w，而不是直接上传 time_range。"""

        service = self.track_client(FirecrawlSearch(
            api_key="test-key",
            endpoint=self.endpoint.replace("/html/", "/api/firecrawl"),
            timeout_seconds=2,
        ))

        await service.search("firecrawl query", limit=3, time_range="week")

        self.assertEqual(self.received_tavily_payload["tbs"], "qdr:w")
        self.assertNotIn("time_range", self.received_tavily_payload)

    async def test_firecrawl_432_trips_backend_without_second_request(self) -> None:
        """432 应触发进程内熔断，第二次查询不得再发 HTTP 请求。"""

        app = web.Application()
        calls = 0

        async def quota_handler(request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            return web.Response(status=432, text="quota exhausted")

        app.router.add_post("/api/firecrawl", quota_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            backend = FirecrawlSearch(
                api_key="test-key",
                endpoint=f"http://127.0.0.1:{port}/api/firecrawl",
                timeout_seconds=2,
                max_retries=0,
                retry_base_delay_seconds=0.001,
            )
            service = self.track_client(MultiBackendSearch([backend], cache_ttl_seconds=0))
            with self.assertRaises(WebSearchError):
                await service.search("first quota")
            with self.assertRaises(WebSearchError) as raised:
                await service.search("second quota")
        finally:
            await runner.cleanup()

        self.assertEqual(calls, 1)
        self.assertIn(
            "432",
            raised.exception.details["backend_errors"]["firecrawl"],
        )

    async def test_429_long_retry_after_fails_fast_and_switches_backend(self) -> None:
        """Retry-After=30 时不得死等，应快速失败并让健康后端返回结果。"""

        app = web.Application()
        rate_limited_calls = 0

        async def rate_limit_handler(request: web.Request) -> web.Response:
            nonlocal rate_limited_calls
            rate_limited_calls += 1
            return web.Response(
                status=429,
                text="slow down",
                headers={"Retry-After": "30"},
            )

        app.router.add_post("/api/firecrawl", rate_limit_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        class HealthyBackend:
            name = "healthy"

            def __init__(self) -> None:
                self.calls = 0

            async def search(self, query, *, limit=5, time_range=None):
                self.calls += 1
                return [
                    WebSearchResult(
                        title="Healthy result",
                        url="https://example.com/healthy",
                        sources=[self.name],
                    )
                ]

        healthy = HealthyBackend()
        try:
            firecrawl = FirecrawlSearch(
                api_key="test-key",
                endpoint=f"http://127.0.0.1:{port}/api/firecrawl",
                timeout_seconds=2,
                max_retries=2,
                retry_base_delay_seconds=0.001,
            )
            service = self.track_client(MultiBackendSearch(
                [firecrawl, healthy],
                cache_ttl_seconds=0,
            ))
            started = time.monotonic()
            response = await service.search("rate limited query")
            elapsed = time.monotonic() - started
        finally:
            await runner.cleanup()

        self.assertLess(elapsed, 5.0)
        self.assertEqual(rate_limited_calls, 1)
        self.assertEqual(healthy.calls, 1)
        self.assertEqual(response.successful_backends, ["healthy"])
        self.assertEqual(
            response.failed_backends,
            {"firecrawl": "WebSearchRateLimitError (HTTP 429)"},
        )
        self.assertEqual(len(response.results), 1)

    async def test_firecrawl_semaphore_serializes_concurrent_searches(self) -> None:
        """Firecrawl 默认并发度为 1，多个查询不得同时进入处理函数。"""

        app = web.Application()
        active = 0
        max_active = 0

        async def serial_handler(request: web.Request) -> web.Response:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.05)
                return web.json_response(
                    {
                        "success": True,
                        "data": {
                            "web": [
                                {
                                    "url": "https://example.com/result",
                                    "title": "Result",
                                    "description": "ok",
                                }
                            ]
                        },
                    }
                )
            finally:
                active -= 1

        app.router.add_post("/api/firecrawl", serial_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            service = self.track_client(FirecrawlSearch(
                api_key="test-key",
                endpoint=f"http://127.0.0.1:{port}/api/firecrawl",
                timeout_seconds=2,
                concurrency=1,
            ))
            await asyncio.gather(
                service.search("first query"),
                service.search("second query"),
            )
        finally:
            await runner.cleanup()

        self.assertEqual(max_active, 1)

    async def test_backend_close_closes_shared_session(self) -> None:
        """各搜索后端应支持关闭延迟创建的连接池。"""

        service = self.track_client(DuckDuckGoSearch(endpoint=self.endpoint, timeout_seconds=2))
        await service.search("example query", limit=3)
        self.assertIsNotNone(service._client._session)

        await service.close()

        self.assertTrue(service._client._session.closed)

    async def test_firecrawl_extractor_returns_focused_markdown(self) -> None:
        service = self.track_client(FirecrawlExtractor(
            api_key="test-key",
            endpoint=self.endpoint.replace("/html/", "/api/firecrawl-scrape"),
            timeout_seconds=2,
        ))

        result = await service.extract(
            "https://example.com/firecrawl-page",
            max_chars=80,
            focus="Layout",
        )

        self.assertIsNotNone(result)
        self.assertIn("Layout 8.1.B.a", result["markdown"])
        self.assertEqual(result["title"], "Firecrawl Page")

    async def test_chained_extractor_falls_back_and_closes_all_children(self) -> None:
        """首个提取器撞上配额熔断后应降级到下一提取器，并关闭全部子提取器。"""

        closed: list[str] = []

        class QuotaExtractor:
            name = "firecrawl"

            async def extract(
                self,
                url: str,
                *,
                max_chars: int = 12000,
                focus: str | None = None,
            ) -> dict[str, object]:
                raise WebSearchError(
                    "Firecrawl 配额熔断",
                    details={"status_code": 432, "backend_unavailable": True},
                )

            async def close(self) -> None:
                closed.append("firecrawl")

        class BackupExtractor:
            name = "tavily"

            async def extract(
                self,
                url: str,
                *,
                max_chars: int = 12000,
                focus: str | None = None,
            ) -> dict[str, object]:
                self.used_max_chars = max_chars
                self.used_focus = focus
                return {
                    "url": url,
                    "title": "Backup Page",
                    "markdown": "这是 Tavily 回退提取到的正文。",
                    "truncated": False,
                    "cached": False,
                    "fallback": "tavily_extract",
                }

            async def close(self) -> None:
                closed.append("tavily")

        backup = BackupExtractor()
        chain = ChainedExtractor([QuotaExtractor(), backup])

        result = await chain.extract(
            "https://example.com/quota-page",
            max_chars=1800,
            focus="上市开支",
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["markdown"], "这是 Tavily 回退提取到的正文。")
        self.assertEqual(result["fallback"], "tavily_extract")
        self.assertEqual(backup.used_max_chars, 1800)
        self.assertEqual(backup.used_focus, "上市开支")

        await chain.close()
        self.assertEqual(closed, ["firecrawl", "tavily"])

    async def test_duckduckgo_retries_503_and_then_succeeds(self) -> None:
        """搜索后端遇到 503 时按 Retry-After 重试。"""

        service = self.track_client(DuckDuckGoSearch(
            endpoint=self.endpoint.replace("/html/", "/html/flaky/"),
            timeout_seconds=2,
            max_retries=2,
            retry_base_delay_seconds=0.001,
        ))

        results = await service.search("example query", limit=3)

        self.assertEqual(self.flaky_attempts, 3)
        self.assertEqual(results[0].url, "https://example.com/article")

    async def test_duckduckgo_does_not_retry_client_errors(self) -> None:
        """404 属于不可重试错误，只请求一次。"""

        service = self.track_client(DuckDuckGoSearch(
            endpoint=self.endpoint.replace("/html/", "/html/missing/"),
            timeout_seconds=2,
            max_retries=3,
            retry_base_delay_seconds=0.001,
        ))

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
        service = self.track_client(MultiBackendSearch(
            [
                FakeBackend("duckduckgo", [result_a, result_b]),
                FakeBackend("tavily", [duplicate_b, result_c]),
            ]
        ))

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
        service = self.track_client(MultiBackendSearch(
            [backend],
            cache_ttl_seconds=60,
            cache_size=8,
        ))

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

        service = self.track_client(MultiBackendSearch([StaticBackend()], max_per_domain=2))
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
        service = self.track_client(MultiBackendSearch([backend]))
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
        service = self.track_client(MultiBackendSearch(
            [
                DuckDuckGoSearch(
                    endpoint=self.endpoint,
                    timeout_seconds=2,
                )
            ]
        ))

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
                    "websearch": self.track_client(MultiBackendSearch([StaticBackend()])),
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

        response = await self.track_client(
            MultiBackendSearch([PartiallyFailingBackend()])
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

        response = await self.track_client(
            MultiBackendSearch([SuccessfulBackend(), FailedBackend()])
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
            await self.track_client(
                MultiBackendSearch([FailedBackend("duckduckgo"), FailedBackend("tavily")])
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
                    "websearch": self.track_client(MultiBackendSearch(
                        [
                            DuckDuckGoSearch(
                                endpoint=self.endpoint,
                                timeout_seconds=2,
                            )
                        ]
                    ))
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

    def test_websearch_args_truncates_extra_additional_queries(self) -> None:
        """模型传入超过 2 条补充查询时应去重并自动保留前 2 条，避免触发参数错误。"""

        args = WebSearchArgs(
            query="主查询",
            additional_queries=[" ", "主查询", "角度一", "角度二", "角度三"],
        )
        self.assertEqual(args.additional_queries, ["角度一", "角度二"])

    async def test_tavily_search_parses_published_date_and_extractor_caches(self) -> None:
        """TavilySearch 应保留发布日期，且 TavilyExtractor 应支持正文提取与缓存。"""

        search_service = self.track_client(TavilySearch(
            api_key="test-key",
            endpoint=self.endpoint.replace("/html/", "/api/search"),
            timeout_seconds=2,
        ))
        results = await search_service.search("published date query", limit=3)
        self.assertEqual(results[0].published_date, "2026-12-01")

        extractor = self.track_client(TavilyExtractor(
            api_key="test-key",
            endpoint=self.endpoint.replace("/html/", "/api/extract"),
            timeout_seconds=2,
            cache_ttl_seconds=60,
        ))
        first = await extractor.extract("https://example.org/doc", max_chars=200)
        second = await extractor.extract("https://example.org/doc", max_chars=200)

        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertEqual(self.extract_calls, 1)
        self.assertIn("完整正文内容", first["markdown"])

    async def test_tavily_extractor_preserves_images_and_filters_decorative_assets(self) -> None:
        """Tavily 回退正文应保留内容图片，并过滤 logo/icon 等装饰资源。"""

        app = web.Application()

        async def handler(request: web.Request) -> web.Response:
            payload = await request.json()
            return web.json_response(
                {
                    "results": [
                        {
                            "url": payload["urls"][0],
                            "title": "Chart Page",
                            "raw_content": (
                                "正文内容。\n\n"
                                "![营收趋势图](https://example.org/charts/revenue.png)\n"
                                "![Logo](https://example.org/logo.png)\n"
                                "![图标](/assets/icon.png)\n"
                                "![相对走势图](/charts/relative.png)"
                            ),
                        }
                    ]
                }
            )

        app.router.add_post("/api/extract", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            extractor = self.track_client(
                TavilyExtractor(
                    api_key="test-key",
                    endpoint=f"http://127.0.0.1:{port}/api/extract",
                    timeout_seconds=2,
                )
            )
            result = await extractor.extract(
                "https://example.org/report",
                max_chars=1000,
            )
        finally:
            await runner.cleanup()

        self.assertIsNotNone(result)
        image_urls = [item["url"] for item in result["images"]]
        self.assertEqual(
            image_urls,
            [
                "https://example.org/charts/revenue.png",
                "https://example.org/charts/relative.png",
            ],
        )
        self.assertEqual(result["images"][0]["alt"], "营收趋势图")

    async def test_websearch_prefetch_falls_back_to_second_result_when_first_fails(self) -> None:
        """首条搜索结果直连失败时，预读应顺延读取下一条可用候选。"""

        class StaticBackend:
            name = "test"

            async def search(self, query, *, limit=5, time_range=None):
                return [
                    WebSearchResult(
                        title="Blocked result",
                        url="https://example.com/blocked",
                        snippet="first summary",
                        sources=[self.name],
                    ),
                    WebSearchResult(
                        title="Backup result",
                        url="https://example.com/backup",
                        snippet="second summary",
                        sources=[self.name],
                    ),
                ]

        class PartialCrawler:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def crawl(self, url, *, max_chars=None, max_retries_override=None):
                self.calls.append(url)
                if url.endswith("/blocked"):
                    raise CrawlForbiddenError("目标网站拒绝访问（403）")
                return SimpleNamespace(
                    title="Backup page",
                    final_url=url,
                    status_code=200,
                    markdown="这是顺延预读到的正文内容。",
                    truncated=False,
                    cached=False,
                    requested_url=url,
                    elapsed_ms=1,
                )

        crawler = PartialCrawler()
        result = await websearch(
            WebSearchArgs(query="prefetch fallback"),
            ToolContext(
                session_id="prefetch-fallback-test",
                tracer=None,
                services={
                    "websearch": self.track_client(MultiBackendSearch([StaticBackend()])),
                    "crawler": crawler,
                    "websearch_prefetch_results": 1,
                    "websearch_prefetch_timeout_seconds": 1,
                    "websearch_prefetch_max_chars": 500,
                },
            ),
        )

        self.assertEqual(
            crawler.calls,
            ["https://example.com/blocked", "https://example.com/backup"],
        )
        self.assertIn("这是顺延预读到的正文内容", result.content)
        self.assertIn("（直连受限）", result.content)
        self.assertEqual(len(result.structured_data["prefetched_pages"]), 1)

    async def test_tavily_search_uses_advanced_depth_and_extractor_filters_invalid_pages(
        self,
    ) -> None:
        """Tavily 默认应使用 advanced 切片检索，且提取器应过滤导航噪音与错误页。"""

        search_service = self.track_client(TavilySearch(
            api_key="test-key",
            endpoint=self.endpoint.replace("/html/", "/api/search"),
            timeout_seconds=2,
        ))
        await search_service.search("advanced query", limit=4)
        self.assertEqual(self.received_tavily_payload["search_depth"], "advanced")
        self.assertEqual(self.received_tavily_payload["chunks_per_source"], 3)

        noisy_app = web.Application()

        async def mock_extract(request: web.Request) -> web.Response:
            payload = await request.json()
            target_url = payload["urls"][0]
            if target_url.endswith("/404"):
                return web.json_response(
                    {
                        "results": [
                            {
                                "url": target_url,
                                "title": "Page Not Found - NASA",
                                "raw_content": "![Logo](https://example.org/logo.png)\nSorry, page not found.",
                            }
                        ]
                    }
                )
            return web.json_response(
                {
                    "results": [
                        {
                            "url": target_url,
                            "title": "有效页面",
                            "raw_content": (
                                "[网页](https://a.com)[新闻](https://b.com)[贴吧](https://c.com)[百科](https://d.com)\n"
                                "![配图](https://example.org/pic.png)\n\n"
                                "这里是干净的核心正文信息。"
                            ),
                        }
                    ]
                }
            )

        noisy_app.router.add_post("/api/extract", mock_extract)
        runner = web.AppRunner(noisy_app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        try:
            extractor = self.track_client(TavilyExtractor(
                api_key="test-key",
                endpoint=f"http://127.0.0.1:{port}/api/extract",
                timeout_seconds=2,
            ))
            invalid = await extractor.extract("https://example.org/404")
            valid = await extractor.extract("https://example.org/article")
        finally:
            await runner.cleanup()

        self.assertIsNone(invalid)
        self.assertIsNotNone(valid)
        self.assertNotIn("[网页]", valid["markdown"])
        self.assertNotIn("![配图]", valid["markdown"])
        self.assertEqual(valid["markdown"], "这里是干净的核心正文信息。")

    def test_websearch_args_allows_up_to_ten_results_with_default_six(self) -> None:
        """默认返回 6 条结果，同时允许模型按需请求最多 10 条以保留长尾来源。"""

        self.assertEqual(WebSearchArgs(query="默认条数").max_results, 6)
        self.assertEqual(WebSearchArgs(query="高召回测试", max_results=10).max_results, 10)

    async def test_multi_backend_oversamples_to_resist_single_domain_crowding(self) -> None:
        """单域名结果较多时，融合检索应过采样并用异源结果填满请求的条数。"""

        class CrowdedBackend:
            name = "test"

            def __init__(self) -> None:
                self.requested_limits: list[int] = []

            async def search(self, query, *, limit=5, time_range=None):
                self.requested_limits.append(limit)
                results = [
                    WebSearchResult(
                        title=f"X Post {index}",
                        url=f"https://x.com/post/{index}",
                        snippet=f"post {index}",
                        sources=[self.name],
                    )
                    for index in range(1, 6)
                ] + [
                    WebSearchResult(
                        title=f"Source {index}",
                        url=f"https://source{index}.example.org/doc",
                        snippet=f"source {index}",
                        sources=[self.name],
                    )
                    for index in range(1, 6)
                ]
                return results[:limit]

        backend = CrowdedBackend()
        service = self.track_client(MultiBackendSearch([backend], max_per_domain=2))
        response = await service.search("oversample", limit=6)

        self.assertGreater(backend.requested_limits[0], 6)
        self.assertEqual(len(response.results), 6)
        x_count = sum("x.com" in item.url for item in response.results)
        self.assertEqual(x_count, 2)

    def test_clean_search_snippet_preserves_multichunk_and_dedups(self) -> None:
        """搜索摘要应清洗图片标记并去重重复句子，同时在 1500 字符内保留后半切片表格。"""

        long_sentence = "这是一段超过五十个字符的重复导语信息，用来验证去重逻辑不会破坏后续关键数字。"
        tail = "非IFRS经调整净亏损加回项目：上市开支 5,733 千美元。"
        raw = (
            f"![图](https://example.com/a.png) Image 1: 封面 {long_sentence} "
            f"[...] {long_sentence} {tail} "
            f"[...] {'背景补充说明' * 40}"
        )
        cleaned = _clean_search_snippet(raw, max_chars=1500)
        self.assertNotIn("Image 1", cleaned)
        self.assertNotIn("![图]", cleaned)
        self.assertEqual(cleaned.count("超过五十个字符的重复导语信息"), 1)
        self.assertIn("5,733 千美元", cleaned)

    async def test_tavily_extractor_reuses_cache_with_different_focus(self) -> None:
        """缓存命中整页正文后，按新焦点截取不得重复发起外部 HTTP 提取请求。"""

        long_app = web.Application()
        calls = 0

        async def handler(request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            payload = await request.json()
            filler = "\n\n".join(f"第 {i} 段财报常规披露文字内容。" for i in range(1, 60))
            return web.json_response(
                {
                    "results": [
                        {
                            "url": payload["urls"][0],
                            "title": "长财报正文",
                            "raw_content": (
                                "单位：千美元\n\n"
                                f"{filler}\n\n"
                                "重点附注：上市开支为 5,733 千美元。\n\n"
                                "另一附注：研发开支为 296,870 千美元。"
                            ),
                        }
                    ]
                }
            )

        long_app.router.add_post("/api/extract", handler)
        runner = web.AppRunner(long_app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        try:
            extractor = self.track_client(TavilyExtractor(
                api_key="test-key",
                endpoint=f"http://127.0.0.1:{port}/api/extract",
                timeout_seconds=2,
                cache_ttl_seconds=60,
            ))
            first = await extractor.extract(
                "https://example.org/report",
                max_chars=900,
                focus="研发开支",
            )
            second = await extractor.extract(
                "https://example.org/report",
                max_chars=900,
                focus="上市开支",
            )
        finally:
            await runner.cleanup()

        self.assertEqual(calls, 1)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertIn("296,870 千美元", first["markdown"])
        self.assertIn("5,733 千美元", second["markdown"])

    def test_clean_search_snippet_strips_baike_portal_header_and_html(self) -> None:
        """摘要清洗应剥离百度百科头部导航与残留 HTML 标签，保留人物正文。"""

        raw = (
            "# 人物词条 网页新闻贴吧知道网盘图片视频地图文库资讯采购百科 百度首页 登录 注册 "
            "播报 编辑讨论收藏 赞 立即前往 <span>关键人物简介，留美八年。</span>"
        )
        cleaned = _clean_search_snippet(raw, max_chars=1200)
        self.assertNotIn("百度首页", cleaned)
        self.assertNotIn("<span>", cleaned)
        self.assertIn("关键人物简介，留美八年。", cleaned)

    async def test_websearch_prefetch_skips_nav_only_page_and_reads_next(self) -> None:
        """预读若遇到纯导航链接页，应自动跳过并顺延读取下一条有效正文页。"""

        class StaticBackend:
            name = "test"

            async def search(self, query, *, limit=5, time_range=None):
                return [
                    WebSearchResult(
                        title="Nav page",
                        url="https://example.com/nav",
                        snippet="nav",
                        sources=[self.name],
                    ),
                    WebSearchResult(
                        title="Article page",
                        url="https://example.com/article",
                        snippet="article",
                        sources=[self.name],
                    ),
                ]

        class NavThenArticleCrawler:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def crawl(self, url, *, max_chars=None, max_retries_override=None):
                self.calls.append(url)
                if url.endswith("/nav"):
                    markdown = "\n".join(
                        f"[导航{i}](https://example.com/n{i})" for i in range(1, 8)
                    )
                else:
                    markdown = "这是拥有完整段落文本的正文页面，包含足够的实证内容供模型研判与核对来源。" * 5
                return SimpleNamespace(
                    title="Page",
                    final_url=url,
                    status_code=200,
                    markdown=markdown,
                    truncated=False,
                    cached=False,
                    requested_url=url,
                    elapsed_ms=1,
                )

        crawler = NavThenArticleCrawler()
        result = await websearch(
            WebSearchArgs(query="skip nav prefetch"),
            ToolContext(
                session_id="skip-nav-test",
                tracer=None,
                services={
                    "websearch": self.track_client(MultiBackendSearch([StaticBackend()])),
                    "crawler": crawler,
                    "websearch_prefetch_results": 1,
                    "websearch_prefetch_timeout_seconds": 1,
                    "websearch_prefetch_max_chars": 1000,
                },
            ),
        )

        self.assertEqual(
            crawler.calls,
            ["https://example.com/nav", "https://example.com/article"],
        )
        self.assertEqual(
            result.structured_data["prefetched_pages"][0]["url"],
            "https://example.com/article",
        )


if __name__ == "__main__":
    unittest.main()
