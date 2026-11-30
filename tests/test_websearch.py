"""网页搜索工具测试。"""

import tempfile
import unittest
from pathlib import Path

from aiohttp import web

from harness_agent.core.agent import Agent, AgentConfig
from harness_agent.core.exceptions import WebSearchError
from harness_agent.core.presets import get_tool_preset
from harness_agent.core.registry import ToolRegistry
from harness_agent.core.schemas import ModelResponse, ToolCall
from harness_agent.core.session import SessionManager
from harness_agent.core.tracing import TraceRecorder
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
        app = web.Application()
        app.router.add_post("/html/", self.search_handler)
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
