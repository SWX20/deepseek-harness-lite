"""网页搜索工具测试。"""

import tempfile
import unittest
from pathlib import Path

from aiohttp import web

from harness_agent.core.agent import Agent, AgentConfig
from harness_agent.core.presets import get_tool_preset
from harness_agent.core.registry import ToolRegistry
from harness_agent.core.schemas import ModelResponse, ToolCall
from harness_agent.core.session import SessionManager
from harness_agent.core.tracing import TraceRecorder
from harness_agent.tools.websearch import DuckDuckGoSearch, parse_duckduckgo_html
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
        app = web.Application()
        app.router.add_post("/html/", self.search_handler)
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
        return web.Response(text=SEARCH_HTML, content_type="text/html", charset="utf-8")

    def test_parser_decodes_redirect_and_rejects_non_http_results(self) -> None:
        results = parse_duckduckgo_html(SEARCH_HTML)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "Example Article")
        self.assertEqual(results[0].url, "https://example.com/article")
        self.assertEqual(results[0].snippet, "An useful snippet.")

    async def test_search_posts_query_and_parses_results(self) -> None:
        service = DuckDuckGoSearch(endpoint=self.endpoint, timeout_seconds=2)

        results = await service.search("  example query  ", limit=3)

        self.assertEqual(self.received_query, "example query")
        self.assertEqual(results[0].url, "https://example.com/article")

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
                services={"websearch": DuckDuckGoSearch(endpoint=self.endpoint, timeout_seconds=2)},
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
