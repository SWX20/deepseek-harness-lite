"""最终回答链接可用性检查测试。"""

import tempfile
import unittest

from pydantic import BaseModel

from harness_agent.core.agent import Agent, AgentConfig
from harness_agent.core.registry import ToolContext, ToolRegistry
from harness_agent.core.schemas import ModelResponse, ToolCall, ToolResult
from harness_agent.core.session import SessionManager
from harness_agent.core.tracing import TraceRecorder
from harness_agent.utils.link_check import LinkCheckResult, LinkChecker
from tests.helpers import LocalTestServer, ScriptedModelAdapter


class EmptyArgs(BaseModel):
    """无参数测试工具。"""


class FakeLinkChecker:
    """按预设集合返回链接可用性，避免 Agent 测试依赖外网。"""

    def __init__(self, working_urls: set[str]) -> None:
        self.working_urls = working_urls
        self.checked: list[str] = []

    async def check_many(self, urls: list[str]) -> dict[str, LinkCheckResult]:
        self.checked.extend(urls)
        return {
            url: LinkCheckResult(url=url, ok=url in self.working_urls)
            for url in urls
        }


class LinkCheckerTests(unittest.IsolatedAsyncioTestCase):
    """验证真实 HTTP 状态和重定向处理。"""

    async def asyncSetUp(self) -> None:
        self.server = LocalTestServer()
        await self.server.start()
        self.checker = LinkChecker(timeout_seconds=2)

    async def asyncTearDown(self) -> None:
        await self.checker.close()
        await self.server.stop()

    async def test_accessible_redirect_and_missing_links(self) -> None:
        article = await self.checker.check(self.server.url("/article"))
        redirect = await self.checker.check(self.server.url("/redirect"))
        missing = await self.checker.check(self.server.url("/missing"))

        self.assertTrue(article.ok)
        self.assertEqual(article.status_code, 200)
        self.assertTrue(redirect.ok)
        self.assertTrue(redirect.final_url.endswith("/article"))
        self.assertFalse(missing.ok)
        self.assertEqual(missing.status_code, 404)

    async def test_failed_check_is_not_cached(self) -> None:
        url = self.server.url("/flaky")

        first = await self.checker.check(url)
        second = await self.checker.check(url)
        third = await self.checker.check(url)

        self.assertFalse(first.ok)
        self.assertFalse(second.ok)
        self.assertTrue(third.ok)


class AgentLinkValidationTests(unittest.IsolatedAsyncioTestCase):
    """验证最终答案只保留可访问链接。"""

    async def test_removes_bad_markdown_link_and_keeps_good_link(self) -> None:
        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    content=(
                        "结论见 [有效来源](https://good.test/article)，"
                        "另一处引用是 [失效来源](https://bad.test/missing)。"
                    ),
                    finish_reason="stop",
                )
            ]
        )
        checker = FakeLinkChecker({"https://good.test/article"})
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=ToolRegistry(),
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=2, timeout_seconds=5, verify_links=True),
                services={"link_checker": checker},
            )
            result = await agent.run("验证链接")

        self.assertIn("https://good.test/article", result.answer)
        self.assertNotIn("https://bad.test/missing", result.answer)
        self.assertIn("失效来源（原链接无法访问）", result.answer)
        self.assertEqual(
            checker.checked,
            ["https://good.test/article", "https://bad.test/missing"],
        )

    async def test_appends_working_source_when_answer_has_no_valid_link(self) -> None:
        registry = ToolRegistry()

        @registry.tool(name="websearch")
        async def websearch_tool(args: EmptyArgs, context: ToolContext) -> ToolResult:
            return ToolResult(
                content="找到一条可验证来源。",
                structured_data={
                    "results": [
                        {
                            "url": "https://good.test/source",
                            "title": "权威来源",
                        }
                    ]
                },
            )

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="search-1", name="websearch", arguments={})
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    content="结论：[旧引用](https://bad.test/missing)",
                    finish_reason="stop",
                ),
            ]
        )
        checker = FakeLinkChecker({"https://good.test/source"})
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=3, timeout_seconds=5, verify_links=True),
                services={"link_checker": checker},
            )
            result = await agent.run("搜索后回答")

        self.assertNotIn("https://bad.test/missing", result.answer)
        self.assertIn("可访问来源：", result.answer)
        self.assertIn("权威来源 — https://good.test/source", result.answer)

    async def test_stream_callback_only_receives_cleaned_answer(self) -> None:
        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    content=(
                        "参考 [有效来源](https://good.test/article) 和 "
                        "[失效来源](https://bad.test/missing)。"
                    ),
                    finish_reason="stop",
                )
            ]
        )
        chunks: list[str] = []
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=ToolRegistry(),
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=2, timeout_seconds=5, verify_links=True),
                services={"link_checker": FakeLinkChecker({"https://good.test/article"})},
            )
            result = await agent.run("验证流式输出", on_text=chunks.append)

        streamed = "".join(chunks)
        self.assertEqual(streamed, result.answer)
        self.assertIn("https://good.test/article", streamed)
        self.assertNotIn("https://bad.test/missing", streamed)


class AnswerLinkCleaningTests(unittest.TestCase):
    """验证裸链接清理和重复占位压缩。"""

    def test_removes_bare_url_and_collapses_repeated_placeholders(self) -> None:
        bad_url = "https://bad.test/missing"
        answer = (
            f"来源：{bad_url}。\n"
            "（原链接无法访问）\n"
            "（原链接无法访问）"
        )
        results = {bad_url: LinkCheckResult(url=bad_url, ok=False)}

        cleaned = Agent._remove_failed_links(answer, results)

        self.assertNotIn(bad_url, cleaned)
        self.assertIn("来源：原链接无法访问。", cleaned)
        self.assertEqual(cleaned.count("（原链接无法访问）"), 1)


if __name__ == "__main__":
    unittest.main()
