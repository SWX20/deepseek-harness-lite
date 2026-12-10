"""交互式终端进度显示测试。"""

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

from harness_agent.entry.tui import (
    _LiveTraceRecorder,
    _display_width,
    _mascot_lines,
    _print_box,
    _print_hero,
    _prepare_terminal_links,
    _search_task_message,
)


class _TerminalOutput(StringIO):
    def isatty(self) -> bool:
        return True


class LiveTraceRecorderTests(unittest.IsolatedAsyncioTestCase):
    def test_answer_box_wraps_chinese_with_consistent_width(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            _print_box("回答", "这是一段较长的中文回答，用来验证边框和换行宽度。", width=32)

        rendered_lines = output.getvalue().splitlines()
        self.assertTrue(all(_display_width(line) == 32 for line in rendered_lines))
        self.assertIn("较长的中文回答", output.getvalue())

    def test_long_urls_become_compact_clickable_labels(self) -> None:
        url = "https://www.qiubiaoqing.com/index.php/img_detail/930880093767600931.html"
        display, links = _prepare_terminal_links(f"详情页：{url}")

        self.assertIn("[链接1 · qiubiaoqing.com]", display)
        self.assertEqual(links, {"[链接1 · qiubiaoqing.com]": url})

    def test_answer_box_emits_terminal_hyperlink_for_compact_label(self) -> None:
        url = "https://example.com/a/very/long/path"
        output = _TerminalOutput()
        with redirect_stdout(output):
            _print_box("回答", f"链接：{url}", width=32)

        expected_link = f"\033]8;;{url}\033\\[链接1 · example.com]\033]8;;\033\\"
        self.assertIn(expected_link, output.getvalue())

    def test_search_command_allows_answer_from_search_results(self) -> None:
        message = _search_task_message("latest news")

        self.assertIn("如果摘要足以回答就直接作答", message)
        self.assertIn("最多尝试一次", message)
        self.assertIn("基于已有搜索结果回答", message)

    async def test_renders_tool_progress_without_url_query_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = _LiveTraceRecorder(temp_dir, "tui-test")
            output = StringIO()
            with redirect_stdout(output):
                await recorder.emit(
                    "tool.call",
                    tool_name="websearch",
                    arguments={"query": "latest news", "time_range": "week"},
                )
                await recorder.emit(
                    "tool.result",
                    tool_name="websearch",
                    success=True,
                    elapsed_ms=1200,
                    structured_data={
                        "successful_backends": ["tavily"],
                        "failed_backends": {"duckduckgo": "WebSearchError"},
                        "results": [{}, {}],
                    },
                )
                await recorder.emit(
                    "tool.call",
                    tool_name="web_fetch",
                    arguments={"url": "https://example.com/page?token=private"},
                )

        rendered = output.getvalue()
        self.assertIn("搜索", rendered)
        self.assertIn("latest news", rendered)
        self.assertIn("week", rendered)
        self.assertIn("后端 tavily · 结果 2 条 · 不可用 duckduckgo", rendered)
        self.assertIn("https://example.com/page", rendered)
        self.assertNotIn("private", rendered)

    async def test_renders_link_check_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = _LiveTraceRecorder(temp_dir, "tui-test")
            output = StringIO()
            with redirect_stdout(output):
                await recorder.emit(
                    "agent.links.checked",
                    total=3,
                    ok=2,
                    failed=1,
                    removed=1,
                    appended=0,
                )

        rendered = output.getvalue()
        self.assertIn("链接检查", rendered)
        self.assertIn("2/3 可访问", rendered)
        self.assertIn("移除 1", rendered)

    def test_mascot_states_have_consistent_width(self) -> None:
        """小玩偶每行宽度一致，切换表情不会撑破终端面板。"""

        for state in {"idle", "think", "search", "read", "success", "error"}:
            lines = _mascot_lines(state)
            self.assertEqual(len(lines), 6)
            self.assertTrue(all(_display_width(line) == 11 for line in lines))

        self.assertIn("^", "\n".join(_mascot_lines("success")))
        self.assertIn("x", "\n".join(_mascot_lines("error")))

    def test_hero_panel_contains_mascot_and_model(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            _print_hero(
                "deepseek/deepseek-chat",
                "research",
                ["websearch", "web_fetch", "crawl_webpage"],
            )

        rendered = output.getvalue()
        self.assertIn("DSH-01 已上线", rendered)
        self.assertIn("╭───────╮", rendered)
        self.assertIn("deepseek/deepseek-chat", rendered)


if __name__ == "__main__":
    unittest.main()
