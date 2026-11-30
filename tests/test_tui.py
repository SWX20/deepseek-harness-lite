"""交互式终端进度显示测试。"""

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

from harness_agent.entry.tui import _LiveTraceRecorder


class LiveTraceRecorderTests(unittest.IsolatedAsyncioTestCase):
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
        self.assertIn("[搜索开始] latest news | 时间范围：week", rendered)
        self.assertIn("后端：tavily | 结果：2 条 | 不可用：duckduckgo", rendered)
        self.assertIn("https://example.com/page", rendered)
        self.assertNotIn("private", rendered)


if __name__ == "__main__":
    unittest.main()
