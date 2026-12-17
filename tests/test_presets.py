"""工具 preset 激活测试。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import BaseModel

from harness_agent.bootstrap import build_runtime
from harness_agent.config import Settings
from harness_agent.core.exceptions import ConfigurationError, ToolNotFoundError
from harness_agent.core.presets import ToolPreset, get_tool_preset
from harness_agent.core.registry import ToolContext, ToolRegistry
from harness_agent.core.schemas import ToolResult


class EmptyArgs(BaseModel):
    """无参数工具使用的空参数模型。"""


class ToolPresetTests(unittest.IsolatedAsyncioTestCase):
    def make_registry(self) -> ToolRegistry:
        registry = ToolRegistry()

        @registry.tool(name="first")
        async def first(args: EmptyArgs, context: ToolContext) -> ToolResult:
            """第一个测试工具。"""

            return ToolResult(content="first")

        @registry.tool(name="second")
        async def second(args: EmptyArgs, context: ToolContext) -> ToolResult:
            """第二个测试工具。"""

            return ToolResult(content="second")

        return registry

    def test_preset_exposes_only_selected_tools(self) -> None:
        """preset 之外的工具不会暴露给模型或执行器。"""

        registry = self.make_registry()

        registry.activate_preset(ToolPreset(name="first-only", tool_names=("first",)))

        self.assertEqual([spec.name for spec in registry.list_specs()], ["first"])
        with self.assertRaises(ToolNotFoundError):
            registry.get("second")

    def test_missing_tool_does_not_partially_activate_preset(self) -> None:
        """缺失工具时报错且不修改当前注册表。"""

        registry = self.make_registry()

        with self.assertRaises(ToolNotFoundError):
            registry.activate_preset(
                ToolPreset(name="invalid", tool_names=("first", "missing"))
            )

        self.assertEqual(
            [spec.name for spec in registry.list_specs()],
            ["first", "second"],
        )

    def test_unknown_preset_reports_available_names(self) -> None:
        """未知名称错误会列出可用 preset。"""

        with self.assertRaises(ConfigurationError) as raised:
            get_tool_preset("not-configured")

        self.assertEqual(raised.exception.details["available"], ["research", "runner"])

    def test_runner_preset_omits_redundant_crawl_webpage(self) -> None:
        """非交互 Runner 模式不持久化网页，应精简移除冗余的 crawl_webpage 工具。"""

        preset = get_tool_preset("runner")
        self.assertEqual(
            preset.tool_names,
            ("websearch", "web_fetch", "write_file", "inspect_image"),
        )

    def test_tavily_backend_requires_api_key(self) -> None:
        """选择 Tavily 时必须提供 API Key。"""

        with self.assertRaises(ValueError):
            Settings(
                llm_provider="mock",
                websearch_backends="duckduckgo, tavily",
                tavily_api_key="replace-with-tavily-api-key",
            )

    def test_baidu_backend_requires_api_key(self) -> None:
        """选择百度后端时必须提供百度搜索 API Key。"""

        with self.assertRaises(ValueError):
            Settings(
                llm_provider="mock",
                websearch_backends="baidu",
                baidu_api_key="replace-with-your-baidu-search-api-key",
            )

    def test_baidu_backend_names_are_normalized(self) -> None:
        settings = Settings(
            llm_provider="mock",
            websearch_backends=" Baidu ",
            baidu_api_key="test-key",
        )

        self.assertEqual(settings.websearch_backend_names, ("baidu",))

    def test_search_backend_names_are_normalized(self) -> None:
        settings = Settings(
            llm_provider="mock",
            websearch_backends=" DuckDuckGo ",
        )

        self.assertEqual(settings.websearch_backend_names, ("duckduckgo",))

    async def test_runtime_activates_configured_preset(self) -> None:
        """Runtime 装配会按配置激活工具集合。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("harness_agent.bootstrap.configure_logging"):
                runtime = build_runtime(
                    Settings(
                        llm_provider="mock",
                        tool_preset="research",
                        websearch_backends="duckduckgo",
                        log_dir=Path(temp_dir),
                    ),
                    initialize_storage=False,
                )
            try:
                self.assertEqual(
                    [spec.name for spec in runtime.registry.list_specs()],
                    ["websearch", "web_fetch", "crawl_webpage", "inspect_image"],
                )
                self.assertEqual(
                    [backend.name for backend in runtime.agent.services["websearch"].backends],
                    ["duckduckgo"],
                )
            finally:
                await runtime.close()

    async def test_runtime_builds_configured_search_backends(self) -> None:
        """Runtime 按配置创建双搜索后端。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("harness_agent.bootstrap.configure_logging"):
                runtime = build_runtime(
                    Settings(
                        llm_provider="mock",
                        websearch_backends="duckduckgo,bing,tavily",
                        tavily_api_key="test-key",
                        log_dir=Path(temp_dir),
                    ),
                    initialize_storage=False,
                )
            try:
                self.assertEqual(
                    [backend.name for backend in runtime.agent.services["websearch"].backends],
                    ["duckduckgo", "bing", "tavily"],
                )
            finally:
                await runtime.close()

    async def test_runtime_builds_baidu_search_backend(self) -> None:
        """Runtime 应按配置创建百度搜索后端。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("harness_agent.bootstrap.configure_logging"):
                runtime = build_runtime(
                    Settings(
                        llm_provider="mock",
                        websearch_backends="baidu",
                        baidu_api_key="test-key",
                        log_dir=Path(temp_dir),
                    ),
                    initialize_storage=False,
                )
            try:
                self.assertEqual(
                    [
                        backend.name
                        for backend in runtime.agent.services["websearch"].backends
                    ],
                    ["baidu"],
                )
            finally:
                await runtime.close()

    def test_runtime_rejects_unknown_preset(self) -> None:
        """Runtime 启动时拒绝未知 preset。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("harness_agent.bootstrap.configure_logging"):
                with self.assertRaises(ConfigurationError):
                    build_runtime(
                        Settings(
                            llm_provider="mock",
                            websearch_backends="bing",
                            tool_preset="unknown",
                            log_dir=Path(temp_dir),
                        ),
                        initialize_storage=False,
                    )


if __name__ == "__main__":
    unittest.main()
