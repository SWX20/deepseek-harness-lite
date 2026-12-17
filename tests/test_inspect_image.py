"""网页图片视觉工具测试。"""

import io
import tempfile
import unittest

from aiohttp import web

from harness_agent.core.agent import Agent, AgentConfig
from harness_agent.core.presets import get_tool_preset
from harness_agent.core.registry import ToolContext, ToolRegistry
from harness_agent.core.schemas import ModelResponse, ToolCall
from harness_agent.core.session import SessionManager
from harness_agent.core.tracing import TraceRecorder
from harness_agent.tools.inspect_image import InspectImageArgs, inspect_image
from tests.helpers import ScriptedModelAdapter


class _TestCrawler:
    """仅实现 URL 安全校验的测试 crawler。"""

    async def validate_url(self, raw_url: str) -> str:
        return raw_url


class InspectImageTests(unittest.IsolatedAsyncioTestCase):
    async def test_direct_tool_download_returns_data_url(self) -> None:
        """inspect_image 应下载图片并返回安全 data URL。"""

        from PIL import Image

        image = Image.new("RGB", (180, 120), (30, 120, 210))
        source = io.BytesIO()
        image.save(source, format="PNG")
        app = web.Application()

        async def image_handler(_request: web.Request) -> web.Response:
            return web.Response(
                body=source.getvalue(),
                content_type="image/png",
            )

        app.router.add_get("/chart.png", image_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            result = await inspect_image(
                InspectImageArgs(url=f"http://127.0.0.1:{port}/chart.png"),
                ToolContext(
                    session_id="image-direct",
                    tracer=None,
                    services={"crawler": _TestCrawler()},
                ),
            )
        finally:
            await runner.cleanup()

        self.assertTrue(result.structured_data["data_url"].startswith("data:image/jpeg;base64,"))
        self.assertGreater(result.structured_data["image_bytes"], 0)

    async def test_agent_tool_flow_adds_image_to_next_user_message(self) -> None:
        """Agent 执行 inspect_image 后，应将图片注入下一轮用户视觉消息。"""

        from PIL import Image

        image = Image.new("RGB", (160, 100), (220, 80, 30))
        source = io.BytesIO()
        image.save(source, format="PNG")
        app = web.Application()

        async def image_handler(_request: web.Request) -> web.Response:
            return web.Response(
                body=source.getvalue(),
                content_type="image/png",
            )

        app.router.add_get("/chart.png", image_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        image_url = f"http://127.0.0.1:{port}/chart.png"

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(
                            id="img-1",
                            name="inspect_image",
                            arguments={"url": image_url},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="图表显示收入持续增长。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            registry = ToolRegistry()
            registry.discover("harness_agent.tools")
            registry.activate_preset(get_tool_preset("runner"))
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda sid: TraceRecorder(temp_dir, sid),
                config=AgentConfig(max_steps=3, timeout_seconds=5),
                services={"crawler": _TestCrawler()},
            )
            result = await agent.run("看一下这张图")
        await runner.cleanup()

        self.assertTrue(result.success)
        self.assertEqual(result.tool_call_count, 1)
        next_messages = adapter.requests[1].messages
        image_messages = [
            message
            for message in next_messages
            if message.role == "user"
            and (message.content or "").startswith("![网页图片](data:image/")
        ]
        self.assertEqual(len(image_messages), 1)


if __name__ == "__main__":
    unittest.main()
