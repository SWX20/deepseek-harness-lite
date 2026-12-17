"""网页图片视觉工具测试。"""

import io
import tempfile
import unittest
from types import SimpleNamespace

from aiohttp import web

from harness_agent.core.exceptions import WebFetchError
from harness_agent.core.agent import Agent, AgentConfig
from harness_agent.core.presets import get_tool_preset
from harness_agent.core.registry import ToolContext, ToolRegistry
from harness_agent.core.schemas import ModelResponse, ToolCall
from harness_agent.core.session import SessionManager
from harness_agent.core.tracing import TraceRecorder
from harness_agent.tools.inspect_image import ImageInspectService, InspectImageArgs, inspect_image
from tests.helpers import ScriptedModelAdapter


class _TestCrawler:
    """仅实现 URL 安全校验的测试 crawler。"""

    async def validate_url(self, raw_url: str) -> str:
        return raw_url


class _RejectPrivateRedirectCrawler:
    async def validate_url(self, raw_url: str) -> str:
        if raw_url.endswith("/private"):
            raise WebFetchError("redirect blocked for SSRF")
        return raw_url


class _ToolCrawler(_TestCrawler):
    def __init__(self) -> None:
        self.config = SimpleNamespace(max_chars=12000, timeout_seconds=2)

    async def crawl(self, raw_url, *, max_chars=None, focus=None, max_retries_override=None):
        return SimpleNamespace(
            requested_url=raw_url,
            final_url=raw_url,
            status_code=200,
            title="Article",
            markdown="页面正文用于并发工具顺序测试。",
            truncated=False,
            cached=False,
            elapsed_ms=1,
            images=[],
        )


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

    async def test_image_inspector_reuses_cache_for_same_url(self) -> None:
        """同一图片 URL 第二次检查应命中缓存，只向服务端发送一次请求。"""

        from PIL import Image

        image = Image.new("RGB", (140, 90), (20, 90, 180))
        source = io.BytesIO()
        image.save(source, format="PNG")
        calls = 0
        app = web.Application()

        async def image_handler(_request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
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
        crawler = _TestCrawler()
        service = ImageInspectService(validate_url=crawler.validate_url)
        try:
            first = await inspect_image(
                InspectImageArgs(url=image_url),
                ToolContext(
                    session_id="image-cache-first",
                    tracer=None,
                    services={
                        "crawler": crawler,
                        "image_inspector": service,
                    },
                ),
            )
            second = await inspect_image(
                InspectImageArgs(url=image_url),
                ToolContext(
                    session_id="image-cache-second",
                    tracer=None,
                    services={
                        "crawler": crawler,
                        "image_inspector": service,
                    },
                ),
            )
        finally:
            await service.close()
            await runner.cleanup()

        self.assertEqual(calls, 1)
        self.assertEqual(
            first.structured_data["data_url"],
            second.structured_data["data_url"],
        )
        self.assertTrue(second.structured_data["cached"])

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

    async def test_redirect_to_private_address_is_blocked(self) -> None:
        """302 跳转到内网地址时应被 URL 安全校验拦截。"""

        app = web.Application()

        async def redirect_handler(_request: web.Request) -> web.Response:
            return web.Response(
                status=302,
                headers={"Location": "/private"},
            )

        app.router.add_get("/redirect", redirect_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            with self.assertRaises(WebFetchError):
                await inspect_image(
                    InspectImageArgs(url=f"http://127.0.0.1:{port}/redirect"),
                    ToolContext(
                        session_id="redirect-block",
                        tracer=None,
                        services={"crawler": _RejectPrivateRedirectCrawler()},
                    ),
                )
        finally:
            await runner.cleanup()

    async def test_concurrent_tool_image_message_is_after_all_tool_messages(self) -> None:
        """并发 inspect_image + web_fetch 时，视觉用户消息必须位于所有 tool 消息之后。"""

        from PIL import Image

        image = Image.new("RGB", (150, 100), (20, 90, 120))
        source = io.BytesIO()
        image.save(source, format="PNG")
        app = web.Application()

        async def image_handler(_request: web.Request) -> web.Response:
            return web.Response(body=source.getvalue(), content_type="image/png")

        app.router.add_get("/chart.png", image_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        image_url = f"http://127.0.0.1:{port}/chart.png"
        article_url = f"http://127.0.0.1:{port}/article"
        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="img-1", name="inspect_image", arguments={"url": image_url}),
                        ToolCall(id="web-1", name="web_fetch", arguments={"url": article_url}),
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="已完成图片和网页并发检查。", finish_reason="stop"),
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
                services={"crawler": _ToolCrawler()},
            )
            result = await agent.run("并发检查图片和网页")
        await runner.cleanup()

        self.assertTrue(result.success)
        messages = adapter.requests[1].messages
        tool_messages = [
            message for message in messages if message.role == "tool"
        ]
        image_messages = [
            message
            for message in messages
            if message.role == "user"
            and (message.content or "").startswith("![网页图片](data:image/")
        ]
        self.assertEqual(len(tool_messages), 2)
        self.assertEqual(len(image_messages), 1)
        self.assertLess(
            max(index for index, message in enumerate(messages) if message.role == "tool"),
            next(
                index
                for index, message in enumerate(messages)
                if message.role == "user"
                and (message.content or "").startswith("![网页图片](data:image/")
            ),
        )


if __name__ == "__main__":
    unittest.main()
