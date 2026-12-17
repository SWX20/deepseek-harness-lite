"""模型适配器测试，覆盖非流式、SSE 流式和 429 重试。"""

# unittest 标准库。
import json
import unittest

from aiohttp import web

# 适配器与配置。
from harness_agent.adapters.openai_compatible import OpenAICompatibleAdapter
from harness_agent.core.adapter import ModelAdapterConfig
# 请求和消息模型。
from harness_agent.core.schemas import ChatMessage, ModelRequest
# 本地测试服务。
from tests.helpers import LocalTestServer


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    """使用本地 HTTP 服务验证 OpenAI 兼容协议。"""

    async def asyncSetUp(self) -> None:
        """启动本地服务。"""

        # 创建并启动。
        self.server = LocalTestServer()
        # 等待监听完成。
        await self.server.start()

    async def asyncTearDown(self) -> None:
        """关闭本地服务。"""

        # 清理所有连接。
        await self.server.stop()

    def _adapter(self, model: str = "test-model", retries: int = 0) -> OpenAICompatibleAdapter:
        """构造指向本地服务的适配器。"""

        # 返回配置好的实例。
        return OpenAICompatibleAdapter(
            ModelAdapterConfig(
                model=model,
                api_key="test-key",
                base_url=self.server.url("/v1"),
                timeout_seconds=5,
                max_retries=retries,
            )
        )

    async def test_non_stream_tool_call(self) -> None:
        """非流式响应中的 tool_calls 和参数 JSON 被正确解析。"""

        # 创建适配器。
        adapter = self._adapter()
        # 发起请求。
        response = await adapter.complete(
            ModelRequest(
                messages=[ChatMessage(role="user", content="测试")],
            )
        )
        # 必须有一个工具调用。
        self.assertEqual(len(response.tool_calls), 1)
        # 工具名正确。
        self.assertEqual(response.tool_calls[0].name, "echo")
        # 参数 JSON 被解析成字典。
        self.assertEqual(response.tool_calls[0].arguments, {"text": "hello"})
        # token 用量正确。
        self.assertEqual(response.usage.total_tokens, 15)
        # 释放连接。
        await adapter.close()

    async def test_markdown_image_prompt_uses_chat_completions_vision_format(self) -> None:
        """Markdown 附件图片应作为图像块发送，而不是仅作为链接文本。"""

        adapter = self._adapter()
        request = ModelRequest(
            messages=[
                ChatMessage(
                    role="user",
                    content='请识别附件 "索引卡"。\n![附件 1](https://example.org/card.png?sig=private)',
                )
            ]
        )

        payload = adapter._build_payload(request, stream=False)

        self.assertEqual(
            payload["messages"][0]["content"],
            [
                {"type": "text", "text": '请识别附件 "索引卡"。\n'},
                {"type": "text", "text": "附件 1"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.org/card.png?sig=private"},
                },
            ],
        )
        await adapter.close()

    async def test_non_bang_image_attachment_link_uses_vision_format(self) -> None:
        """不带感叹号的图片附件链接应转为图像块，普通网页链接保持纯文本。"""

        adapter = self._adapter()
        request = ModelRequest(
            messages=[
                ChatMessage(
                    role="user",
                    content=(
                        "请结合[附件 1](https://example.org/card.png?sig=1) "
                        "与[参考资料](https://example.org/doc)回答。"
                    ),
                )
            ]
        )

        payload = adapter._build_payload(request, stream=False)

        self.assertEqual(
            payload["messages"][0]["content"],
            [
                {"type": "text", "text": "请结合"},
                {"type": "text", "text": "附件 1"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.org/card.png?sig=1"},
                },
                {"type": "text", "text": " 与[参考资料](https://example.org/doc)回答。"},
            ],
        )
        await adapter.close()

    async def test_inlined_data_url_image_attachment_uses_vision_format(self) -> None:
        """内联 data URL 图片也应作为图像块发送，避免模型再次访问临时地址。"""

        adapter = self._adapter()
        request = ModelRequest(
            messages=[
                ChatMessage(
                    role="user",
                    content="识别 [附件 1](data:image/png;base64,AAAA)",
                )
            ]
        )

        payload = adapter._build_payload(request, stream=False)

        self.assertEqual(
            payload["messages"][0]["content"],
            [
                {"type": "text", "text": "识别 "},
                {"type": "text", "text": "附件 1"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
            ],
        )
        await adapter.close()

    async def test_stream_aggregation(self) -> None:
        """SSE 文本增量可以被聚合为完整响应。"""

        # 创建适配器。
        adapter = self._adapter()
        # 聚合流。
        response = await adapter.aggregate_stream(
            ModelRequest(
                messages=[ChatMessage(role="user", content="流式测试")],
                stream=True,
            )
        )
        # 文本完整。
        self.assertEqual(response.content, "你好，这是流式回复。")
        # usage 来自最后一条 SSE。
        self.assertEqual(response.usage.total_tokens, 7)
        # 结束原因正确。
        self.assertEqual(response.finish_reason, "stop")
        # 释放连接。
        await adapter.close()

    async def test_stream_reasoning_only_marks_empty_content_with_reasoning(self) -> None:
        """流式 SSE 仅返回 reasoning_content 时，聚合结果应写入诊断标记。"""

        app = web.Application()

        async def chat_handler(request: web.Request) -> web.StreamResponse:
            await request.json()
            response = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream"},
            )
            await response.prepare(request)
            event = {
                "choices": [
                    {
                        "delta": {"reasoning_content": "模型仍在推理，尚未输出最终答案。"},
                        "finish_reason": "length",
                    }
                ]
            }
            await response.write(
                f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode()
            )
            await response.write(b"data: [DONE]\n\n")
            return response

        app.router.add_post("/v1/chat/completions", chat_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        adapter = OpenAICompatibleAdapter(
            ModelAdapterConfig(
                model="reasoning-stream-model",
                api_key="test-key",
                base_url=f"http://127.0.0.1:{port}/v1",
                timeout_seconds=5,
                max_retries=0,
            )
        )
        try:
            response = await adapter.aggregate_stream(
                ModelRequest(
                    messages=[ChatMessage(role="user", content="推理测试")],
                    stream=True,
                )
            )
        finally:
            await adapter.close()
            await runner.cleanup()

        self.assertIsNone(response.content)
        self.assertIn("仍在推理", response.reasoning_content or "")
        self.assertTrue(response.empty_content_with_reasoning)

    async def test_rate_limit_retry(self) -> None:
        """429 会按 Retry-After 重试并最终成功。"""

        # 第一次 429，第二次成功。
        adapter = self._adapter(model="rate-limit-model", retries=1)
        # 发起请求。
        response = await adapter.complete(
            ModelRequest(
                messages=[ChatMessage(role="user", content="限流测试")],
            )
        )
        # 仍然解析出工具调用。
        self.assertEqual(response.tool_calls[0].name, "echo")
        # 服务端记录两次调用。
        self.assertEqual(self.server.counters["rate_limit"], 2)
        # 释放连接。
        await adapter.close()

    def test_parse_response_marks_empty_content_with_reasoning(self) -> None:
        """content 为空但存在 reasoning_content 时应写入明确诊断标记。"""

        adapter = self._adapter()
        response = adapter._parse_response(
            {
                "model": "reasoning-model",
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "reasoning_content": "模型仍在推理，尚未输出最终答案。",
                        },
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            }
        )

        self.assertIsNone(response.content)
        self.assertIn("仍在推理", response.reasoning_content or "")
        self.assertTrue(response.empty_content_with_reasoning)


if __name__ == "__main__":
    # 直接运行。
    unittest.main()

