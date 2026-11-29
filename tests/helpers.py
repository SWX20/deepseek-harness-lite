"""测试共享的本地 HTTP 服务和脚本化模型。"""

# asyncio 提供事件等待。
import asyncio
# json 处理模拟模型请求和 SSE 响应。
import json
# AsyncIterator 标注脚本模型流接口。
from typing import AsyncIterator

# aiohttp.web 启动临时本地服务。
from aiohttp import web

# 模型抽象与配置。
from harness_agent.core.adapter import ModelAdapter, ModelAdapterConfig
# 响应与流事件。
from harness_agent.core.schemas import ModelRequest, ModelResponse, StreamEvent, TokenUsage


ARTICLE_HTML = """
<!doctype html>
<html lang="zh-CN">
<head>
    <meta charset="utf-8">
    <title>测试文章标题</title>
    <meta name="description" content="这是一篇用于测试的页面">
</head>
<body>
    <header class="site-header"><a href="/">首页</a></header>
    <nav class="top-nav"><a href="/nav">导航链接</a></nav>
    <div class="ad-banner">广告：立即购买</div>
    <main>
        <article>
            <h1>Agent 工程实践</h1>
            <p>这是正文第一段，包含 <strong>重点内容</strong> 和 <a href="/detail">相对链接</a>。</p>
            <p>这是正文第二段，用于验证 HTML 清洗和 Markdown 转换。</p>
            <ul><li>工具注册</li><li>会话追踪</li></ul>
            <pre><code>print("hello")</code></pre>
        </article>
    </main>
    <aside class="sidebar">推荐阅读</aside>
    <footer>版权所有，不应进入正文</footer>
</body>
</html>
"""


class LocalTestServer:
    """测试用 aiohttp 服务，同时模拟目标网页和模型接口。"""

    def __init__(self) -> None:
        """初始化计数器。"""

        # 记录接口调用次数，用于验证重试。
        self.counters: dict[str, int] = {}
        # runner 和 site 在 start 中创建。
        self.runner: web.AppRunner | None = None
        # 实际监听端口。
        self.port = 0

    async def start(self) -> None:
        """启动监听随机空闲端口。"""

        # 创建应用并注册路由。
        app = web.Application()
        # 普通文章页。
        app.router.add_get("/article", self._article)
        # 302 重定向页。
        app.router.add_get("/redirect", self._redirect)
        # 404 页面。
        app.router.add_get("/missing", self._missing)
        # 前两次 503、第三次成功的页面。
        app.router.add_get("/flaky", self._flaky)
        # 模拟验证码页。
        app.router.add_get("/challenge", self._challenge)
        # 模拟 OpenAI Chat Completions。
        app.router.add_post("/v1/chat/completions", self._chat_completions)
        # 创建 runner。
        self.runner = web.AppRunner(app)
        # 完成应用初始化。
        await self.runner.setup()
        # 监听本机随机端口。
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        # 启动监听。
        await site.start()
        # 从 socket 读取真实端口。
        self.port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

    async def stop(self) -> None:
        """停止测试服务。"""

        # runner 存在时必须清理。
        if self.runner is not None:
            # 清理全部连接。
            await self.runner.cleanup()
            # 清空引用。
            self.runner = None

    def url(self, path: str) -> str:
        """生成测试服务的绝对 URL。"""

        # 保证 path 以斜杠开头。
        normalized = path if path.startswith("/") else f"/{path}"
        # 返回本机地址。
        return f"http://127.0.0.1:{self.port}{normalized}"

    async def _article(self, request: web.Request) -> web.Response:
        """返回结构完整的测试文章。"""

        # 记录调用次数。
        self.counters["article"] = self.counters.get("article", 0) + 1
        # 明确 charset，验证解码流程。
        return web.Response(
            text=ARTICLE_HTML,
            content_type="text/html",
            charset="utf-8",
        )

    async def _redirect(self, request: web.Request) -> web.Response:
        """返回 302 到文章页。"""

        # 使用相对 Location 验证 URL join。
        raise web.HTTPFound(location="/article")

    async def _missing(self, request: web.Request) -> web.Response:
        """返回 404。"""

        # 文本正文不影响状态码测试。
        return web.Response(status=404, text="not found")

    async def _flaky(self, request: web.Request) -> web.Response:
        """前两次返回 503，后续返回正常文章。"""

        # 计数。
        count = self.counters.get("flaky", 0) + 1
        # 写回。
        self.counters["flaky"] = count
        # 前两次模拟临时故障。
        if count <= 2:
            # Retry-After=0 缩短测试时间。
            return web.Response(status=503, text="temporary", headers={"Retry-After": "0"})
        # 后续成功。
        return web.Response(text=ARTICLE_HTML, content_type="text/html", charset="utf-8")

    async def _challenge(self, request: web.Request) -> web.Response:
        """返回反爬挑战页。"""

        # 短正文和关键词会触发反爬识别。
        return web.Response(
            text="<html><title>安全验证</title><body>Checking your browser. Please enable JavaScript.</body></html>",
            content_type="text/html",
            charset="utf-8",
        )

    async def _chat_completions(self, request: web.Request) -> web.StreamResponse:
        """同时模拟流式和非流式模型接口。"""

        # 解析请求体。
        payload = await request.json()
        # 特定模型名用于验证 429 重试。
        if payload.get("model") == "rate-limit-model":
            # 计数。
            count = self.counters.get("rate_limit", 0) + 1
            # 写回。
            self.counters["rate_limit"] = count
            # 第一次返回 429。
            if count == 1:
                # Retry-After=0 便于快速测试。
                return web.Response(
                    status=429,
                    text="rate limited",
                    headers={"Retry-After": "0"},
                )
        # 流式分支。
        if payload.get("stream"):
            # 创建 SSE 响应。
            response = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream"},
            )
            # 准备发送响应头。
            await response.prepare(request)
            # 第一条文本增量。
            first = {
                "choices": [{"delta": {"content": "你好，"}, "finish_reason": None}],
            }
            # 第二条文本增量。
            second = {
                "choices": [{"delta": {"content": "这是流式回复。"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
            }
            # 按 SSE 协议写入两个事件。
            await response.write(
                f"data: {json.dumps(first, ensure_ascii=False)}\n\n".encode("utf-8")
            )
            # 写第二个事件。
            await response.write(
                f"data: {json.dumps(second, ensure_ascii=False)}\n\n".encode("utf-8")
            )
            # 发送结束标记。
            await response.write(b"data: [DONE]\n\n")
            # 结束响应。
            return response
        # 非流式分支：返回一条带工具调用的响应。
        data = {
            "id": "chatcmpl-test",
            "model": payload.get("model", "test-model"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-test-1",
                                "type": "function",
                                "function": {
                                    "name": "echo",
                                    "arguments": '{"text": "hello"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
        # 返回 JSON。
        return web.json_response(data)


class ScriptedModelAdapter(ModelAdapter):
    """按预设顺序返回响应，用于精确测试 Agent 循环。"""

    def __init__(self, responses: list[ModelResponse]) -> None:
        """保存响应队列。"""

        # 使用内存配置。
        super().__init__(
            ModelAdapterConfig(
                model="scripted-model",
                api_key="",
                base_url="scripted://local",
            )
        )
        # 复制响应列表，避免测试对象之间共享。
        self.responses = list(responses)
        # 记录每次请求，便于断言 prompt 上下文。
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """弹出下一条预设响应。"""

        # 保存请求。
        self.requests.append(request)
        # 队列为空说明 Agent 多调用了一次。
        if not self.responses:
            # 直接抛出断言错误。
            raise AssertionError("ScriptedModelAdapter 响应已耗尽")
        # 返回第一条并移除。
        return self.responses.pop(0)

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """把非流式响应转为简单的文本流。"""

        # 先取响应。
        response = await self.complete(request)
        # 文本存在时分片发送。
        if response.content:
            # 每个字符一个事件便于测试。
            for char in response.content:
                # 发出文本增量。
                yield StreamEvent(event_type="text_delta", text=char)
        # 发送结束事件。
        yield StreamEvent(
            event_type="done",
            finish_reason=response.finish_reason,
            usage=response.usage,
        )

