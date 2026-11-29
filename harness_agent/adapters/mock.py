"""离线 Mock 模型适配器。

只在测试和无 API Key 的本地演示中使用，不对接真实大模型。它会根据用户任务中的
URL 生成一次 crawl_webpage 工具调用，看到工具结果后返回截断摘要。
"""

# json 用于生成流式兼容的工具参数。
import json
# re 用于从任务文本提取 URL。
import re
# AsyncIterator 标注流式接口。
from typing import AsyncIterator

# 基类与配置。
from harness_agent.core.adapter import ModelAdapter, ModelAdapterConfig
# 响应模型。
from harness_agent.core.schemas import (
    ModelRequest,
    ModelResponse,
    StreamEvent,
    ToolCall,
    TokenUsage,
)


class MockModelAdapter(ModelAdapter):
    """确定性的离线模型，实现与真实适配器相同的接口。"""

    def __init__(self, config: ModelAdapterConfig | None = None) -> None:
        """初始化 mock 配置。"""

        # mock 不需要网络地址，但基类要求有基础配置。
        super().__init__(
            config
            or ModelAdapterConfig(
                model="mock-model",
                api_key="",
                base_url="mock://local",
            )
        )

    @staticmethod
    def _extract_url(messages) -> str | None:
        """从用户消息中找第一个像 URL 的字符串。"""

        # 逆序查找，最近的用户任务优先。
        for message in reversed(messages):
            # 只看用户消息。
            if message.role != "user" or not message.content:
                # 跳过 system/assistant/tool。
                continue
            # 支持普通域名、IPv4 和 localhost，便于本地端到端测试。
            match = re.search(
                r"(?:https?://)?"
                r"(?:localhost|(?:\d{1,3}\.){3}\d{1,3}|(?:[\w-]+\.)+[a-zA-Z]{2,})"
                r"(?::\d+)?(?:/[^\s，。；;]*)?",
                message.content,
            )
            # 找到就返回去掉末尾标点的 URL。
            if match:
                # rstrip 清理中文标点和斜杠末尾。
                return match.group(0).rstrip(".,，。；;)）]】")
        # 没有 URL。
        return None

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """根据上下文生成工具调用或最终摘要。"""

        # 查找最近的 tool 消息。
        tool_messages = [message for message in request.messages if message.role == "tool"]
        # 没有工具结果时发起爬虫调用。
        if not tool_messages:
            # 提取 URL。
            url = self._extract_url(request.messages)
            # 没找到 URL 时直接返回说明。
            if not url:
                # 返回普通文本。
                return ModelResponse(
                    content="请在任务中提供一个要抓取的 URL。",
                    finish_reason="stop",
                    model="mock-model",
                )
            # 生成确定性的工具调用。
            return ModelResponse(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="mock-call-1",
                        name="crawl_webpage",
                        arguments={"url": url, "max_chars": 8000},
                        raw_arguments=json.dumps({"url": url, "max_chars": 8000}),
                    )
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                model="mock-model",
            )
        # 有工具结果时返回一个可读摘要，真实场景由 DeepSeek 完成总结。
        latest_content = tool_messages[-1].content or ""
        # 去掉过长正文，保留前 1200 字符。
        summary = latest_content[:1200]
        # 追加明确标记，避免把 mock 输出误认为真实模型结果。
        return ModelResponse(
            content=(
                "[MOCK 模式摘要]\n"
                f"已成功读取工具结果，共 {len(latest_content)} 字符。\n\n"
                f"{summary}"
            ),
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            model="mock-model",
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """把 complete 结果拆成文本事件，便于验证流式接口。"""

        # 先执行确定性逻辑。
        response = await self.complete(request)
        # 工具调用场景分片发送参数，模拟真实流式协议。
        if response.tool_calls:
            # 一个工具调用。
            call = response.tool_calls[0]
            # 第一片携带 ID 和名称。
            yield StreamEvent(
                event_type="tool_call_delta",
                tool_call={
                    "index": 0,
                    "id": call.id,
                    "function": {"name": call.name, "arguments": ""},
                },
            )
            # 参数 JSON 分两片。
            raw = json.dumps(call.arguments, ensure_ascii=False)
            # 中间位置。
            middle = max(1, len(raw) // 2)
            # 第一段。
            yield StreamEvent(
                event_type="tool_call_delta",
                tool_call={"index": 0, "function": {"arguments": raw[:middle]}},
            )
            # 第二段。
            yield StreamEvent(
                event_type="tool_call_delta",
                tool_call={"index": 0, "function": {"arguments": raw[middle:]}},
            )
        # 文本按 40 字符切片发送。
        elif response.content:
            # range 逐步切片。
            for index in range(0, len(response.content), 40):
                # 发出文本增量。
                yield StreamEvent(
                    event_type="text_delta",
                    text=response.content[index : index + 40],
                )
        # 最后发送 done。
        yield StreamEvent(
            event_type="done",
            finish_reason=response.finish_reason,
            usage=response.usage,
        )

