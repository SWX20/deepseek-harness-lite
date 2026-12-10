"""Agent 主循环测试。"""

# asyncio 用于验证同一批工具调用确实并发运行。
import asyncio
# tempfile 创建隔离的 tracing 目录。
import tempfile
# unittest 标准库。
import unittest
from datetime import datetime, timezone
# Path 用于日志路径。
from pathlib import Path
from unittest.mock import patch

# Pydantic 参数模型。
from pydantic import BaseModel

# Agent 和注册中心。
from harness_agent.core.agent import DEFAULT_SYSTEM_PROMPT, Agent, AgentConfig
from harness_agent.core.adapter import ModelAdapter, ModelAdapterConfig
from harness_agent.core.registry import ToolContext, ToolRegistry
# 响应模型。
from harness_agent.core.schemas import ModelResponse, StreamEvent, ToolCall, ToolResult
# 会话管理和 tracing。
from harness_agent.core.session import SessionManager
from harness_agent.core.tracing import TraceRecorder
# 脚本模型。
from tests.helpers import ScriptedModelAdapter


class AddArgs(BaseModel):
    """测试工具参数。"""

    # 两个整数。
    a: int
    b: int


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
    """验证模型和工具的多轮协作。"""

    def test_system_prompt_allows_offline_fallback(self) -> None:
        """提示词必须允许搜索失败后基于模型知识回答。"""

        self.assertIn("未能联网核实", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("不要只回复失败原因", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("没有来源支持的结论", DEFAULT_SYSTEM_PROMPT)

    async def test_agent_executes_websearch_and_web_fetch_concurrently(self) -> None:
        """模型同一轮请求搜索和抓取时，两项工具应并发执行。"""

        registry = ToolRegistry()
        both_started = asyncio.Event()
        started_count = 0

        async def run_tool(args: AddArgs, context: ToolContext) -> ToolResult:
            nonlocal started_count
            started_count += 1
            if started_count == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=0.5)
            return ToolResult(content=f"{args.a + args.b}")

        registry.register(
            function=run_tool,
            name="websearch",
            description="测试搜索工具",
            args_model=AddArgs,
        )
        registry.register(
            function=run_tool,
            name="web_fetch",
            description="测试页面抓取工具",
            args_model=AddArgs,
        )
        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="search-1", name="websearch", arguments={"a": 1, "b": 2}),
                        ToolCall(id="fetch-1", name="web_fetch", arguments={"a": 3, "b": 4}),
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="搜索和页面读取完成。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=3, timeout_seconds=5),
            )
            result = await agent.run("搜索并读取页面")

        self.assertTrue(result.success)
        self.assertEqual(result.tool_call_count, 2)
        session = await agent.sessions.get(result.session_id)
        self.assertIsNotNone(session)
        self.assertEqual(
            [record.tool_name for record in session.tool_history],
            ["websearch", "web_fetch"],
        )
        self.assertTrue(all(record.success for record in session.tool_history))

    async def test_agent_calls_tool_then_answers(self) -> None:
        """第一轮调用工具，第二轮输出最终答案。"""

        # 注册一个加法工具。
        registry = ToolRegistry()

        @registry.tool(name="add")
        async def add(args: AddArgs, context: ToolContext) -> ToolResult:
            """计算两数之和。"""

            # 返回结果。
            return ToolResult(content=str(args.a + args.b), structured_data={"sum": args.a + args.b})

        # 第一轮模型请求工具，第二轮返回最终答案。
        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call-1",
                            name="add",
                            arguments={"a": 2, "b": 3},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    content="计算结果是 5。",
                    finish_reason="stop",
                ),
            ]
        )
        # 使用临时目录保存 tracing。
        with tempfile.TemporaryDirectory() as temp_dir:
            # 会话管理。
            sessions = SessionManager()
            # 创建 Agent。
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=sessions,
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=3, timeout_seconds=5),
            )
            # 执行任务。
            result = await agent.run("请计算 2 + 3")
            # 结果成功。
            self.assertTrue(result.success)
            # 最终答案正确。
            self.assertEqual(result.answer, "计算结果是 5。")
            # 两次模型调用。
            self.assertEqual(result.iterations, 2)
            # 一次工具调用。
            self.assertEqual(result.tool_call_count, 1)
            # 第二次请求中必须包含 tool 消息。
            self.assertEqual(adapter.requests[1].messages[-1].role, "tool")
            # tool 消息内容正确。
            self.assertEqual(adapter.requests[1].messages[-1].content, "5")
            # tracing 文件必须存在。
            trace_path = Path(temp_dir) / "runs" / f"{result.session_id}.jsonl"
            self.assertTrue(trace_path.exists())
            # tracing 至少包含 Agent 轮次开始和完成。
            trace_text = trace_path.read_text(encoding="utf-8")
            # 检查关键事件。
            self.assertIn("agent.turn.started", trace_text)
            self.assertIn("agent.turn.completed", trace_text)
            # 检查模型 prompt。
            self.assertIn("model.prompt", trace_text)
            # 检查工具结果。
            self.assertIn("tool.result", trace_text)
            # 会话状态为完成。
            session = await sessions.get(result.session_id)
            # 会话必须存在。
            self.assertIsNotNone(session)
            # 状态断言。
            self.assertEqual(session.status, "completed")

    async def test_agent_forces_answer_after_max_steps(self) -> None:
        """工具轮数耗尽后，应禁用工具并基于已有结果收尾。"""

        # 空工具注册中心。
        registry = ToolRegistry()

        @registry.tool(name="noop")
        async def noop(args: AddArgs, context: ToolContext) -> ToolResult:
            """无操作工具。"""

            # 返回固定文本。
            return ToolResult(content="ok")

        # 前两轮请求工具，第三轮在禁用工具后给出最终答案。
        responses = [
            ModelResponse(
                tool_calls=[
                    ToolCall(id=f"call-{index}", name="noop", arguments={"a": 1, "b": 2})
                ],
                finish_reason="tool_calls",
            )
            for index in range(2)
        ] + [ModelResponse(content="基于工具结果给出的最终答案。", finish_reason="stop")]
        # 脚本模型。
        adapter = ScriptedModelAdapter(responses)
        # 临时日志目录。
        with tempfile.TemporaryDirectory() as temp_dir:
            # 创建 Agent，最多两轮。
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=2, timeout_seconds=5),
            )
            # 执行。
            result = await agent.run("无限调用工具")
            # 强制收尾后返回成功。
            self.assertTrue(result.success)
            self.assertEqual(result.answer, "基于工具结果给出的最终答案。")
            # 两轮工具加一轮强制作答。
            self.assertEqual(result.iterations, 3)
            # 收尾调用不能再暴露工具。
            self.assertEqual(adapter.requests[2].tools, [])
            # 收尾提示要求即使工具失败也要基于知识回答。
            self.assertIn("已有的知识", adapter.requests[2].messages[-1].content)

    async def test_agent_fails_when_forced_answer_is_empty(self) -> None:
        """禁用工具后模型仍不给答案时，返回最大步数错误。"""

        registry = ToolRegistry()

        @registry.tool(name="noop")
        async def noop(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="ok")

        responses = [
            ModelResponse(
                tool_calls=[
                    ToolCall(id=f"call-{index}", name="noop", arguments={"a": 1, "b": 2})
                ],
                finish_reason="tool_calls",
            )
            for index in range(2)
        ] + [ModelResponse(content="", finish_reason="stop")]
        adapter = ScriptedModelAdapter(responses)
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=2, timeout_seconds=5),
            )
            result = await agent.run("持续调用工具")

        self.assertFalse(result.success)
        self.assertEqual(result.error["error_code"], "AGENT_MAX_STEPS")

    async def test_tool_budget_skips_extra_search_and_forces_answer(self) -> None:
        """超过搜索预算的调用应被跳过，并立即进入强制作答。"""

        registry = ToolRegistry()

        @registry.tool(name="websearch")
        async def websearch_tool(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="search result")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(
                            id=f"search-{index}",
                            name="websearch",
                            arguments={"a": 1, "b": 2},
                        )
                        for index in range(3)
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="基于已有搜索结果回答。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            sessions = SessionManager()
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=sessions,
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(
                    max_steps=3,
                    timeout_seconds=5,
                    max_search_calls=2,
                ),
            )
            result = await agent.run("执行三次搜索")
            session = await sessions.get(result.session_id)

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "基于已有搜索结果回答。")
        self.assertEqual(result.iterations, 2)
        self.assertEqual(result.tool_call_count, 3)
        self.assertEqual(adapter.requests[1].tools, [])
        self.assertIsNotNone(session)
        limited = [
            record for record in session.tool_history if "TOOL_LIMIT" in record.content
        ]
        self.assertEqual(len(limited), 1)
        self.assertTrue(limited[0].structured_data["limit_exceeded"])

    async def test_agent_verifies_tool_answer(self) -> None:
        """工具型回答应经过一次事实核验，并采用修订后的文本。"""

        registry = ToolRegistry()

        @registry.tool(name="websearch")
        async def websearch_tool(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="source evidence")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="search-1", name="websearch", arguments={"a": 1, "b": 2})
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="草稿回答，包含需要核验的事实。", finish_reason="stop"),
                ModelResponse(content="核验后的最终回答。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(
                    max_steps=3,
                    timeout_seconds=5,
                    verify_answers=True,
                    verify_min_chars=1,
                ),
            )
            result = await agent.run("需要核验的问题")

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "核验后的最终回答。")
        self.assertEqual(result.iterations, 3)
        self.assertEqual(adapter.requests[2].tools, [])
        self.assertIn("事实核验", adapter.requests[2].messages[-1].content)
        self.assertIn("不要新增任何 URL", adapter.requests[2].messages[-1].content)

    async def test_agent_run_turn_preserves_conversation_history(self) -> None:
        """交互式聊天的后续轮次保留之前的用户和助手消息。"""

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(content="你好，我可以帮你查网页。", finish_reason="stop"),
                ModelResponse(content="我记得你刚才问候了我。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=ToolRegistry(),
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=2, timeout_seconds=5),
            )
            session = await agent.sessions.create("交互式终端聊天")

            first = await agent.run_turn(session, "你好")
            second = await agent.run_turn(session, "你还记得我刚才说什么吗？")

        self.assertTrue(first.success)
        self.assertTrue(second.success)
        self.assertEqual(first.session_id, second.session_id)
        self.assertEqual(adapter.requests[1].messages[1].content, "你好")
        self.assertEqual(adapter.requests[1].messages[2].content, "你好，我可以帮你查网页。")
        self.assertEqual(adapter.requests[1].messages[-1].content, "你还记得我刚才说什么吗？")

    async def test_current_date_context_refreshes_each_turn(self) -> None:
        adapter = ScriptedModelAdapter(
            [
                ModelResponse(content="今天日期已知。", finish_reason="stop"),
                ModelResponse(content="日期已更新。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=ToolRegistry(),
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=2, timeout_seconds=5),
            )
            session = await agent.sessions.create("交互式终端聊天")
            with patch("harness_agent.core.agent.datetime") as mocked_datetime:
                mocked_datetime.now.side_effect = [
                    datetime(2026, 11, 30, 6, 0, tzinfo=timezone.utc),
                    datetime(2026, 12, 1, 6, 0, tzinfo=timezone.utc),
                ]
                await agent.run_turn(session, "今天几号？")
                await agent.run_turn(session, "今天几号？")

        first_system_message = adapter.requests[0].messages[0].content
        second_system_message = adapter.requests[1].messages[0].content
        self.assertIn("2026-11-30", first_system_message)
        self.assertIn("2026-12-01", second_system_message)

    async def test_timeout_repairs_incomplete_tool_calls(self) -> None:
        """工具执行超时后，历史中的 tool_calls 必须有对应回复。"""

        registry = ToolRegistry()

        @registry.tool(name="slow")
        async def slow(args: AddArgs, context: ToolContext) -> ToolResult:
            """故意慢于 Agent 超时的工具。"""

            await asyncio.sleep(0.5)
            return ToolResult(content="done")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[ToolCall(id="slow-1", name="slow", arguments={"a": 1, "b": 2})],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="恢复后的回答", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=3, timeout_seconds=0.1),
            )
            session = await agent.sessions.create("超时测试")

            first = await agent.run_turn(session, "执行慢工具")
            self.assertFalse(first.success)
            self._assert_tool_calls_paired(session.messages)
            interrupted = [
                message for message in session.messages if message.role == "tool"
            ]
            self.assertEqual(len(interrupted), 1)
            self.assertIn("INTERRUPTED", interrupted[0].content)

            second = await agent.run_turn(session, "继续")

        self.assertTrue(second.success)
        self.assertEqual(second.answer, "恢复后的回答")

    async def test_context_trimming_keeps_latest_turn(self) -> None:
        """上下文超预算时删除最早轮次，保留系统消息和最新用户消息。"""

        first_question = "第一轮" + "甲" * 1200
        second_question = "第二轮" + "乙" * 1200
        third_question = "第三轮" + "丙" * 1200
        adapter = ScriptedModelAdapter(
            [
                ModelResponse(content="回答一", finish_reason="stop"),
                ModelResponse(content="回答二", finish_reason="stop"),
                ModelResponse(content="回答三", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=ToolRegistry(),
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=2, timeout_seconds=5, max_context_chars=4000),
            )
            session = await agent.sessions.create("上下文测试")
            await agent.run_turn(session, first_question)
            await agent.run_turn(session, second_question)
            third = await agent.run_turn(session, third_question)

        self.assertTrue(third.success)
        third_request = adapter.requests[2]
        contents = [message.content or "" for message in third_request.messages]
        self.assertIn(third_question, contents)
        self.assertIn(second_question, contents)
        self.assertNotIn(first_question, contents)
        self.assertEqual(third_request.messages[0].role, "system")

    async def test_streaming_callback_receives_text_deltas(self) -> None:
        """交互式入口传入回调时，Agent 应消费流式事件。"""

        adapter = ScriptedModelAdapter(
            [ModelResponse(content="流式回答", finish_reason="stop")]
        )
        chunks: list[str] = []
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=ToolRegistry(),
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=2, timeout_seconds=5),
            )
            session = await agent.sessions.create("流式测试")
            result = await agent.run_turn(session, "你好", on_text=chunks.append)

        self.assertTrue(result.success)
        self.assertEqual("".join(chunks), "流式回答")
        self.assertEqual(result.answer, "流式回答")

    async def test_streaming_aggregates_tool_calls(self) -> None:
        """流式模式下分片的工具参数应聚合后执行。"""

        class StreamingToolAdapter(ModelAdapter):
            def __init__(self) -> None:
                super().__init__(
                    ModelAdapterConfig(
                        model="stream-tool-model",
                        api_key="",
                        base_url="stream://local",
                    )
                )
                self.calls = 0
                self.requests = []

            async def complete(self, request):
                raise AssertionError("流式模式不应调用 complete")

            async def stream(self, request):
                self.requests.append(request)
                if self.calls == 0:
                    yield StreamEvent(
                        event_type="tool_call_delta",
                        tool_call={
                            "index": 0,
                            "id": "stream-add-1",
                            "function": {"name": "add", "arguments": ""},
                        },
                    )
                    yield StreamEvent(
                        event_type="tool_call_delta",
                        tool_call={"index": 0, "function": {"arguments": '{"a": 2,'}},
                    )
                    yield StreamEvent(
                        event_type="tool_call_delta",
                        tool_call={"index": 0, "function": {"arguments": '"b": 3}'}},
                    )
                    yield StreamEvent(event_type="done", finish_reason="tool_calls")
                else:
                    yield StreamEvent(event_type="text_delta", text="结果是")
                    yield StreamEvent(event_type="text_delta", text=" 5。")
                    yield StreamEvent(event_type="done", finish_reason="stop")
                self.calls += 1

        registry = ToolRegistry()

        @registry.tool(name="add")
        async def add(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content=str(args.a + args.b))

        adapter = StreamingToolAdapter()
        chunks: list[str] = []
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=3, timeout_seconds=5),
            )
            result = await agent.run("请计算", on_text=chunks.append)
            session = await agent.sessions.get(result.session_id)

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "结果是 5。")
        self.assertEqual(result.tool_call_count, 1)
        self.assertEqual("".join(chunks), "结果是 5。")
        self.assertEqual(adapter.requests[1].messages[-1].role, "tool")
        self.assertEqual(adapter.requests[1].messages[-1].content, "5")
        self.assertIsNotNone(session)

    def _assert_tool_calls_paired(self, messages) -> None:
        """断言每条 assistant 工具调用后面都有对应 tool 消息。"""

        for index, message in enumerate(messages):
            if message.role != "assistant" or not message.tool_calls:
                continue
            cursor = index + 1
            replied: set[str] = set()
            while cursor < len(messages) and messages[cursor].role == "tool":
                replied.add(messages[cursor].tool_call_id or "")
                cursor += 1
            self.assertEqual(replied, {call.id for call in message.tool_calls})


if __name__ == "__main__":
    # 直接运行。
    unittest.main()

