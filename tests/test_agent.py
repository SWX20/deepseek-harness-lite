"""Agent 主循环测试。"""

# asyncio 用于验证同一批工具调用确实并发运行。
import asyncio
# tempfile 创建隔离的 tracing 目录。
import tempfile
# time 用于模拟强制收尾的剩余时间预算。
import time
# unittest 标准库。
import unittest
from datetime import datetime, timezone
# Path 用于日志路径。
from pathlib import Path
from unittest.mock import patch

from loguru import logger
# Pydantic 参数模型。
from pydantic import BaseModel

# Agent 和注册中心。
from harness_agent.core.agent import DEFAULT_SYSTEM_PROMPT, Agent, AgentConfig
from harness_agent.core.adapter import ModelAdapter, ModelAdapterConfig
from harness_agent.core.registry import ToolContext, ToolRegistry
# 响应模型。
from harness_agent.core.schemas import (
    ChatMessage,
    ModelResponse,
    StreamEvent,
    ToolCall,
    ToolExecutionRecord,
    ToolResult,
)
# 会话管理和 tracing。
from harness_agent.core.session import AgentSession, SessionManager
from harness_agent.core.tracing import TraceRecorder, configure_logging, redact_data_urls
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
        """提示词必须允许搜索失败后基于模型知识回答，并包含冲突核验指引。"""

        self.assertIn("未能联网核实", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("不要只回复失败原因", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("没有来源支持的结论", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("多源存在冲突时", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("中性关键词", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("题目指定的事实字段", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("标准取值", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("首句只回答主实体的该属性", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("完整组合”还是“某个子概念", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("学历先给高中/大专/学士/硕士/博士层级", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("严格遵循题目要求的输出格式和长度", DEFAULT_SYSTEM_PROMPT)

    def test_system_prompt_guides_inspect_image_for_page_images(self) -> None:
        """默认提示词应引导模型在网页关键图片列表存在时调用 inspect_image。"""

        self.assertIn("inspect_image", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("页面关键图片：", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("不要用 web_fetch 直接抓取图片文件", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("折线图", DEFAULT_SYSTEM_PROMPT)

    def test_default_searches_per_turn_matches_prompt(self) -> None:
        """默认单轮搜索上限应与系统提示词一致。"""

        config = AgentConfig()
        self.assertEqual(config.max_searches_per_turn, 1)
        self.assertIn("每轮最多 1 次 websearch", DEFAULT_SYSTEM_PROMPT)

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

    async def test_agent_falls_back_when_forced_answer_is_empty(self) -> None:
        """强制收尾仍为空时，应返回已成功获取的工具证据而不是整题失败。"""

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

        self.assertTrue(result.success)
        self.assertIn("工具证据", result.answer)
        self.assertIn("ok", result.answer)

    async def test_agent_retries_when_tool_markup_is_returned_as_text(self) -> None:
        """模型把工具调用 XML 当正文时应禁用工具再收尾，而不是提交伪答案。"""

        registry = ToolRegistry()

        @registry.tool(name="noop")
        async def noop(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="已核实的数据")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(
                            id="call-1",
                            name="noop",
                            arguments={"a": 1, "b": 2},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    content=(
                        '<toolcall><invoke name="websearch">'
                        '{"query":"错误格式"}</invoke></toolcall>'
                    ),
                    finish_reason="stop",
                ),
                ModelResponse(content="最终答案是 3。", finish_reason="stop"),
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
            result = await agent.run("计算并回答")

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "最终答案是 3。")
        self.assertEqual(adapter.requests[2].tools, [])

    async def test_single_field_contract_forces_answer_after_fetch(self) -> None:
        """只返回字段的题目拿到网页原文后应停止继续调工具。"""

        registry = ToolRegistry()

        @registry.tool(name="web_fetch")
        async def web_fetch(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="正文第 6 项：1969-10-15")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(
                            id="fetch-1",
                            name="web_fetch",
                            arguments={"a": 1, "b": 2},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="1969-10-15", finish_reason="stop"),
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
            result = await agent.run("请读取原文，只返回 YYYY-MM-DD 格式的日期")

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "1969-10-15")
        self.assertEqual(adapter.requests[1].tools, [])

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
                    max_searches_per_turn=5,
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
            return ToolResult(
                content=(
                    "source evidence\nhttps://example.org/source\n"
                    + "甲" * 30_000
                )
            )

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="search-1", name="websearch", arguments={"a": 1, "b": 2})
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    content="草稿回答，包含需要核验的事实。" + "乙" * 500,
                    finish_reason="stop",
                ),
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
        self.assertIn("答题契约核对", adapter.requests[2].messages[-1].content)
        self.assertIn("每个要求字段", adapter.requests[2].messages[-1].content)
        self.assertIn("首句必须先给该唯一主答案", adapter.requests[2].messages[-1].content)
        self.assertIn("完整组合还是单个子概念", adapter.requests[2].messages[-1].content)
        self.assertIn("删除依据、URL、候选对比", adapter.requests[2].messages[-1].content)
        self.assertIn("不要新增任何 URL", adapter.requests[2].messages[-1].content)
        verification_text = "\n".join(
            message.content or "" for message in adapter.requests[2].messages
        )
        self.assertIn("https://example.org/source", verification_text)
        self.assertLessEqual(
            Agent._context_size(adapter.requests[2].messages),
            26_000,
        )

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

    async def test_hard_timeout_returns_tool_evidence_when_available(self) -> None:
        """硬超时但已有成功工具结果时，应返回证据兜底而不是整体失败。"""

        adapter = ScriptedModelAdapter([])
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=ToolRegistry(),
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=3, timeout_seconds=0.01),
            )
            session = await agent.sessions.create("硬超时证据兜底")
            session.record_tool(
                ToolExecutionRecord(
                    call_id="evidence-1",
                    tool_name="web_fetch",
                    arguments={"url": "https://example.com/report"},
                    success=True,
                    content="关键证据：2026 年营收增长 32%。",
                    elapsed_ms=1,
                    structured_data={
                        "final_url": "https://example.com/report",
                        "title": "财务报告",
                    },
                )
            )

            async def slow_run_loop(**kwargs):
                await asyncio.sleep(0.15)
                return "不应到达这里的最终答案"

            agent._run_loop = slow_run_loop
            result = await agent.run_turn(session, "汇总财务报告")

        self.assertTrue(result.success)
        self.assertIn("营收增长 32%", result.answer)
        self.assertEqual(result.tool_call_count, 1)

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

    async def test_validation_error_does_not_consume_search_budget(self) -> None:
        """工具参数校验失败未发起外部请求，不应消耗搜索预算。"""

        class SearchArgs(BaseModel):
            query: str

        registry = ToolRegistry()

        @registry.tool(name="websearch")
        async def websearch_tool(args: SearchArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content=f"ok:{args.query}")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="bad-1", name="websearch", arguments={}),
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="good-1", name="websearch", arguments={"query": "ok"}),
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="搜索完成。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=4, timeout_seconds=5, max_search_calls=1),
            )
            result = await agent.run("参数出错后重试")

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "搜索完成。")
        self.assertEqual(adapter.requests[2].messages[-1].content, "ok:ok")

    async def test_search_budget_exhaustion_still_allows_write_file(self) -> None:
        """搜索预算耗尽后若仍有其他可用工具，下一轮应隐藏搜索工具但保留 write_file。"""

        registry = ToolRegistry()

        @registry.tool(name="websearch")
        async def websearch_tool(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="search ok")

        @registry.tool(name="write_file")
        async def write_file_tool(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content=f"written:{args.a + args.b}")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="s1", name="websearch", arguments={"a": 1, "b": 2}),
                        ToolCall(id="s2", name="websearch", arguments={"a": 3, "b": 4}),
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="w1", name="write_file", arguments={"a": 19, "b": 23}),
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="已写入结果文件。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=4, timeout_seconds=5, max_search_calls=1),
            )
            result = await agent.run("搜索并写入文件")

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "已写入结果文件。")
        second_turn_tools = [spec.name for spec in adapter.requests[1].tools]
        self.assertEqual(second_turn_tools, ["write_file"])
        self.assertEqual(adapter.requests[2].messages[-1].content, "written:42")

    async def test_empty_response_after_tools_recovers_via_forced_answer(self) -> None:
        """工具执行后若模型返回空正文，应自动切换无工具强制作答并提高输出上限。"""

        registry = ToolRegistry()

        @registry.tool(name="noop")
        async def noop(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="tool evidence")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="call-1", name="noop", arguments={"a": 1, "b": 2})
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="", finish_reason="length"),
                ModelResponse(content="恢复后的准确结论。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=4, timeout_seconds=5, max_tokens=1024),
            )
            result = await agent.run("测试空回复自动恢复")

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "恢复后的准确结论。")
        self.assertEqual(adapter.requests[2].tools, [])
        self.assertGreaterEqual(adapter.requests[2].max_tokens, 4096)

    async def test_single_turn_context_trimming_compacts_older_tool_messages(self) -> None:
        """单轮任务内工具输出超预算时，应优先压缩较早的工具结果并完整保留最新结果。"""

        registry = ToolRegistry()

        @registry.tool(name="read_doc")
        async def read_doc(args: AddArgs, context: ToolContext) -> ToolResult:
            marker = f"工具第{args.a}次输出-"
            return ToolResult(content=marker + ("正文" * 900))

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="c1", name="read_doc", arguments={"a": 1, "b": 0})
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="c2", name="read_doc", arguments={"a": 2, "b": 0})
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="综合最新工具结果作答。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=4, timeout_seconds=5, max_context_chars=4000),
            )
            result = await agent.run("单轮连续调用工具")

        self.assertTrue(result.success)
        third_messages = adapter.requests[2].messages
        self.assertLessEqual(Agent._context_size(third_messages), 4000)
        tool_messages = [message for message in third_messages if message.role == "tool"]
        self.assertEqual(len(tool_messages), 2)
        self.assertIn("较早工具输出已裁剪", tool_messages[0].content or "")
        self.assertNotIn("较早工具输出已裁剪", tool_messages[1].content or "")
        self.assertTrue((tool_messages[1].content or "").startswith("工具第2次输出-"))

    async def test_earlier_tool_batches_kept_intact_below_context_threshold(self) -> None:
        """上下文未达到预算的 75% 时，不得无故折叠较早工具调用批次中的线索。"""

        registry = ToolRegistry()

        @registry.tool(name="read_doc")
        async def read_doc(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content=f"批次{args.a}-" + ("关键线索" * 600))

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="c1", name="read_doc", arguments={"a": 1, "b": 0})
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="c2", name="read_doc", arguments={"a": 2, "b": 0})
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="保留全部线索后完成回答。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=4, timeout_seconds=5, max_context_chars=40000),
            )
            result = await agent.run("多步连续检索")

        self.assertTrue(result.success)
        third_tools = [m for m in adapter.requests[2].messages if m.role == "tool"]
        self.assertEqual(len(third_tools), 2)
        self.assertNotIn("较早工具输出已裁剪", third_tools[0].content or "")
        self.assertNotIn("较早工具输出已裁剪", third_tools[1].content or "")

    async def test_compacting_earlier_websearch_preserves_later_entries_and_urls(self) -> None:
        """折叠较早的 websearch 输出时，应先去预读并均匀缩短摘要，完整保留第 4-6 条关键结果与 URL。"""

        search_output = "\n".join(
            [
                "搜索关键词：人物 学历",
                "成功后端：tavily",
                "1. 结果一\n   摘要：" + ("冗余背景内容" * 100) + "\n   来源：https://example.com/1（搜索后端：tavily）",
                "2. 结果二\n   摘要：" + ("二手转述说明" * 100) + "\n   来源：https://example.com/2（搜索后端：tavily）",
                "3. 结果三\n   摘要：" + ("其他报道内容" * 100) + "\n   来源：https://example.com/3（搜索后端：tavily）",
                "4. 结果四 关键人物简介\n   摘要：关键线索：毕业于 UIUC 数据科学相关专业。\n   来源：https://zhidao.example.com/uiuc（搜索后端：tavily）",
                "5. 结果五 本人社交主页\n   摘要：一手发言：UIUC 同学还在实习。\n   来源：https://x.com/example/uiuc（搜索后端：tavily）",
                "\n深层正文摘录（单页内容）：\n[1] 百科\nhttps://example.com/1\n" + ("导航介绍" * 500),
            ]
        )

        compacted = Agent._compact_tool_output(search_output, max_chars=2400)
        self.assertLessEqual(len(compacted), 2700)
        self.assertIn("4. 结果四 关键人物简介", compacted)
        self.assertIn("毕业于 UIUC 数据科学相关专业", compacted)
        self.assertIn("https://zhidao.example.com/uiuc", compacted)
        self.assertIn("5. 结果五 本人社交主页", compacted)
        self.assertIn("https://x.com/example/uiuc", compacted)
        self.assertIn("较早预读正文已折叠", compacted)

    async def test_verify_min_tool_calls_threshold(self) -> None:
        """设置 verify_min_tool_calls=3 时，2 次工具调用跳过核验，3 次及以上才触发核验。"""

        registry = ToolRegistry()

        @registry.tool(name="ping")
        async def ping(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content=f"ok-{args.a}")

        # 场景 A：仅 2 次工具调用 -> 不触发核验
        adapter_low = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="p1", name="ping", arguments={"a": 1, "b": 0}),
                        ToolCall(id="p2", name="ping", arguments={"a": 2, "b": 0}),
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="两次工具后直接给出的结论，无需核验。", finish_reason="stop"),
            ]
        )
        # 场景 B：3 次工具调用 -> 触发第 3 次模型调用做核验
        adapter_high = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="p1", name="ping", arguments={"a": 1, "b": 0}),
                        ToolCall(id="p2", name="ping", arguments={"a": 2, "b": 0}),
                        ToolCall(id="p3", name="ping", arguments={"a": 3, "b": 0}),
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="草稿结论内容", finish_reason="stop"),
                ModelResponse(content="核验后修正结论内容", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg = AgentConfig(
                max_steps=4,
                timeout_seconds=5,
                verify_answers=True,
                verify_min_tool_calls=3,
                verify_min_chars=1,
            )
            res_low = await Agent(
                adapter=adapter_low,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda sid: TraceRecorder(temp_dir, sid),
                config=cfg,
            ).run("简单两步题")
            res_high = await Agent(
                adapter=adapter_high,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda sid: TraceRecorder(temp_dir, sid),
                config=cfg,
            ).run("复杂三步题")

        self.assertEqual(res_low.iterations, 2)
        self.assertEqual(res_low.answer, "两次工具后直接给出的结论，无需核验。")
        self.assertEqual(res_high.iterations, 3)
        self.assertEqual(res_high.answer, "核验后修正结论内容")

    async def test_all_limited_batch_forces_answer_immediately(self) -> None:
        """当模型同轮仅请求已被限流的工具（无可实际执行调用）时，应立即强制作答而非多耗一轮。"""

        registry = ToolRegistry()

        @registry.tool(name="websearch")
        async def websearch_tool(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="第一轮结果")

        @registry.tool(name="write_file")
        async def write_file_tool(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="ok")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[ToolCall(id="s1", name="websearch", arguments={"a": 1, "b": 0})],
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    tool_calls=[ToolCall(id="s2", name="websearch", arguments={"a": 2, "b": 0})],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="立即强制作答的结论。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda sid: TraceRecorder(temp_dir, sid),
                config=AgentConfig(max_steps=6, timeout_seconds=5, max_search_calls=1),
            )
            result = await agent.run("测试限流幻觉立即收尾")

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "立即强制作答的结论。")
        self.assertEqual(result.iterations, 3)
        self.assertEqual(adapter.requests[2].tools, [])

    async def test_deadline_reserve_triggers_forced_answer_before_timeout(self) -> None:
        """已有工具结果且剩余时间进入收尾保留窗口时，应自动停止调工具并强制作答而非超时失败。"""

        registry = ToolRegistry()

        @registry.tool(name="slow_once")
        async def slow_once(args: AddArgs, context: ToolContext) -> ToolResult:
            await asyncio.sleep(0.28)
            return ToolResult(content="已抓取的关键证据")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[ToolCall(id="s1", name="slow_once", arguments={"a": 1, "b": 0})],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="时间保底强制作答结论。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda sid: TraceRecorder(temp_dir, sid),
                config=AgentConfig(max_steps=5, timeout_seconds=0.35),
            )
            result = await agent.run("测试剩余时间兜底收尾")

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "时间保底强制作答结论。")
        self.assertEqual(result.iterations, 2)
        self.assertEqual(adapter.requests[1].tools, [])
        self.assertIn("时间上限", adapter.requests[1].messages[-1].content or "")

    async def test_exhausted_search_budget_adds_system_notice_on_next_turn(self) -> None:
        """websearch 额度用尽且仍有其余工具可用时，下一轮 system 应提示勿再调搜索且不篡改 tool 原文。"""

        registry = ToolRegistry()

        @registry.tool(name="websearch")
        async def websearch_tool(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="原始搜索结果正文")

        @registry.tool(name="write_file")
        async def write_file_tool(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="ok")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[ToolCall(id="ws1", name="websearch", arguments={"a": 1, "b": 0})],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="结合原始搜索结果的最终回答。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda sid: TraceRecorder(temp_dir, sid),
                config=AgentConfig(max_steps=4, timeout_seconds=5, max_search_calls=1),
            )
            result = await agent.run("测试搜索额度耗尽提示")

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "结合原始搜索结果的最终回答。")
        self.assertIn("websearch 额度已用尽", adapter.requests[1].messages[0].content or "")
        self.assertEqual(adapter.requests[1].messages[-1].content, "原始搜索结果正文")

    async def test_forced_answer_retries_empty_length_with_larger_max_tokens(self) -> None:
        """强制收尾首次因 length 返回空正文且时间充足时，应自动扩大 max_tokens 重试。"""

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(content="", finish_reason="length"),
                ModelResponse(content="扩大输出上限后得到的最终答案。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            sessions = SessionManager()
            agent = Agent(
                adapter=adapter,
                registry=ToolRegistry(),
                sessions=sessions,
                trace_factory=lambda sid: TraceRecorder(temp_dir, sid),
                config=AgentConfig(max_steps=3, timeout_seconds=60, max_tokens=1024),
            )
            session = await sessions.create("强制收尾长度重试")
            answer = await agent._forced_answer(
                session=session,
                tracer=TraceRecorder(temp_dir, "forced-retry"),
                on_text=None,
                deadline=time.monotonic() + 60.0,
            )

        self.assertEqual(answer, "扩大输出上限后得到的最终答案。")
        self.assertEqual(len(adapter.requests), 2)
        self.assertGreaterEqual(adapter.requests[0].max_tokens, 4096)
        self.assertEqual(adapter.requests[1].max_tokens, 8192)
        self.assertIn(
            "精简思考路径",
            adapter.requests[0].messages[-1].content or "",
        )

    async def test_forced_answer_recovers_with_tool_evidence_when_model_errors(self) -> None:
        """强制收尾轮模型请求报错但已有成功工具证据时，应兜底返回证据摘要而不让整题失败。"""

        registry = ToolRegistry()

        @registry.tool(name="websearch")
        async def websearch_tool(args: AddArgs, context: ToolContext) -> ToolResult:
            return ToolResult(content="搜索结果：关键证据条目 A 与来源链接")

        class FlakyForcedAdapter(ScriptedModelAdapter):
            async def complete(self, request):
                if len(self.requests) >= 1:
                    self.requests.append(request)
                    raise RuntimeError("上游代理连接中断")
                return await super().complete(request)

        adapter = FlakyForcedAdapter(
            [
                ModelResponse(
                    tool_calls=[ToolCall(id="ws1", name="websearch", arguments={"a": 1, "b": 0})],
                    finish_reason="tool_calls",
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda sid: TraceRecorder(temp_dir, sid),
                config=AgentConfig(max_steps=1, timeout_seconds=5),
            )
            result = await agent.run("测试收尾异常兜底")

        self.assertTrue(result.success)
        self.assertIn("关键证据条目 A", result.answer)

    async def test_max_searches_per_turn_preserves_budget_for_second_stage_search(self) -> None:
        """单轮并发搜索上限触发时不应扣减总预算，下一轮仍可继续二阶段搜索。"""

        registry = ToolRegistry()
        executed_queries: list[int] = []

        @registry.tool(name="websearch")
        async def websearch_tool(args: AddArgs, context: ToolContext) -> ToolResult:
            executed_queries.append(args.a)
            return ToolResult(content=f"结果:{args.a}")

        adapter = ScriptedModelAdapter(
            [
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="s1", name="websearch", arguments={"a": 1, "b": 0}),
                        ToolCall(id="s2", name="websearch", arguments={"a": 2, "b": 0}),
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="s3", name="websearch", arguments={"a": 3, "b": 0}),
                    ],
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="二阶段检索完成。", finish_reason="stop"),
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=adapter,
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda sid: TraceRecorder(temp_dir, sid),
                config=AgentConfig(
                    max_steps=4,
                    timeout_seconds=5,
                    max_search_calls=2,
                    max_searches_per_turn=1,
                ),
            )
            result = await agent.run("测试分阶段搜索预算保留")

        self.assertTrue(result.success)
        self.assertEqual(executed_queries, [1, 3])
        self.assertEqual([spec.name for spec in adapter.requests[1].tools], ["websearch"])
        session = await agent.sessions.get(result.session_id)
        self.assertIsNotNone(session)
        deferred = [
            record for record in session.tool_history if "TOOL_DEFERRED" in record.content
        ]
        self.assertEqual(len(deferred), 1)
        self.assertIn("单轮最多执行 1 次 websearch", deferred[0].content)

    def test_context_size_counts_image_data_url_as_fixed_cost(self) -> None:
        """图片 data URL 不应按几十万字符 Base64 计入上下文预算。"""

        data_url = "data:image/png;base64," + ("A" * 500_000)
        size = Agent._context_size(
            [ChatMessage(role="user", content=f"请识别图片：{data_url}")]
        )

        self.assertGreaterEqual(size, 256)
        self.assertLess(size, 1000)

    async def test_image_data_url_does_not_trim_tool_results(self) -> None:
        """大图片 data URL 不应把实际工具结果挤到裁剪阈值。"""

        data_url = "data:image/png;base64," + ("A" * 500_000)
        first_result = "较早工具完整结果" + ("甲" * 1600)
        second_result = "最新工具完整结果" + ("乙" * 700)
        session = AgentSession(task="图片题目")
        session.messages = [
            ChatMessage(role="user", content=f"识别并回答：{data_url}"),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(id="c1", name="read_doc", arguments={"a": 1, "b": 0})
                ],
            ),
            ChatMessage(role="tool", tool_call_id="c1", content=first_result),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(id="c2", name="read_doc", arguments={"a": 2, "b": 0})
                ],
            ),
            ChatMessage(role="tool", tool_call_id="c2", content=second_result),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=ScriptedModelAdapter([]),
                registry=ToolRegistry(),
                sessions=SessionManager(),
                trace_factory=lambda sid: TraceRecorder(temp_dir, sid),
                config=AgentConfig(max_context_chars=4000),
            )
            removed = agent._trim_context(session)

        self.assertEqual(removed, 0)
        self.assertEqual(session.messages[2].content, first_result)
        self.assertEqual(session.messages[4].content, second_result)

    async def test_visual_tool_message_does_not_split_original_turn(self) -> None:
        """工具附带的视觉 user 消息不应被误判为新轮次，从而裁掉原题。"""

        session = AgentSession(task="原始题目")
        session.messages = [
            ChatMessage(role="user", content="这是原始用户问题，必须保留。"),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(id="c1", name="inspect_image", arguments={"url": "https://img.example/a.png"})
                ],
            ),
            ChatMessage(role="tool", tool_call_id="c1", content="图片工具结果"),
            ChatMessage(
                role="user",
                content="![网页图片](data:image/jpeg;base64,AAAA)",
            ),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(id="c2", name="web_fetch", arguments={"url": "https://example.com"})
                ],
            ),
            ChatMessage(
                role="tool",
                tool_call_id="c2",
                content="网页工具结果" + ("正文" * 1200),
            ),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = Agent(
                adapter=ScriptedModelAdapter([]),
                registry=ToolRegistry(),
                sessions=SessionManager(),
                trace_factory=lambda sid: TraceRecorder(temp_dir, sid),
                config=AgentConfig(max_context_chars=4000),
            )
            removed = agent._trim_context(session)

        self.assertEqual(removed, 0)
        self.assertEqual(session.messages[0].content, "这是原始用户问题，必须保留。")

    async def test_trace_recorder_redacts_image_data_url(self) -> None:
        """tracing JSONL 中只能保留图片占位符，不得出现原始 Base64。"""

        data_url = "data:image/jpeg;base64," + ("B" * 500_000)
        with tempfile.TemporaryDirectory() as temp_dir:
            tracer = TraceRecorder(temp_dir, "trace-data-url")
            await tracer.emit("agent.turn.started", task=data_url)
            trace_text = (Path(temp_dir) / "runs" / "trace-data-url.jsonl").read_text(
                encoding="utf-8"
            )

        self.assertNotIn(data_url, trace_text)
        self.assertNotIn("B" * 500_000, trace_text)
        self.assertIn("[image:data_url len=", trace_text)
        self.assertEqual(redact_data_urls(data_url).count("data:image/"), 0)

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


class DataUrlLogRedactionTests(unittest.TestCase):
    """验证应用日志不会写入图片 Base64 原文。"""

    def tearDown(self) -> None:
        """恢复默认 loguru 状态，避免对后续测试泄漏 handler。"""

        logger.remove()

    def test_app_log_only_writes_data_url_placeholder(self) -> None:
        """500 KB 图片 data URL 应被折叠后才写入 app.log。"""

        data_url = "data:image/png;base64," + ("C" * 500_000)
        with tempfile.TemporaryDirectory() as temp_dir:
            configure_logging(temp_dir, console_level="ERROR")
            logger.info(
                "Agent 对话轮次开始 session_id={} task={}",
                "log-redaction-test",
                data_url,
            )
            logger.complete()
            log_text = (Path(temp_dir) / "app.log").read_text(encoding="utf-8")
            logger.remove()

        self.assertNotIn(data_url, log_text)
        self.assertNotIn("C" * 500_000, log_text)
        self.assertIn("[image:data_url len=", log_text)


if __name__ == "__main__":
    # 直接运行。
    unittest.main()

