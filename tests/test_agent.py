"""Agent 主循环测试。"""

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
from harness_agent.core.agent import Agent, AgentConfig
from harness_agent.core.registry import ToolContext, ToolRegistry
# 响应模型。
from harness_agent.core.schemas import ModelResponse, ToolCall, ToolResult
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

    async def test_agent_stops_at_max_steps(self) -> None:
        """模型持续请求工具时触发最大步数保护。"""

        # 空工具注册中心。
        registry = ToolRegistry()

        @registry.tool(name="noop")
        async def noop(args: AddArgs, context: ToolContext) -> ToolResult:
            """无操作工具。"""

            # 返回固定文本。
            return ToolResult(content="ok")

        # 两条都请求工具，永远不输出答案。
        responses = [
            ModelResponse(
                tool_calls=[
                    ToolCall(id=f"call-{index}", name="noop", arguments={"a": 1, "b": 2})
                ],
                finish_reason="tool_calls",
            )
            for index in range(2)
        ]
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
            # 返回失败。
            self.assertFalse(result.success)
            # 错误码正确。
            self.assertEqual(result.error["error_code"], "AGENT_MAX_STEPS")
            # 恰好两轮。
            self.assertEqual(result.iterations, 2)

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


if __name__ == "__main__":
    # 直接运行。
    unittest.main()

