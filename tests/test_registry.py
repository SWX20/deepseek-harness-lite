"""工具注册中心测试。"""

# unittest 标准库。
import unittest

# Pydantic 参数模型。
from pydantic import BaseModel, Field

# 异常与注册中心。
from harness_agent.core.exceptions import ToolValidationError
from harness_agent.core.registry import ToolContext, ToolRegistry
# 工具结果。
from harness_agent.core.schemas import ToolResult


class EchoArgs(BaseModel):
    """测试工具参数。"""

    # 文本必须非空。
    text: str = Field(min_length=1)


class NoopTracer:
    """测试用 tracing 对象。"""

    async def emit(self, event: str, **payload):
        """忽略事件。"""

        # 返回 None。
        return None


class RegistryTests(unittest.IsolatedAsyncioTestCase):
    """验证装饰器注册、Schema 生成和参数校验。"""

    async def test_decorator_register_and_execute(self) -> None:
        """装饰器注册的工具可以被自动发现并按 schema 执行。"""

        # 创建独立注册中心。
        registry = ToolRegistry()

        @registry.tool(name="echo", description="回显文本")
        async def echo(args: EchoArgs, context: ToolContext) -> ToolResult:
            """返回输入文本。"""

            # 结果内容和结构化字段一致。
            return ToolResult(content=args.text, structured_data={"text": args.text})

        # 工具列表包含 echo。
        self.assertEqual([spec.name for spec in registry.list_specs()], ["echo"])
        # JSON Schema 自动带上 required。
        self.assertEqual(registry.list_specs()[0].parameters["required"], ["text"])
        # 执行工具。
        result = await registry.execute(
            "echo",
            {"text": "你好"},
            ToolContext(session_id="test", tracer=NoopTracer()),
        )
        # 返回类型和内容正确。
        self.assertIsInstance(result, ToolResult)
        # 文本一致。
        self.assertEqual(result.content, "你好")

    async def test_invalid_arguments_raise_validation_error(self) -> None:
        """空文本无法通过 Pydantic 校验。"""

        # 创建注册中心。
        registry = ToolRegistry()

        @registry.tool(name="echo")
        async def echo(args: EchoArgs, context: ToolContext) -> ToolResult:
            """返回输入。"""

            # 简单结果。
            return ToolResult(content=args.text)

        # 空字符串应触发 ToolValidationError。
        with self.assertRaises(ToolValidationError):
            # 执行非法参数。
            await registry.execute(
                "echo",
                {"text": ""},
                ToolContext(session_id="test", tracer=NoopTracer()),
            )

    def test_auto_discovery_finds_crawler(self) -> None:
        """自动发现能找到内置爬虫工具。"""

        # 新注册中心。
        registry = ToolRegistry()
        # 执行发现。
        discovered = registry.discover("harness_agent.tools")
        # 爬虫工具必须存在。
        self.assertIn("crawl_webpage", discovered)


if __name__ == "__main__":
    # 直接运行。
    unittest.main()

