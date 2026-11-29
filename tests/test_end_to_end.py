"""端到端测试：调研任务 -> 工具调用 -> 抓取 -> 存储 -> 最终答案。"""

# tempfile 隔离日志和数据库。
import tempfile
# unittest 标准库。
import unittest
# Path 构造路径。
from pathlib import Path

# Mock 模型。
from harness_agent.adapters.mock import MockModelAdapter
# Agent 配置。
from harness_agent.core.agent import Agent, AgentConfig
# 工具注册中心。
from harness_agent.core.registry import ToolRegistry
# 会话管理。
from harness_agent.core.session import SessionManager
# tracing。
from harness_agent.core.tracing import TraceRecorder
# SQLite 存储。
from harness_agent.storage.sqlite_store import SQLitePageStore
# 爬虫。
from harness_agent.tools.crawler import CrawlService, CrawlerConfig
# 本地测试服务。
from tests.helpers import LocalTestServer


class EndToEndTests(unittest.IsolatedAsyncioTestCase):
    """验证无 API Key 时也能完整运行 Agent。"""

    async def asyncSetUp(self) -> None:
        """启动目标网页服务。"""

        # 创建并启动。
        self.server = LocalTestServer()
        # 等待端口分配。
        await self.server.start()

    async def asyncTearDown(self) -> None:
        """关闭目标网页服务。"""

        # 清理。
        await self.server.stop()

    async def test_research_task_calls_crawler_and_persists(self) -> None:
        """用户给出 URL 时，Agent 自动抓取、落库并返回摘要。"""

        # 临时目录保存 trace 和 SQLite。
        with tempfile.TemporaryDirectory() as temp_dir:
            # 自动发现爬虫工具。
            registry = ToolRegistry()
            # 必须发现成功。
            self.assertIn("crawl_webpage", registry.discover("harness_agent.tools"))
            # 创建允许测试私网的爬虫。
            crawler = CrawlService(
                CrawlerConfig(
                    timeout_seconds=3,
                    max_retries=1,
                    host_interval_seconds=0,
                    allow_private_network=True,
                    retry_base_delay_seconds=0.01,
                )
            )
            # 创建 SQLite 存储。
            storage = SQLitePageStore(Path(temp_dir) / "e2e.db")
            # 初始化。
            await storage.initialize()
            # 创建 Agent。
            agent = Agent(
                adapter=MockModelAdapter(),
                registry=registry,
                sessions=SessionManager(),
                trace_factory=lambda session_id: TraceRecorder(temp_dir, session_id),
                config=AgentConfig(max_steps=3, timeout_seconds=10),
                services={
                    "crawler": crawler,
                    "storage": storage,
                    "storage_required": True,
                },
            )
            try:
                # 任务中包含本地 URL，Mock 模型会触发 crawl_webpage。
                task = f"帮我抓取 {self.server.url('/redirect')} 并总结内容"
                # 执行任务。
                result = await agent.run(task)
                # 任务必须成功。
                self.assertTrue(result.success)
                # 自动调用了一次工具。
                self.assertEqual(result.tool_call_count, 1)
                # 摘要包含正文。
                self.assertIn("Agent 工程实践", result.answer)
                # tracing 包含爬虫内部事件。
                trace_path = Path(temp_dir) / "runs" / f"{result.session_id}.jsonl"
                # 文件存在。
                self.assertTrue(trace_path.exists())
                # 读取 trace。
                trace_text = trace_path.read_text(encoding="utf-8")
                # 爬虫开始和完成事件都存在。
                self.assertIn("tool.crawl.started", trace_text)
                # 完成事件存在。
                self.assertIn("tool.crawl.completed", trace_text)
                # 工具结构化数据中包含 persisted=true。
                self.assertIn('"persisted": true', trace_text)
                # 查询数据库，确认落库。
                session = await agent.sessions.get(result.session_id)
                # 会话存在。
                self.assertIsNotNone(session)
                # 工具轨迹存在。
                self.assertEqual(len(session.tool_history), 1)
                # 取出结构化数据中的最终 URL。
                stored_url = session.tool_history[0].structured_data["final_url"]
                # 计算 URL 指纹。
                import hashlib

                # 指纹算法与 CrawlPage 一致。
                url_hash = hashlib.sha256(stored_url.encode("utf-8")).hexdigest()
                # 从数据库读取。
                record = await storage.get_by_url_hash(url_hash)
                # 必须找到记录。
                self.assertIsNotNone(record)
                # 标题正确。
                self.assertEqual(record.title, "测试文章标题")
            finally:
                # 释放全部资源。
                await crawler.close()
                # 关闭数据库。
                await storage.close()

    async def test_mock_recognizes_example_short_url(self) -> None:
        """用户示例中的无协议短链接可以被 Mock 模型识别并转成工具参数。"""

        # 创建 mock。
        adapter = MockModelAdapter()
        # 构造请求。
        from harness_agent.core.schemas import ChatMessage, ModelRequest

        # 示例任务与需求文档保持一致。
        response = await adapter.complete(
            ModelRequest(
                messages=[
                    ChatMessage(
                        role="user",
                        content="帮我抓取 shturl.cc/ogLMN 并总结内容",
                    )
                ]
            )
        )
        # 必须请求爬虫。
        self.assertEqual(response.tool_calls[0].name, "crawl_webpage")
        # URL 参数保持短链接原文，网络层会补协议。
        self.assertEqual(response.tool_calls[0].arguments["url"], "shturl.cc/ogLMN")


if __name__ == "__main__":
    # 直接运行。
    unittest.main()

