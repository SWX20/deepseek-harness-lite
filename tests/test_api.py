"""FastAPI 入口测试。

FastAPI 与 httpx 是可选依赖，未安装时跳过，不影响核心测试。
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from fastapi.testclient import TestClient

    from harness_agent.entry.api import create_app

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

from harness_agent.config import Settings
from harness_agent.core.agent import Agent
from harness_agent.core.schemas import AgentRunResult


@unittest.skipUnless(FASTAPI_AVAILABLE, "需要安装 fastapi 与 httpx")
class ApiTests(unittest.TestCase):
    def _settings(self, temp_dir: str) -> Settings:
        return Settings(
            llm_provider="mock",
            websearch_backends="bing",
            storage_backend="sqlite",
            sqlite_path=Path(temp_dir) / "api.db",
            log_dir=Path(temp_dir) / "logs",
            api_auth_token="test-token",
            api_max_concurrent_tasks=1,
            api_max_queued_tasks=0,
        )

    def test_tasks_require_token_and_sessions_expose_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app = create_app(self._settings(temp_dir))
            with TestClient(app) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(
                    client.post("/tasks", json={"task": "你好"}).status_code,
                    401,
                )
                self.assertEqual(
                    client.post(
                        "/tasks",
                        json={"task": "你好"},
                        headers={"Authorization": "Bearer wrong"},
                    ).status_code,
                    401,
                )

                response = client.post(
                    "/tasks",
                    json={"task": "你好"},
                    headers={"Authorization": "Bearer test-token"},
                )
                self.assertEqual(response.status_code, 200)
                payload = response.json()
                self.assertTrue(payload["success"])
                session_id = payload["session_id"]

                summary = client.get(
                    f"/sessions/{session_id}",
                    headers={"X-API-Key": "test-token"},
                )
                self.assertEqual(summary.status_code, 200)
                self.assertNotIn("messages", summary.json())

                full = client.get(
                    f"/sessions/{session_id}",
                    params={"include_content": "true"},
                    headers={"Authorization": "Bearer test-token"},
                )
                self.assertEqual(full.status_code, 200)
                self.assertIn("messages", full.json())

    def test_demo_page_sample_and_streaming_events(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app = create_app(self._settings(temp_dir))
            with TestClient(app) as client:
                root = client.get("/", follow_redirects=False)
                self.assertEqual(root.status_code, 307)
                self.assertEqual(root.headers["location"], "/demo")

                page = client.get("/demo")
                self.assertEqual(page.status_code, 200)
                self.assertIn("Research task", page.text)

                sample = client.get("/demo/sample")
                self.assertEqual(sample.status_code, 200)
                self.assertIn("边缘 AI 推理平台选型", sample.text)

                unauthorized = client.post(
                    "/demo/tasks/stream",
                    json={"task": "你好"},
                )
                self.assertEqual(unauthorized.status_code, 401)

                events = []
                with client.stream(
                    "POST",
                    "/demo/tasks/stream",
                    json={"task": "你好"},
                    headers={"Authorization": "Bearer test-token"},
                ) as response:
                    self.assertEqual(response.status_code, 200)
                    events = [
                        json.loads(line)
                        for line in response.iter_lines()
                        if line.strip()
                    ]

                event_types = [event["type"] for event in events]
                self.assertIn("accepted", event_types)
                self.assertIn("started", event_types)
                self.assertIn("model", event_types)
                self.assertIn("result", event_types)
                result_event = next(
                    event for event in events if event["type"] == "result"
                )
                self.assertTrue(result_event["result"]["success"])

    def test_demo_sample_flag_injects_server_side_url(self) -> None:
        captured: dict[str, str] = {}

        async def fake_run(
            self,
            task,
            *,
            on_text=None,
            on_event=None,
        ):
            captured["task"] = task
            return AgentRunResult(
                task=task,
                session_id="sample-task",
                success=True,
                answer="样例完成",
                iterations=1,
                tool_call_count=0,
                elapsed_ms=1,
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            app = create_app(self._settings(temp_dir))
            with patch.object(Agent, "run", fake_run):
                with TestClient(app) as client:
                    with client.stream(
                        "POST",
                        "/demo/tasks/stream",
                        json={"task": "提炼样例", "use_sample": True},
                        headers={"Authorization": "Bearer test-token"},
                    ) as response:
                        self.assertEqual(response.status_code, 200)
                        events = [
                            json.loads(line)
                            for line in response.iter_lines()
                            if line.strip()
                        ]

        self.assertTrue(captured["task"].startswith("请读取 http://127.0.0.1:8080/demo/sample。"))
        self.assertIn("提炼样例", captured["task"])
        self.assertEqual(events[-1]["type"], "result")
        self.assertTrue(events[-1]["result"]["success"])

if __name__ == "__main__":
    unittest.main()
