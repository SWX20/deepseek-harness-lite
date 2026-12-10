"""FastAPI 入口测试。

FastAPI 与 httpx 是可选依赖，未安装时跳过，不影响核心测试。
"""

import tempfile
import unittest
from pathlib import Path

try:
    from fastapi.testclient import TestClient

    from harness_agent.entry.api import create_app

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

from harness_agent.config import Settings


@unittest.skipUnless(FASTAPI_AVAILABLE, "需要安装 fastapi 与 httpx")
class ApiTests(unittest.TestCase):
    def _settings(self, temp_dir: str) -> Settings:
        return Settings(
            llm_provider="mock",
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

if __name__ == "__main__":
    unittest.main()
