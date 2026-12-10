"""会话生命周期测试。"""

import asyncio
import unittest

from harness_agent.core.session import SessionManager


class SessionManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_evicts_oldest_session_when_capacity_is_full(self) -> None:
        """超过容量上限时淘汰最久未活跃的会话。"""

        manager = SessionManager(max_sessions=2, ttl_seconds=3600)
        first = await manager.create("first")
        second = await manager.create("second")
        third = await manager.create("third")

        self.assertIsNone(await manager.get(first.session_id))
        self.assertIsNotNone(await manager.get(second.session_id))
        self.assertIsNotNone(await manager.get(third.session_id))
        self.assertEqual(await manager.count(), 2)

    async def test_purges_idle_sessions_after_ttl(self) -> None:
        """空闲超过 TTL 的会话会在下次访问时被回收。"""

        manager = SessionManager(max_sessions=10, ttl_seconds=0.01)
        session = await manager.create("idle")

        await asyncio.sleep(0.02)

        self.assertIsNone(await manager.get(session.session_id))
        self.assertEqual(await manager.count(), 0)

    async def test_rejects_invalid_lifecycle_settings(self) -> None:
        """容量和 TTL 必须为正数。"""

        with self.assertRaises(ValueError):
            SessionManager(max_sessions=0)
        with self.assertRaises(ValueError):
            SessionManager(ttl_seconds=0)


if __name__ == "__main__":
    unittest.main()
