"""SQLite 持久化测试。"""

# tempfile 创建临时数据库。
import tempfile
# unittest 标准库。
import unittest
# datetime 构造抓取时间。
from datetime import datetime, timezone
# Path 构造临时路径。
from pathlib import Path

# 爬虫页面模型。
from harness_agent.tools.crawler import CrawlPage
# HTML 提取结果。
from harness_agent.utils.html_extract import ExtractedContent
# SQLite 存储。
from harness_agent.storage.sqlite_store import SQLitePageStore


def make_page(title: str) -> CrawlPage:
    """构造用于存储测试的页面。"""

    # 创建提取结果。
    extracted = ExtractedContent(
        title=title,
        description="测试",
        markdown="# 正文\n\n这是正文内容。",
        raw_text_length=20,
    )
    # 从提取结果构造 CrawlPage。
    return CrawlPage.from_extracted(
        requested_url="https://example.com/article",
        final_url="https://example.com/article",
        status_code=200,
        extracted=extracted,
        fetched_at=datetime.now(timezone.utc),
        elapsed_ms=123,
        user_agent="test-agent",
        response_bytes=1024,
    )


class StorageTests(unittest.IsolatedAsyncioTestCase):
    """验证 SQLite UPSERT 和读取。"""

    async def test_save_and_upsert_page(self) -> None:
        """同一 URL 第二次保存会更新记录。"""

        # 临时目录自动清理。
        with tempfile.TemporaryDirectory() as temp_dir:
            # 创建存储。
            store = SQLitePageStore(Path(temp_dir) / "test.db")
            # 初始化。
            await store.initialize()
            try:
                # 第一次保存。
                first = await store.save_page(make_page("标题一"))
                # 能按 URL 指纹读回。
                loaded = await store.get_by_url_hash(first.url_hash)
                # 记录存在。
                self.assertIsNotNone(loaded)
                # 标题正确。
                self.assertEqual(loaded.title, "标题一")
                # 第二次保存同一 final_url，触发 UPSERT。
                second = await store.save_page(make_page("标题二"))
                # 指纹保持一致。
                self.assertEqual(first.url_hash, second.url_hash)
                # 重新读取。
                updated = await store.get_by_url_hash(first.url_hash)
                # 标题已更新。
                self.assertEqual(updated.title, "标题二")
            finally:
                # 关闭数据库。
                await store.close()


if __name__ == "__main__":
    # 直接运行。
    unittest.main()

