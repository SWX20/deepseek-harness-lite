"""SQLite 网页存储实现。

SQLite 用于本地演示和自动化测试，不需要安装 MySQL 服务。接口与 MySQL 实现完全
一致，切换时只需修改 STORAGE_BACKEND。
"""

# asyncio 把同步 sqlite3 操作放入线程，避免阻塞事件循环。
import asyncio
# sqlite3 是 Python 标准库，无需额外依赖。
import sqlite3
# threading 锁保护同一个连接上的并发写。
import threading
# Path 用于创建数据库目录。
from pathlib import Path
# Any 与 PageStore 接口保持一致。
from typing import Any

# 存储异常提供统一错误边界。
from harness_agent.core.exceptions import StorageError
# 基类和记录模型。
from harness_agent.storage.base import PageRecord, PageStore


# 建表 SQL 与 MySQL 字段语义保持一致，类型按 SQLite 语法调整。
SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL,
    final_url TEXT NOT NULL,
    url_hash TEXT NOT NULL UNIQUE,
    status_code INTEGER NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    markdown TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    user_agent TEXT NOT NULL,
    elapsed_ms INTEGER NOT NULL,
    response_bytes INTEGER NOT NULL,
    truncated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


class SQLitePageStore(PageStore):
    """基于 SQLite 的轻量持久化实现。"""

    def __init__(self, database_path: str | Path) -> None:
        """保存数据库路径。"""

        # Path 兼容字符串和 Path 输入。
        self._path = Path(database_path)
        # 连接在 initialize 中创建。
        self._connection: sqlite3.Connection | None = None
        # 多协程通过 to_thread 访问同一连接时用普通线程锁串行化。
        self._write_lock = threading.Lock()

    async def initialize(self) -> None:
        """创建父目录、连接和表。"""

        # 数据库目录不存在时创建。
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # sqlite3 操作放到线程，保持主事件循环非阻塞。
        await asyncio.to_thread(self._initialize_sync)

    def _initialize_sync(self) -> None:
        """同步初始化逻辑。"""

        try:
            # check_same_thread=False 允许不同线程复用连接，外部锁保证串行写。
            connection = sqlite3.connect(self._path, check_same_thread=False)
            # WAL 模式提升读写并发并降低写锁阻塞。
            connection.execute("PRAGMA journal_mode=WAL;")
            # 外键约束默认关闭，这里显式开启以备未来新增关系表。
            connection.execute("PRAGMA foreign_keys=ON;")
            # 执行建表语句。
            connection.executescript(SQLITE_SCHEMA)
            # 提交 DDL。
            connection.commit()
            # 保存连接。
            self._connection = connection
        except sqlite3.Error as exc:
            # 统一转换成 StorageError。
            raise StorageError(
                f"SQLite 初始化失败: {exc}",
                details={"path": str(self._path)},
            ) from exc

    async def save_page(self, page: Any) -> PageRecord:
        """异步保存网页记录。"""

        # 接口预处理必须在调用线程完成，避免跨线程传递可变对象。
        record = PageRecord.from_crawl_page(page)
        # 数据库写入放到线程池。
        await asyncio.to_thread(self._save_sync, record)
        # 返回规范化记录。
        return record

    def _save_sync(self, record: PageRecord) -> None:
        """执行 SQLite UPSERT。"""

        # 未初始化属于装配错误。
        if self._connection is None:
            # 提示先调用 initialize。
            raise StorageError("SQLite 尚未初始化")
        # 参数化 SQL，避免正文中的单引号造成注入或语法错误。
        sql = """
        INSERT INTO pages (
            url, final_url, url_hash, status_code, title, description, markdown,
            content_hash, fetched_at, user_agent, elapsed_ms, response_bytes,
            truncated, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(url_hash) DO UPDATE SET
            url = excluded.url,
            final_url = excluded.final_url,
            status_code = excluded.status_code,
            title = excluded.title,
            description = excluded.description,
            markdown = excluded.markdown,
            content_hash = excluded.content_hash,
            fetched_at = excluded.fetched_at,
            user_agent = excluded.user_agent,
            elapsed_ms = excluded.elapsed_ms,
            response_bytes = excluded.response_bytes,
            truncated = excluded.truncated,
            updated_at = CURRENT_TIMESTAMP
        """
        # 参数顺序必须与 SQL 占位符完全一致。
        params = (
            record.url,
            record.final_url,
            record.url_hash,
            record.status_code,
            record.title,
            record.description,
            record.markdown,
            record.content_hash,
            record.fetched_at.isoformat(),
            record.user_agent,
            record.elapsed_ms,
            record.response_bytes,
            int(record.truncated),
        )
        # Python sqlite3 连接不是线程安全的写入对象，需要串行化。
        with self._write_lock:
            try:
                # 执行 UPSERT。
                self._connection.execute(sql, params)
                # 提交事务。
                self._connection.commit()
            except sqlite3.Error as exc:
                # 回滚失败事务，避免连接停在半事务状态。
                self._connection.rollback()
                # 统一抛出存储异常。
                raise StorageError(
                    f"SQLite 写入失败: {exc}",
                    details={"url": record.url, "url_hash": record.url_hash},
                ) from exc

    async def get_by_url_hash(self, url_hash: str) -> PageRecord | None:
        """按 URL 指纹查询记录，供测试和后续增量抓取使用。"""

        # 查询同样放入线程。
        row = await asyncio.to_thread(self._get_sync, url_hash)
        # 没有记录返回 None。
        if row is None:
            # 明确返回空值。
            return None
        # 把行字典转换回 PageRecord；fetched_at 从字符串恢复 datetime。
        from datetime import datetime

        # SQLite 中时间保存为 ISO 字符串。
        row["fetched_at"] = datetime.fromisoformat(row["fetched_at"])
        # truncated 保存为 0/1，需要转 bool。
        row["truncated"] = bool(row["truncated"])
        # 返回校验后的记录。
        return PageRecord.model_validate(row)

    def _get_sync(self, url_hash: str) -> dict[str, Any] | None:
        """同步按指纹查询。"""

        # 防御未初始化。
        if self._connection is None:
            # 抛出统一错误。
            raise StorageError("SQLite 尚未初始化")
        # 行工厂把结果映射为字典。
        self._connection.row_factory = sqlite3.Row
        # 模式匹配只取应用层字段，id 和审计时间不进 PageRecord。
        cursor = self._connection.execute(
            """
            SELECT url, final_url, url_hash, status_code, title, description,
                   markdown, content_hash, fetched_at, user_agent, elapsed_ms,
                   response_bytes, truncated
            FROM pages
            WHERE url_hash = ?
            """,
            (url_hash,),
        )
        # 取一行。
        row = cursor.fetchone()
        # 无结果返回 None。
        if row is None:
            # 空值。
            return None
        # 转换 dict。
        return dict(row)

    async def close(self) -> None:
        """关闭数据库连接。"""

        # 关闭操作也放线程，避免与正在进行的写操作竞争。
        if self._connection is not None:
            # 调用方可能重复 close，因此要捕获关闭异常。
            try:
                # 关闭连接。
                await asyncio.to_thread(self._connection.close)
            finally:
                # 清空引用，重复 close 会变成空操作。
                self._connection = None

