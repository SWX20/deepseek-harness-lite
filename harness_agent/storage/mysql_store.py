"""MySQL 网页持久化实现。

使用 mysql-connector-python 官方驱动和连接池。所有阻塞数据库操作通过
asyncio.to_thread 执行，不阻塞 Agent 和爬虫事件循环。
"""

# asyncio 把同步数据库操作移出事件循环。
import asyncio
# Any 用于连接池和行数据的灵活类型。
from typing import Any

# 导入基础模型和接口。
from harness_agent.storage.base import PageRecord, PageStore
# 配置错误和存储异常用于统一错误边界。
from harness_agent.core.exceptions import ConfigurationError, StorageError


# MySQL 建表语句与 schema.sql 保持一致。
MYSQL_SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    url VARCHAR(2048) NOT NULL,
    final_url VARCHAR(2048) NOT NULL,
    url_hash CHAR(64) NOT NULL,
    status_code SMALLINT UNSIGNED NOT NULL,
    title VARCHAR(512) NOT NULL DEFAULT '',
    description VARCHAR(2048) NOT NULL DEFAULT '',
    markdown LONGTEXT NOT NULL,
    content_hash CHAR(64) NOT NULL,
    fetched_at DATETIME(6) NOT NULL,
    user_agent VARCHAR(512) NOT NULL,
    elapsed_ms INT UNSIGNED NOT NULL,
    response_bytes INT UNSIGNED NOT NULL,
    truncated TINYINT(1) NOT NULL DEFAULT 0,
    created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
        ON UPDATE CURRENT_TIMESTAMP(6),
    PRIMARY KEY (id),
    UNIQUE KEY uk_pages_url_hash (url_hash),
    KEY idx_pages_fetched_at (fetched_at),
    KEY idx_pages_content_hash (content_hash)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""


class MySQLPageStore(PageStore):
    """MySQL 连接池版网页存储。"""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        pool_size: int = 8,
    ) -> None:
        """保存连接参数，但不在构造阶段建立网络连接。"""

        # 连接参数集中保存。
        self._config = {
            # 主机。
            "host": host,
            # 端口。
            "port": port,
            # 用户。
            "user": user,
            # 密码。
            "password": password,
            # 数据库名。
            "database": database,
            # utf8mb4 支持完整中文和 emoji。
            "charset": "utf8mb4",
            # 自动提交关闭，由代码显式提交。
            "autocommit": False,
            # 连接超时秒数。
            "connection_timeout": 10,
        }
        # 连接池大小。
        self._pool_size = pool_size
        # 连接池延迟创建。
        self._pool: Any = None

    async def initialize(self) -> None:
        """创建连接池并执行建表语句。"""

        # 阻塞操作进入线程。
        await asyncio.to_thread(self._initialize_sync)

    def _initialize_sync(self) -> None:
        """同步初始化连接池。"""

        # 延迟导入，使未使用 MySQL 的测试不需要安装驱动。
        try:
            # mysql.connector 是可选依赖。
            import mysql.connector
            # pooling 子模块提供连接池。
            from mysql.connector import pooling
        except ImportError as exc:
            # 给出准确安装命令。
            raise ConfigurationError(
                "使用 MySQL 存储需要安装 mysql-connector-python",
                details={"install": "pip install mysql-connector-python"},
            ) from exc
        # 创建连接池可能因凭证或网络失败。
        try:
            # pool_name 在同一进程内必须唯一。
            self._pool = pooling.MySQLConnectionPool(
                pool_name=f"harness_pool_{id(self)}",
                pool_size=self._pool_size,
                pool_reset_session=True,
                **self._config,
            )
            # 获取一个连接执行建表。
            connection = self._pool.get_connection()
            # 游标执行 DDL。
            cursor = connection.cursor()
            # 建表语句。
            cursor.execute(MYSQL_SCHEMA)
            # 提交 DDL。
            connection.commit()
            # 关闭游标和连接，连接归还池。
            cursor.close()
            # 归还连接。
            connection.close()
        except mysql.connector.Error as exc:
            # 统一转换成配置/存储异常。
            raise StorageError(
                f"MySQL 初始化失败: {exc}",
                details={
                    "host": self._config["host"],
                    "database": self._config["database"],
                },
            ) from exc

    async def save_page(self, page: Any) -> PageRecord:
        """异步保存网页到 MySQL。"""

        # 先转换为数据库记录。
        record = PageRecord.from_crawl_page(page)
        # 阻塞写库进入线程。
        await asyncio.to_thread(self._save_sync, record)
        # 返回记录。
        return record

    def _save_sync(self, record: PageRecord) -> None:
        """执行 MySQL UPSERT。"""

        # 未初始化时拒绝写入。
        if self._pool is None:
            # 提示调用 initialize。
            raise StorageError("MySQL 连接池尚未初始化")
        # 获取连接。
        connection = self._pool.get_connection()
        # 游标只在本函数内使用。
        cursor = None
        try:
            # 默认游标即可，本方法不读取结果行。
            cursor = connection.cursor()
            # 参数使用 %s 占位符。
            sql = """
            INSERT INTO pages (
                url, final_url, url_hash, status_code, title, description,
                markdown, content_hash, fetched_at, user_agent, elapsed_ms,
                response_bytes, truncated
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                url = VALUES(url),
                final_url = VALUES(final_url),
                status_code = VALUES(status_code),
                title = VALUES(title),
                description = VALUES(description),
                markdown = VALUES(markdown),
                content_hash = VALUES(content_hash),
                fetched_at = VALUES(fetched_at),
                user_agent = VALUES(user_agent),
                elapsed_ms = VALUES(elapsed_ms),
                response_bytes = VALUES(response_bytes),
                truncated = VALUES(truncated),
                updated_at = CURRENT_TIMESTAMP(6)
            """
            # fetched_at 去掉时区信息以匹配 MySQL DATETIME。
            fetched_at = record.fetched_at.replace(tzinfo=None)
            # 按 SQL 占位符顺序组织参数。
            params = (
                record.url,
                record.final_url,
                record.url_hash,
                record.status_code,
                record.title[:512],
                record.description[:2048],
                record.markdown,
                record.content_hash,
                fetched_at,
                record.user_agent[:512],
                record.elapsed_ms,
                record.response_bytes,
                int(record.truncated),
            )
            # 执行写入。
            cursor.execute(sql, params)
            # 显式提交事务。
            connection.commit()
        except Exception as exc:
            # 失败时回滚。
            connection.rollback()
            # 保留原始异常类型。
            raise StorageError(
                f"MySQL 写入失败: {exc}",
                details={"url": record.url, "url_hash": record.url_hash},
            ) from exc
        finally:
            # 关闭游标。
            if cursor is not None:
                # close 不抛错的场景下正常释放。
                cursor.close()
            # 归还连接。
            connection.close()

    async def close(self) -> None:
        """MySQL 连接池由驱动管理，当前接口无需显式关闭。"""

        # 将引用置空，后续再保存会得到明确的未初始化错误。
        self._pool = None

