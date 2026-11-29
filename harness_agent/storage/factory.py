"""存储后端工厂。"""

# Settings 提供已经校验过的数据库参数。
from harness_agent.config import Settings
# 存储接口用于类型标注。
from harness_agent.storage.base import PageStore
# MySQL 实现按需导入，避免 SQLite 用户必须安装驱动。
from harness_agent.storage.mysql_store import MySQLPageStore
# SQLite 使用标准库。
from harness_agent.storage.sqlite_store import SQLitePageStore


def create_page_store(settings: Settings) -> PageStore:
    """根据配置创建并初始化存储实现。"""

    # MySQL 分支。
    if settings.storage_backend == "mysql":
        # 构造 MySQL 存储。
        store: PageStore = MySQLPageStore(
            # 主机。
            host=settings.mysql_host,
            # 端口。
            port=settings.mysql_port,
            # 用户。
            user=settings.mysql_user,
            # 密码。
            password=settings.mysql_password,
            # 数据库名。
            database=settings.mysql_database,
            # 连接池大小。
            pool_size=settings.mysql_pool_size,
        )
    else:
        # 默认使用 SQLite 进行本地演示。
        store = SQLitePageStore(settings.sqlite_path)
    # 返回尚未初始化的对象，由 bootstrap 统一 await initialize。
    return store

