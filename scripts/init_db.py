"""初始化 SQLite 或 MySQL 表结构。

运行：
    python scripts/init_db.py
"""

# asyncio 执行异步存储初始化。
import asyncio
# sys 和 Path 把项目根目录加入导入路径。
import sys
from pathlib import Path

# 当前脚本位于 scripts 目录，parent.parent 是项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 保证从任意工作目录执行脚本都能导入 harness_agent。
sys.path.insert(0, str(PROJECT_ROOT))

# 配置与存储工厂。
from harness_agent.config import load_settings
from harness_agent.core.tracing import configure_logging
from harness_agent.storage.factory import create_page_store


async def main() -> None:
    """初始化配置指定的存储后端。"""

    # 加载 .env。
    settings = load_settings()
    # 配置日志。
    configure_logging(settings.log_dir)
    # 创建存储。
    store = create_page_store(settings)
    try:
        # 建表并初始化连接。
        await store.initialize()
        # 打印结果。
        print(f"存储初始化成功: backend={settings.storage_backend}")
    finally:
        # 释放资源。
        await store.close()


if __name__ == "__main__":
    # 运行异步入口。
    asyncio.run(main())

