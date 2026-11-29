"""网页持久化抽象与通用记录模型。"""

# ABC 强制子类实现统一接口。
from abc import ABC, abstractmethod
# datetime 用于类型校验。
from datetime import datetime
# Any 允许接收工具层页面对象而不产生循环依赖。
from typing import Any

# Pydantic 保证写库前字段完整、类型正确。
from pydantic import BaseModel, ConfigDict, Field


class PageRecord(BaseModel):
    """数据库 pages 表的应用层记录。"""

    # 禁止未知字段，避免 schema 漂移时悄悄丢数据。
    model_config = ConfigDict(extra="forbid")

    # 请求 URL。
    url: str
    # 重定向后的最终 URL。
    final_url: str
    # URL 的 SHA-256 唯一指纹。
    url_hash: str = Field(min_length=64, max_length=64)
    # HTTP 状态码。
    status_code: int
    # 页面标题。
    title: str = ""
    # 页面描述。
    description: str = ""
    # Markdown 正文。
    markdown: str
    # 内容指纹。
    content_hash: str = Field(min_length=64, max_length=64)
    # 抓取时间。
    fetched_at: datetime
    # 请求 UA。
    user_agent: str
    # 抓取耗时。
    elapsed_ms: int = Field(ge=0)
    # 响应字节数。
    response_bytes: int = Field(ge=0)
    # 正文是否截断。
    truncated: bool = False

    @classmethod
    def from_crawl_page(cls, page: Any) -> "PageRecord":
        """从 CrawlPage 对象构造记录。

        使用 model_dump 而不是逐字段 getattr，字段契约由 CrawlPage 保证。
        """

        # Pydantic 的 mode=python 保留 datetime 对象，供数据库驱动接收。
        data = page.model_dump(mode="python")
        # 数据库字段名 requested_url 映射为更简洁的 url。
        return cls(
            # 请求 URL。
            url=data["requested_url"],
            # 最终 URL。
            final_url=data["final_url"],
            # URL 指纹。
            url_hash=data["url_hash"],
            # HTTP 状态码。
            status_code=data["status_code"],
            # 标题。
            title=data.get("title", ""),
            # 描述。
            description=data.get("description", ""),
            # 正文。
            markdown=data["markdown"],
            # 内容指纹。
            content_hash=data["content_hash"],
            # 抓取时间。
            fetched_at=data["fetched_at"],
            # 用户代理。
            user_agent=data["user_agent"],
            # 耗时。
            elapsed_ms=data["elapsed_ms"],
            # 响应大小。
            response_bytes=data["response_bytes"],
            # 截断状态。
            truncated=data.get("truncated", False),
        )


class PageStore(ABC):
    """网页存储接口。"""

    @abstractmethod
    async def initialize(self) -> None:
        """创建连接池和表结构。"""

        # 子类必须实现初始化。
        raise NotImplementedError

    @abstractmethod
    async def save_page(self, page: Any) -> PageRecord:
        """保存或更新一个网页，并返回规范化记录。"""

        # 子类必须实现 upsert。
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        """释放数据库资源。"""

        # 子类必须实现关闭逻辑。
        raise NotImplementedError

