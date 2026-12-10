"""网页爬虫工具插件。

该模块只负责把 Pydantic 参数、CrawlService 和 PageStore 串起来；具体 HTTP 逻辑
在 tools/crawler.py，具体数据库逻辑在 storage 包中，保持单一职责。
"""

# time 用于记录工具总耗时。
import time
# Any 用于结构化返回。
from typing import Any

# loguru 记录存储降级等运维信息。
from loguru import logger
# Pydantic 参数模型会自动生成工具 JSON Schema。
from pydantic import BaseModel, ConfigDict, Field, field_validator

# 工具上下文和装饰器来自 core。
from harness_agent.core.registry import ToolContext, tool
# 自定义异常用于把存储失败分类。
from harness_agent.core.exceptions import CrawlError, StorageError
# 复用规范化函数做输入阶段校验。
from harness_agent.utils.url_guard import normalize_url
# 工具统一返回结构。
from harness_agent.tools.base import ToolResult


class CrawlWebpageArgs(BaseModel):
    """网页爬虫工具的输入参数。"""

    # 禁止未知参数，模型多传字段会得到明确校验错误。
    model_config = ConfigDict(extra="forbid")

    # url 支持不带协议的短链接，服务层会补 https://。
    url: str = Field(
        min_length=3,
        max_length=2048,
        description="要抓取的网页 URL，例如 https://example.com/article",
    )
    # max_chars 允许单次任务限制正文长度，但全局配置仍会上限截断。
    max_chars: int = Field(
        default=12000,
        ge=1000,
        le=50000,
        description="返回给模型的最大正文字符数",
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        """在进入网络层前做协议、主机名和长度校验。"""

        # normalize_url 会拒绝 file、内嵌凭证等危险输入。
        return normalize_url(value)


def _format_for_model(page: Any, *, persisted: bool, limit_note: str = "") -> str:
    """把 CrawlPage 转换成适合模型阅读的纯文本。"""

    # 标题为空时使用“无标题”占位，避免输出混乱。
    title = page.title or "无标题"
    # 描述为空时省略。
    description = f"\n页面描述：{page.description}" if page.description else ""
    # 返回结构化标题、URL 和正文。
    return (
        f"{limit_note}"
        f"页面标题：{title}\n"
        f"最终URL：{page.final_url}\n"
        f"抓取时间：{page.fetched_at.isoformat()}\n"
        f"持久化状态：{'已保存' if persisted else '未保存'}"
        f"{description}\n\n"
        f"正文：\n{page.markdown}"
    )


@tool(
    name="crawl_webpage",
    description=(
        "抓取一个 HTTP/HTTPS 网页，自动跟随重定向、清洗导航和广告，"
        "并把正文转换为 Markdown。当用户要求阅读、总结或调研某个 URL 时调用。"
    ),
    timeout_seconds=75.0,
)
async def crawl_webpage(args: CrawlWebpageArgs, context: ToolContext) -> ToolResult:
    """执行网页抓取、可选持久化，并返回干净正文。"""

    # 从上下文读取由 bootstrap 注入的爬虫服务。
    crawler = context.services.get("crawler")
    # 缺少依赖属于装配错误，应立即暴露。
    if crawler is None:
        # 抛出工具错误，Agent 会把消息回传给模型。
        raise CrawlError("爬虫服务未注入，请检查 bootstrap 装配")
    # 从上下文读取存储实现。
    storage = context.services.get("storage")
    # 记录工具开始时间。
    started = time.monotonic()
    # 开始 tracing 事件。
    await context.tracer.emit(
        "tool.crawl.started",
        url=args.url,
        max_chars=args.max_chars,
    )
    # 执行实际抓取。
    server_limit = int(getattr(getattr(crawler, "config", None), "max_chars", args.max_chars))
    effective_max_chars = min(args.max_chars, server_limit)
    page = await crawler.crawl(args.url, max_chars=effective_max_chars)
    limit_note = ""
    if effective_max_chars < args.max_chars:
        limit_note = (
            f"注意：服务端正文上限为 {effective_max_chars} 字符，"
            "本次返回已按该上限截断。\n"
        )
    # 默认未持久化，存储成功后改为 True。
    persisted = False
    # 存储异常信息，写入结构化数据便于排查。
    storage_error: str | None = None
    # 只有装配了存储才尝试写入。
    if storage is not None:
        # 构造 PageRecord 所需的字段。
        try:
            # save_page 接收页面对象并返回是否成功。
            await storage.save_page(page)
            # 标记持久化成功。
            persisted = True
        except StorageError as exc:
            # 保存错误摘要。
            storage_error = str(exc)
            # 记录 warning，不立即中断正文返回。
            logger.warning("网页已抓取但写入存储失败: {}", exc)
            # 如果配置要求强一致，则把错误抛给 Agent。
            if context.services.get("storage_required", False):
                # 使用统一存储异常。
                raise
    # 计算工具耗时。
    elapsed_ms = int((time.monotonic() - started) * 1000)
    # 结构化字段既用于 Session，也用于 tracing 和数据库审计。
    structured: dict[str, Any] = {
        # 页面字段全部保留，便于 API 调用方消费。
        **page.model_dump(mode="json"),
        # 是否成功写库。
        "persisted": persisted,
        # 存储错误摘要。
        "storage_error": storage_error,
        # 工具总耗时。
        "tool_elapsed_ms": elapsed_ms,
        # 请求与最终生效的正文上限。
        "requested_max_chars": args.max_chars,
        "effective_max_chars": effective_max_chars,
    }
    # 记录完成事件。
    await context.tracer.emit(
        "tool.crawl.completed",
        url=page.final_url,
        status_code=page.status_code,
        content_chars=len(page.markdown),
        persisted=persisted,
        elapsed_ms=elapsed_ms,
    )
    # 返回给 Agent 的文本保持干净、可总结。
    return ToolResult(
        content=_format_for_model(page, persisted=persisted, limit_note=limit_note),
        structured_data=structured,
        is_error=False,
    )

