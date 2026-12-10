"""直接抓取指定网页的 Agent 工具。"""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from harness_agent.core.exceptions import WebFetchError
from harness_agent.core.registry import ToolContext, tool
from harness_agent.core.schemas import ToolResult
from harness_agent.utils.url_guard import normalize_url


class WebFetchArgs(BaseModel):
    """web_fetch 工具参数。"""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(
        min_length=3,
        max_length=2048,
        description="要读取的 HTTP/HTTPS 网页地址",
    )
    max_chars: int = Field(
        default=10000,
        ge=500,
        le=30000,
        description="返回正文的最大字符数，实际结果受服务端 CRAWLER_MAX_CHARS 上限约束",
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        return normalize_url(value)


@tool(
    name="web_fetch",
    description=(
        "读取指定的 HTTP/HTTPS 网页并返回清洗后的正文。"
        "用户提供 URL 时可直接调用；网页搜索后也应读取最相关的一条搜索结果。"
    ),
    timeout_seconds=35.0,
)
async def web_fetch(args: WebFetchArgs, context: ToolContext) -> ToolResult:
    """通过受 URL 安全策略保护的共享 crawler 读取网页，不写入页面存储。"""

    crawler = context.services.get("crawler")
    if crawler is None:
        raise WebFetchError("网页抓取服务未注入，请检查 Runtime 装配")

    server_limit = int(getattr(getattr(crawler, "config", None), "max_chars", args.max_chars))
    effective_max_chars = min(args.max_chars, server_limit)
    page = await crawler.crawl(args.url, max_chars=effective_max_chars)
    limit_note = ""
    if effective_max_chars < args.max_chars:
        limit_note = (
            f"注意：服务端正文上限为 {effective_max_chars} 字符，"
            "本次返回已按该上限截断。\n"
        )
    content = (
        f"{limit_note}"
        f"页面标题：{page.title or '无标题'}\n"
        f"来源：{page.final_url}\n"
        f"HTTP 状态：{page.status_code}\n\n"
        f"{page.markdown}"
    )
    return ToolResult(
        content=content,
        structured_data={
            "requested_url": page.requested_url,
            "final_url": page.final_url,
            "status_code": page.status_code,
            "title": page.title,
            "markdown": page.markdown,
            "truncated": page.truncated,
            "cached": page.cached,
            "elapsed_ms": page.elapsed_ms,
            "requested_max_chars": args.max_chars,
            "effective_max_chars": effective_max_chars,
        },
    )
