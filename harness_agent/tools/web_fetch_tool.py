"""直接抓取指定网页的 Agent 工具。"""

import asyncio
import inspect
from urllib.parse import urlsplit

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator

from harness_agent.core.exceptions import (
    CrawlAntiBotError,
    CrawlBlockedURLError,
    CrawlError,
    CrawlForbiddenError,
    CrawlNotFoundError,
    CrawlUnsupportedContentError,
    WebFetchError,
)
from harness_agent.core.registry import ToolContext, tool
from harness_agent.core.schemas import ToolResult
from harness_agent.utils.url_guard import normalize_url

_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")


def _looks_like_image_url(url: str) -> bool:
    """根据 URL 路径后缀判断是否指向图片资源。"""

    return urlsplit(url).path.lower().endswith(_IMAGE_EXTENSIONS)


def _is_image_attachment(url: str, runner_attachments: set[str]) -> bool:
    """判断 URL 是否为当前任务已内联视觉输入的图片附件。"""

    return url in runner_attachments and _looks_like_image_url(url)


def _image_attachment_result(url: str) -> ToolResult:
    """返回图片附件无需网页抓取的提示。"""

    return ToolResult(
        content=(
            "该链接是图片附件，图像内容已直接包含在用户消息的视觉输入中，"
            "请直接观察图像作答，无需调用网页抓取工具。"
        ),
        structured_data={
            "requested_url": url,
            "is_image_attachment": True,
        },
        is_error=True,
    )


def _append_image_list(content: str, images: list[dict[str, object]] | None) -> str:
    """在正文末尾附加模型可继续 inspect_image 的关键图片列表。"""

    if not images:
        return content
    lines = ["\n\n页面关键图片："]
    for index, image in enumerate(images[:8], start=1):
        if not isinstance(image, dict):
            continue
        url = str(image.get("url") or "")
        if not url:
            continue
        title = str(image.get("alt") or "").strip() or "图片"
        lines.append(f"{index}. [{title}]({url})")
    return content + "\n".join(lines)


class WebFetchArgs(BaseModel):
    """web_fetch 工具参数。"""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(
        min_length=3,
        max_length=2048,
        description="要读取的 HTTP/HTTPS 网页地址",
    )
    max_chars: int = Field(
        default=6000,
        ge=500,
        le=30000,
        description="返回正文的最大字符数，实际结果受服务端 CRAWLER_MAX_CHARS 上限约束",
    )
    focus: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "可选：长网页、财报、公告或 PDF 中要重点定位的关键词（空格分隔），"
            "提供时优先抽取匹配段落与表格上下文"
        ),
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        return normalize_url(value)


@tool(
    name="web_fetch",
    description=(
        "读取指定的 HTTP/HTTPS 网页或公开文档并返回清洗后的正文。"
        "用户提供 URL 时可直接调用；读取长篇公告、财报或 PDF 时建议传 focus 关键词精准定位。"
    ),
    timeout_seconds=45.0,
)
async def web_fetch(args: WebFetchArgs, context: ToolContext) -> ToolResult:
    """通过受 URL 安全策略保护的共享 crawler 读取网页，并在直连受限时尝试提取回退。"""

    crawler = context.services.get("crawler")
    if crawler is None:
        raise WebFetchError("网页抓取服务未注入，请检查 Runtime 装配")

    runner_attachments = set(context.services.get("runner_attachment_urls") or ())
    if _is_image_attachment(args.url, runner_attachments):
        return _image_attachment_result(args.url)

    server_limit = int(getattr(getattr(crawler, "config", None), "max_chars", args.max_chars))
    effective_max_chars = min(args.max_chars, server_limit)
    limit_note = ""
    if effective_max_chars < args.max_chars:
        limit_note = (
            f"注意：服务端正文上限为 {effective_max_chars} 字符，"
            "本次返回已按该上限截断。\n"
        )

    url_extractor = context.services.get("url_extractor")
    can_fallback = args.url not in runner_attachments and url_extractor is not None
    direct_timeout = min(
        12.0,
        float(getattr(getattr(crawler, "config", None), "timeout_seconds", 12.0)),
    )
    focus_text = (args.focus or "").strip() or None
    crawl_params = inspect.signature(crawler.crawl).parameters

    try:
        crawl_kwargs: dict[str, object] = {"max_chars": effective_max_chars}
        if focus_text is not None and "focus" in crawl_params:
            crawl_kwargs["focus"] = focus_text
        if can_fallback:
            if "max_retries_override" in crawl_params:
                # 已有回退服务时不做多次慢速重试，预留时间切换外部提取。
                crawl_kwargs["max_retries_override"] = 0
            page = await asyncio.wait_for(
                crawler.crawl(args.url, **crawl_kwargs),
                timeout=direct_timeout,
            )
        else:
            page = await crawler.crawl(args.url, **crawl_kwargs)
    except (CrawlBlockedURLError, CrawlNotFoundError):
        raise
    except (
        asyncio.TimeoutError,
        CrawlForbiddenError,
        CrawlAntiBotError,
        CrawlUnsupportedContentError,
        CrawlError,
    ) as exc:
        if isinstance(exc, CrawlUnsupportedContentError):
            content_type = str((exc.details or {}).get("content_type", "")).lower()
            if content_type.startswith("image/"):
                return _image_attachment_result(args.url)

        # 严禁把私有签名附件 URL 发给外部提取接口；其余公网受限或超时页面尝试外部提取回退。
        if not can_fallback:
            if isinstance(exc, asyncio.TimeoutError):
                raise CrawlError(
                    "网页直连读取超时",
                    details={"url": args.url, "timeout_seconds": direct_timeout},
                ) from exc
            raise

        validate_url = getattr(crawler, "validate_url", None)
        if callable(validate_url):
            await validate_url(args.url)

        extract_kwargs: dict[str, object] = {"max_chars": effective_max_chars}
        extract_params = inspect.signature(url_extractor.extract).parameters
        if focus_text is not None and "focus" in extract_params:
            extract_kwargs["focus"] = focus_text
        extracted = await url_extractor.extract(args.url, **extract_kwargs)
        if not extracted or not extracted.get("markdown"):
            if isinstance(exc, asyncio.TimeoutError):
                raise CrawlError(
                    "网页直连读取超时",
                    details={"url": args.url, "timeout_seconds": direct_timeout},
                ) from exc
            raise

        extractor_name = str(
            extracted.get("fallback")
            or getattr(url_extractor, "name", "tavily_extract")
        )
        logger.info("直连抓取受限，已通过 {} 回退获取正文 url={}", extractor_name, args.url)
        final_url = str(extracted.get("url") or args.url)
        title = str(extracted.get("title") or "")
        markdown = str(extracted.get("markdown") or "")
        truncated = bool(extracted.get("truncated", False))
        cached = bool(extracted.get("cached", False))
        content = (
            f"{limit_note}"
            f"页面标题：{title or '无标题'}\n"
            f"来源：{final_url}\n"
            f"提取方式：{extractor_name} 回退\n\n"
            f"{markdown}"
        )
        content = _append_image_list(content, extracted.get("images"))
        return ToolResult(
            content=content,
            structured_data={
                "requested_url": args.url,
                "final_url": final_url,
                "status_code": 200,
                "title": title,
                "markdown": markdown,
                "truncated": truncated,
                "cached": cached,
                "fallback": extractor_name,
                "requested_max_chars": args.max_chars,
                "effective_max_chars": effective_max_chars,
                "images": extracted.get("images", []),
            },
        )

    content = (
        f"{limit_note}"
        f"页面标题：{page.title or '无标题'}\n"
        f"来源：{page.final_url}\n"
        f"HTTP 状态：{page.status_code}\n\n"
        f"{page.markdown}"
    )
    content = _append_image_list(content, page.images)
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
            "images": page.images,
        },
    )
