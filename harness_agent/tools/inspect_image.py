"""轻量网页图片视觉检查工具。"""

import base64
import io
from urllib.parse import urljoin, urlsplit

import aiohttp
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator

from harness_agent.core.exceptions import WebFetchError
from harness_agent.core.registry import ToolContext, tool
from harness_agent.core.schemas import ToolResult
from harness_agent.utils.http import create_tcp_connector
from harness_agent.utils.url_guard import normalize_url

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None
    ImageOps = None


_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
_MAX_IMAGE_BYTES = 8 * 1024 * 1024
_MAX_IMAGE_DIMENSION = 1536
_IMAGE_QUALITY = 85


class InspectImageArgs(BaseModel):
    """inspect_image 参数。"""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(
        min_length=3,
        max_length=2048,
        description="需要视觉模型观察的 HTTP/HTTPS 图片地址",
    )
    question: str | None = Field(
        default=None,
        max_length=300,
        description="可选：需要重点观察或回答的图片问题",
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        return normalize_url(value)


def _optimize_image(
    content: bytes,
    content_type: str,
) -> tuple[bytes, str]:
    """缩放并重编码图片，Pillow 不可用时直接返回原文。"""

    if Image is None or ImageOps is None:
        return content, content_type
    try:
        with Image.open(io.BytesIO(content)) as image:
            image = ImageOps.exif_transpose(image)
            image.thumbnail(
                (_MAX_IMAGE_DIMENSION, _MAX_IMAGE_DIMENSION),
                Image.Resampling.LANCZOS,
            )
            preserve_alpha = image.mode in {"RGBA", "LA", "PA"} or (
                image.mode == "P" and "transparency" in image.info
            )
            output = io.BytesIO()
            if preserve_alpha:
                image.save(output, format="PNG", optimize=True)
                optimized_type = "image/png"
            else:
                image.convert("RGB").save(
                    output,
                    format="JPEG",
                    quality=_IMAGE_QUALITY,
                    optimize=True,
                )
                optimized_type = "image/jpeg"
        optimized = output.getvalue()
        if not optimized:
            return content, content_type
        return optimized, optimized_type
    except Exception as exc:
        logger.warning("网页图片压缩失败，使用原始图片 url={} error={}", "", exc)
        return content, content_type


@tool(
    name="inspect_image",
    description=(
        "下载并检查指定 HTTP/HTTPS 网页图片。"
        "适合阅读网页中的图表、截图、公式或图片型证据；"
        "工具后续会把该图片作为视觉输入交给模型观察。"
    ),
    timeout_seconds=30.0,
)
async def inspect_image(args: InspectImageArgs, context: ToolContext) -> ToolResult:
    """下载图片、执行 SSRF 校验和 Pillow 缩放，返回可观察的数据 URL。"""

    if Image is None:
        raise WebFetchError("图片处理组件 Pillow 未安装")
    crawler = context.services.get("crawler")
    if crawler is None:
        raise WebFetchError("网页抓取服务未注入，请检查 Runtime 装配")
    validate_url = getattr(crawler, "validate_url", None)
    if not callable(validate_url):
        raise WebFetchError("当前 crawler 不支持 URL 安全校验")
    await validate_url(args.url)

    timeout = aiohttp.ClientTimeout(total=15.0)
    async with aiohttp.ClientSession(
        connector=create_tcp_connector(),
        timeout=timeout,
        trust_env=True,
    ) as session:
        current_url = args.url
        content_type = ""
        content = b""
        for redirect_index in range(6):
            async with session.get(
                current_url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (compatible; DeepSeekHarnessLite/0.1)"
                    ),
                    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                },
                allow_redirects=False,
            ) as response:
                if response.status in {301, 302, 303, 307, 308}:
                    if redirect_index >= 5:
                        raise WebFetchError("图片重定向次数超过上限")
                    location = response.headers.get("Location", "")
                    if not location:
                        raise WebFetchError("图片重定向缺少 Location")
                    current_url = urljoin(current_url, location)
                    await validate_url(current_url)
                    continue
                if response.status != 200:
                    raise WebFetchError(
                        f"图片下载失败，HTTP {response.status}",
                        details={"url": current_url, "status_code": response.status},
                    )
                content_type = (
                    response.headers.get("Content-Type", "").split(";", 1)[0].strip()
                )
                content = await response.content.read(_MAX_IMAGE_BYTES + 1)
                break
    if len(content) > _MAX_IMAGE_BYTES:
        raise WebFetchError("图片超过 8 MiB 限制", details={"url": args.url})
    if not content_type.startswith("image/"):
        content_type = next(
            (
                mimetype
                for extension, mimetype in (
                    (".png", "image/png"),
                    (".jpg", "image/jpeg"),
                    (".jpeg", "image/jpeg"),
                    (".webp", "image/webp"),
                    (".gif", "image/gif"),
                    (".bmp", "image/bmp"),
                )
                if urlsplit(args.url).path.lower().endswith(extension)
            ),
            "",
        )
    if not content_type.startswith("image/"):
        raise WebFetchError("目标 URL 不是图片")

    try:
        optimized, optimized_type = _optimize_image(content, content_type)
    except Exception as exc:
        raise WebFetchError(f"图片处理失败: {exc}") from exc
    encoded = base64.b64encode(optimized).decode("ascii")
    data_url = f"data:{optimized_type};base64,{encoded}"
    return ToolResult(
        content=(
            "图片已下载并作为视觉输入加入下一轮用户消息。"
            "请直接观察图片内容，结合问题给出最终答案。"
        ),
        structured_data={
            "requested_url": args.url,
            "content_type": optimized_type,
            "data_url": data_url,
            "image_bytes": len(optimized),
            "question": args.question,
        },
    )
