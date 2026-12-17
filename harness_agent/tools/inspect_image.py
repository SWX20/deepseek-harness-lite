"""轻量网页图片视觉检查工具。"""

import asyncio
import base64
import io
from collections import OrderedDict
import time
from typing import Any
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
_DEFAULT_CACHE_SIZE = 32
_DEFAULT_CACHE_TTL_SECONDS = 300.0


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


async def _download_image(
    session: aiohttp.ClientSession,
    url: str,
    validate_url: Any,
) -> tuple[bytes, str, str]:
    """下载并跟随重定向，同时逐跳执行 URL 安全校验。"""

    current_url = url
    content_type = ""
    content = b""
    for redirect_index in range(6):
        async with session.get(
            current_url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; DeepSeekHarnessLite/0.1)",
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
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip()
            content = await response.content.read(_MAX_IMAGE_BYTES + 1)
            break
    return content, content_type, current_url


def _content_type_from_url(url: str) -> str:
    """根据 URL 路径猜测图片 MIME，服务端未给 Content-Type 时使用。"""

    return next(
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
            if urlsplit(url).path.lower().endswith(extension)
        ),
        "",
    )


class ImageInspectService:
    """复用 HTTP Session，并对图片压缩结果做 LRU/TTL 缓存的检查服务。"""

    def __init__(
        self,
        *,
        validate_url: Any,
        timeout_seconds: float = 15.0,
        cache_size: int = _DEFAULT_CACHE_SIZE,
        cache_ttl_seconds: float = _DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        if not callable(validate_url):
            raise WebFetchError("ImageInspectService 需要 URL 安全校验函数")
        if cache_size < 0 or cache_ttl_seconds < 0:
            raise ValueError("图片缓存参数不能为负数")
        self._validate_url = validate_url
        self.timeout_seconds = timeout_seconds
        self.cache_size = cache_size
        self.cache_ttl_seconds = cache_ttl_seconds
        self._session: aiohttp.ClientSession | None = None
        self._session_lock = asyncio.Lock()
        self._cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is not None and not self._session.closed:
            return self._session
        async with self._session_lock:
            if self._session is not None and not self._session.closed:
                return self._session
            self._session = aiohttp.ClientSession(
                connector=create_tcp_connector(),
                timeout=aiohttp.ClientTimeout(total=self.timeout_seconds),
                trust_env=True,
            )
            return self._session

    def _cache_get(self, url: str) -> dict[str, Any] | None:
        if self.cache_size <= 0 or self.cache_ttl_seconds <= 0:
            return None
        item = self._cache.get(url)
        if item is None:
            return None
        stored_at, payload = item
        if time.monotonic() - stored_at > self.cache_ttl_seconds:
            del self._cache[url]
            return None
        self._cache.move_to_end(url)
        return dict(payload)

    def _cache_put(self, url: str, payload: dict[str, Any]) -> None:
        if self.cache_size <= 0 or self.cache_ttl_seconds <= 0:
            return
        self._cache[url] = (time.monotonic(), dict(payload))
        self._cache.move_to_end(url)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    async def inspect(self, url: str, *, question: str | None = None) -> dict[str, Any]:
        """下载、压缩并缓存图片，返回图片视觉输入所需的元数据。"""

        cached = self._cache_get(url)
        if cached is not None:
            cached["cached"] = True
            cached["question"] = question
            return cached

        await self._validate_url(url)
        session = await self._get_session()
        content, content_type, final_url = await _download_image(
            session,
            url,
            self._validate_url,
        )
        if len(content) > _MAX_IMAGE_BYTES:
            raise WebFetchError("图片超过 8 MiB 限制", details={"url": url})
        if not content_type.startswith("image/"):
            content_type = _content_type_from_url(url)
        if not content_type.startswith("image/"):
            raise WebFetchError("目标 URL 不是图片")

        optimized, optimized_type = _optimize_image(content, content_type)
        encoded = base64.b64encode(optimized).decode("ascii")
        data_url = f"data:{optimized_type};base64,{encoded}"
        payload = {
            "requested_url": url,
            "final_url": final_url,
            "content_type": optimized_type,
            "data_url": data_url,
            "image_bytes": len(optimized),
            "question": question,
            "cached": False,
        }
        self._cache_put(url, payload)
        return payload

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            await asyncio.sleep(0)

    async def __aenter__(self) -> "ImageInspectService":
        return self

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        await self.close()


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

    inspector = context.services.get("image_inspector")
    if inspector is not None and callable(getattr(inspector, "inspect", None)):
        meta = await inspector.inspect(args.url, question=args.question)
        return ToolResult(
            content=(
                "图片已下载并作为视觉输入加入下一轮用户消息。"
                "请直接观察图片内容，结合问题给出最终答案。"
            ),
            structured_data=meta,
        )

    timeout = aiohttp.ClientTimeout(total=15.0)
    async with aiohttp.ClientSession(
        connector=create_tcp_connector(),
        timeout=timeout,
        trust_env=True,
    ) as session:
        content, content_type, final_url = await _download_image(
            session,
            args.url,
            validate_url,
        )
    if len(content) > _MAX_IMAGE_BYTES:
        raise WebFetchError("图片超过 8 MiB 限制", details={"url": args.url})
    if not content_type.startswith("image/"):
        content_type = _content_type_from_url(args.url)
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
            "final_url": final_url,
            "content_type": optimized_type,
            "data_url": data_url,
            "image_bytes": len(optimized),
            "question": args.question,
        },
    )
