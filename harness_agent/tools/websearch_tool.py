"""Agent 使用的多后端网页搜索工具插件。"""

import asyncio
import re

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from harness_agent.core.exceptions import (
    CrawlAntiBotError,
    CrawlForbiddenError,
    WebSearchError,
)
from harness_agent.core.registry import ToolContext, tool
from harness_agent.core.schemas import ToolResult
from harness_agent.tools.websearch import SearchTimeRange


class WebSearchArgs(BaseModel):
    """websearch 工具参数。"""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=400, description="要搜索的关键词或问题")
    additional_queries: list[str] = Field(
        default_factory=list,
        max_length=2,
        description=(
            "宽泛问题可补充最多 2 个不同角度的查询，例如别名、官方资料或反方观点；"
            "简单问题留空，避免重复请求"
        ),
    )
    max_results: int = Field(
        default=6,
        ge=1,
        le=10,
        description="合并后最多返回的结果数，常规检索保持默认 6 即可",
    )
    time_range: SearchTimeRange | None = Field(
        default=None,
        description="近期搜索范围；仅在需要近期信息时设置为 day、week、month 或 year",
    )

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        query = value.strip()
        if not query:
            raise ValueError("搜索关键词不能为空")
        return query

    @field_validator("additional_queries", mode="before")
    @classmethod
    def sanitize_additional_queries(
        cls,
        value: object,
        info: ValidationInfo,
    ) -> object:
        """在进入严格校验前清理空串、与主查询和彼此去重并截取前两条，减少模型参数误触错。"""

        if value is None:
            return []
        if not isinstance(value, list):
            return value
        cleaned_list: list[str] = []
        seen: set[str] = set()
        main_query = info.data.get("query")
        if isinstance(main_query, str) and main_query.strip():
            seen.add(" ".join(main_query.split()).casefold())
        for item in value:
            if not isinstance(item, str):
                cleaned_list.append(item)
                continue
            text = item.strip()[:400]
            if not text:
                continue
            key = " ".join(text.split()).casefold()
            if key in seen:
                continue
            seen.add(key)
            cleaned_list.append(text)
        if len(cleaned_list) > 2:
            logger.debug("additional_queries 超过 2 条，已自动截取前 2 条")
            cleaned_list = cleaned_list[:2]
        return cleaned_list

    @field_validator("additional_queries")
    @classmethod
    def normalize_additional_queries(cls, values: list[str]) -> list[str]:
        queries = [value.strip() for value in values]
        if any(not query for query in queries):
            raise ValueError("补充搜索关键词不能为空")
        if any(len(query) > 400 for query in queries):
            raise ValueError("补充搜索关键词不能超过 400 个字符")
        return queries


_IMAGE_TAG_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_IMAGE_PLACEHOLDER_RE = re.compile(r"\bImage\s+\d+(?::\s*[^|\n]{0,30})?", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?(?:span|div|p|br|a|strong|em|b|i|img)\b[^>]*>", re.IGNORECASE)
_PORTAL_HEADER_NOISE_RE = re.compile(
    r"(?:网页新闻贴吧.*?|百度首页.*?)(?:立即前往|进入词条)"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])\s+")
_PURE_MD_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]+\)")


def _clean_search_snippet(raw_snippet: str, max_chars: int = 1200) -> str:
    """清理图片、残留 HTML、门户导航噪音并按切片/长句去重，同时保留多切片核心信息。"""

    if not raw_snippet:
        return "（无摘要）"
    cleaned = _IMAGE_TAG_RE.sub("", raw_snippet)
    cleaned = _IMAGE_PLACEHOLDER_RE.sub("", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    if "百度首页" in cleaned and ("立即前往" in cleaned or "进入词条" in cleaned):
        cleaned = _PORTAL_HEADER_NOISE_RE.sub("", cleaned, count=1).strip()
    if not cleaned:
        return "（无摘要）"

    raw_chunks = [chunk.strip() for chunk in cleaned.split("[...]") if chunk.strip()]
    deduped_chunks: list[str] = []
    seen_chunks: set[str] = set()
    seen_long_sentences: set[str] = set()
    for chunk in raw_chunks:
        chunk_key = chunk.casefold()
        if chunk_key in seen_chunks:
            continue
        seen_chunks.add(chunk_key)
        sentences = _SENTENCE_SPLIT_RE.split(chunk)
        kept_sentences: list[str] = []
        for sentence in sentences:
            s_clean = sentence.strip()
            if not s_clean:
                continue
            s_key = s_clean.casefold()
            if len(s_clean) >= 50:
                if s_key in seen_long_sentences:
                    continue
                seen_long_sentences.add(s_key)
            kept_sentences.append(s_clean)
        rebuilt = " ".join(kept_sentences).strip()
        if rebuilt:
            deduped_chunks.append(rebuilt)

    joined = " [...] ".join(deduped_chunks) if deduped_chunks else cleaned
    return joined[:max_chars] if joined else "（无摘要）"


def _looks_like_nav_page(markdown: str) -> bool:
    """识别以导航链接为主、正文极稀薄的门户页，避免占用预读预算。"""

    lines = [line.strip() for line in markdown.splitlines() if line.strip()]
    if not lines:
        return True
    nav_lines = 0
    plain_chars = 0
    for line in lines:
        without_links = _PURE_MD_LINK_RE.sub("", line)
        residual = re.sub(r"[\s|*•·\-_/\\[\]()#]+", "", without_links)
        plain_chars += len(residual)
        if _PURE_MD_LINK_RE.search(line) and len(residual) < 12:
            nav_lines += 1
    if len(lines) >= 4 and (nav_lines / len(lines)) >= 0.55:
        return True
    return nav_lines > 0 and plain_chars < 120


@tool(
    name="websearch",
    description=(
        "使用配置的多个搜索后端搜索公开网页，合并去重后返回标题、链接和摘要。"
        "宽泛问题可提供最多 2 个 additional_queries，从不同角度并行搜索；"
        "简单问题只用 query，避免无必要的额外 API 请求。"
        "时间敏感问题可设置 time_range 限定近一天、一周、一个月或一年。"
        "搜索后会自动预读最相关页面的正文，优先基于正文核验结论。"
        "当用户询问最新信息、要求搜索网页或未提供具体 URL 时调用。"
    ),
    timeout_seconds=30.0,
)
async def websearch(args: WebSearchArgs, context: ToolContext) -> ToolResult:
    """搜索网页并向模型返回精简来源信息。"""

    service = context.services.get("websearch")
    if service is None:
        raise WebSearchError("搜索服务未注入，请检查 Runtime 装配")

    try:
        response = await service.search(
            args.query,
            limit=args.max_results,
            time_range=args.time_range,
            additional_queries=args.additional_queries,
        )
    except WebSearchError as exc:
        # 搜索整体不可用时，不把“无结果”变成死路，而是明确要求模型用已有知识作答。
        details = exc.details or {}
        backend_errors = details.get("backend_errors") or {}
        return ToolResult(
            content=(
                "搜索服务当前不可用，没有获得任何联网结果。不要继续重试搜索。"
                "请基于你已有的知识给出尽可能准确的回答，并明确说明未能联网核实、"
                "信息可能过期。不要编造搜索结果。"
                f"\n失败原因：{exc.message}"
            ),
            structured_data={
                "query": args.query,
                "searched_queries": [args.query, *args.additional_queries],
                "search_unavailable": True,
                "error": exc.to_dict(),
                "failed_backends": backend_errors,
                "results": [],
            },
            is_error=True,
        )

    prefetch_limit = max(0, int(context.services.get("websearch_prefetch_results", 1) or 0))
    prefetch_timeout = float(
        context.services.get("websearch_prefetch_timeout_seconds", 8)
    )
    prefetch_max_chars = int(
        context.services.get("websearch_prefetch_max_chars", 2000)
    )
    crawler = context.services.get("crawler")
    url_extractor = context.services.get("url_extractor")
    runner_attachments = set(context.services.get("runner_attachment_urls") or ())
    prefetched: list[dict[str, object]] = []
    direct_blocked_urls: set[str] = set()
    if response.results and prefetch_limit > 0 and crawler is not None:
        candidates = [
            item
            for item in response.results[: min(len(response.results), prefetch_limit + 2)]
            if item.url not in runner_attachments
        ]

        async def read_page(result):
            try:
                page = await asyncio.wait_for(
                    crawler.crawl(
                        result.url,
                        max_chars=prefetch_max_chars,
                        max_retries_override=0,
                    ),
                    timeout=prefetch_timeout,
                )
                if _looks_like_nav_page(page.markdown):
                    logger.debug("跳过纯导航链接预读页面 url={}", result.url)
                    return None
                return {
                    "title": page.title or result.title,
                    "url": page.final_url or result.url,
                    "requested_url": result.url,
                    "status_code": page.status_code,
                    "markdown": page.markdown,
                    "truncated": page.truncated,
                }
            except (CrawlForbiddenError, CrawlAntiBotError):
                # 记录直连受限页面，后续按需提示或回退提取。
                direct_blocked_urls.add(result.url)
                return None
            except Exception:
                # 预读是增强项，失败时保留搜索摘要即可。
                return None

        initial_batch = candidates[:prefetch_limit]
        if initial_batch:
            pages = await asyncio.gather(*(read_page(result) for result in initial_batch))
            prefetched = [page for page in pages if page]

        # 若前几条直连失败，顺延补读后续候选，确保尽可能拿到目标篇数的正文。
        for candidate in candidates[prefetch_limit:]:
            if len(prefetched) >= prefetch_limit:
                break
            page = await read_page(candidate)
            if page is not None:
                prefetched.append(page)

        # 全部候选直连均无正文且首条搜索摘要较短时，尝试用 Tavily Extract 兜底提取首条非附件结果；若高级搜索已返回充实摘要则跳过以节省额度与耗时。
        if (
            not prefetched
            and url_extractor is not None
            and candidates
            and len((candidates[0].snippet or "").strip()) < 500
        ):
            fallback_target = candidates[0]
            try:
                validate_url = getattr(crawler, "validate_url", None)
                if callable(validate_url):
                    await validate_url(fallback_target.url)
                extracted = await asyncio.wait_for(
                    url_extractor.extract(
                        fallback_target.url,
                        max_chars=prefetch_max_chars,
                    ),
                    timeout=prefetch_timeout,
                )
                if extracted and extracted.get("markdown"):
                    prefetched.append(
                        {
                            "title": extracted.get("title") or fallback_target.title,
                            "url": extracted.get("url") or fallback_target.url,
                            "requested_url": fallback_target.url,
                            "status_code": 200,
                            "markdown": extracted["markdown"],
                            "truncated": bool(extracted.get("truncated", False)),
                        }
                    )
            except Exception:
                pass
    time_range_label = {
        "day": "近一天",
        "week": "近一周",
        "month": "近一个月",
        "year": "近一年",
    }.get(args.time_range)
    prefetched_urls = {
        str(page.get("url") or "") for page in prefetched
    } | {str(page.get("requested_url") or "") for page in prefetched}
    if response.results:
        formatted_results = []
        for index, result in enumerate(response.results, start=1):
            snippet_budget = 950 if index <= 3 else (600 if index <= 6 else 400)
            snippet = _clean_search_snippet(result.snippet or "", max_chars=snippet_budget)
            source_names = "、".join(result.sources) or "未知"
            published_line = (
                f"\n   发布日期：{result.published_date}"
                if result.published_date
                else ""
            )
            blocked_note = (
                "（直连受限）"
                if result.url in direct_blocked_urls
                and result.url not in prefetched_urls
                and url_extractor is None
                else ""
            )
            formatted_results.append(
                f"{index}. {result.title}\n"
                f"   摘要：{snippet}"
                f"{published_line}\n"
                f"   来源：{result.url}（搜索后端：{source_names}）{blocked_note}"
            )
        content = (
            f"搜索关键词：{'；'.join(response.searched_queries)}\n"
            + (f"时间范围：{time_range_label}\n" if time_range_label else "")
            + f"成功后端：{', '.join(response.successful_backends)}\n"
            + "\n".join(formatted_results)
        )
    else:
        content = (
            f"已查询后端：{', '.join(response.successful_backends)}；"
            f"这些后端没有找到结果。关键词：{'；'.join(response.searched_queries)}"
        )
    if response.failed_backends:
        failures = ", ".join(
            f"{name}（{error_type}）"
            for name, error_type in response.failed_backends.items()
        )
        content += f"\n搜索后端不可用：{failures}。"
    if response.failed_queries:
        failures = ", ".join(
            f"{name}（{error_type}）"
            for name, error_type in response.failed_queries.items()
        )
        content += f"\n部分搜索请求失败：{failures}。"
    if prefetched:
        content += (
            "\n\n深层正文摘录（单页内容，仅代表该来源；需与搜索结果摘要交叉验证，"
            "不要把它当作唯一事实来源，也无需重复抓取同一 URL）："
        )
        for index, page in enumerate(prefetched, start=1):
            content += (
                f"\n[{index}] {page['title']}\n"
                f"{page['url']}\n"
                f"{str(page['markdown'])[:prefetch_max_chars]}"
            )

    return ToolResult(
        content=content,
        structured_data={
            "query": args.query,
            "searched_queries": response.searched_queries,
            "time_range": args.time_range,
            "cached": response.cached,
            "results": [
                result.model_dump(mode="json") for result in response.results
            ],
            "successful_backends": response.successful_backends,
            "failed_backends": response.failed_backends,
            "failed_queries": response.failed_queries,
            "prefetched_pages": prefetched,
        },
    )
