"""Agent 使用的多后端网页搜索工具插件。"""

import asyncio

from pydantic import BaseModel, ConfigDict, Field, field_validator

from harness_agent.core.exceptions import WebSearchError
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
        default=8,
        ge=1,
        le=10,
        description="合并后最多返回的结果数",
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

    @field_validator("additional_queries")
    @classmethod
    def normalize_additional_queries(cls, values: list[str]) -> list[str]:
        queries = [value.strip() for value in values]
        if any(not query for query in queries):
            raise ValueError("补充搜索关键词不能为空")
        if any(len(query) > 400 for query in queries):
            raise ValueError("补充搜索关键词不能超过 400 个字符")
        return queries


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
        context.services.get("websearch_prefetch_max_chars", 3000)
    )
    crawler = context.services.get("crawler")
    prefetched: list[dict[str, object]] = []
    if response.results and prefetch_limit > 0 and crawler is not None:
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
                return {
                    "title": page.title or result.title,
                    "url": page.final_url or result.url,
                    "status_code": page.status_code,
                    "markdown": page.markdown,
                    "truncated": page.truncated,
                }
            except Exception:
                # 预读是增强项，失败时保留搜索摘要即可。
                return None

        pages = await asyncio.gather(
            *(read_page(result) for result in response.results[:prefetch_limit])
        )
        prefetched = [page for page in pages if page]
    time_range_label = {
        "day": "近一天",
        "week": "近一周",
        "month": "近一个月",
        "year": "近一年",
    }.get(args.time_range)
    if response.results:
        formatted_results = []
        for index, result in enumerate(response.results, start=1):
            snippet = result.snippet or "（无摘要）"
            source_names = "、".join(result.sources) or "未知"
            formatted_results.append(
                f"{index}. {result.title}\n"
                f"   摘要：{snippet[:600]}\n"
                f"   来源：{result.url}（搜索后端：{source_names}）"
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
