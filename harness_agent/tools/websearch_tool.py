"""Agent 使用的多后端网页搜索工具插件。"""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from harness_agent.core.exceptions import WebSearchError
from harness_agent.core.registry import ToolContext, tool
from harness_agent.core.schemas import ToolResult
from harness_agent.tools.websearch import SearchTimeRange


class WebSearchArgs(BaseModel):
    """websearch 工具参数。"""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=400, description="要搜索的关键词或问题")
    max_results: int = Field(default=5, ge=1, le=10, description="最多返回的结果数")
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


@tool(
    name="websearch",
    description=(
        "使用配置的多个搜索后端搜索公开网页，合并去重后返回标题、链接和摘要。"
        "时间敏感问题可设置 time_range 限定近一天、一周、一个月或一年。"
        "当用户询问最新信息、要求搜索网页或未提供具体 URL 时调用。"
    ),
    timeout_seconds=20.0,
)
async def websearch(args: WebSearchArgs, context: ToolContext) -> ToolResult:
    """搜索网页并向模型返回精简来源信息。"""

    service = context.services.get("websearch")
    if service is None:
        raise WebSearchError("搜索服务未注入，请检查 Runtime 装配")

    response = await service.search(
        args.query,
        limit=args.max_results,
        time_range=args.time_range,
    )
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
            f"搜索关键词：{args.query}\n"
            + (f"时间范围：{time_range_label}\n" if time_range_label else "")
            + f"成功后端：{', '.join(response.successful_backends)}\n"
            + "\n".join(formatted_results)
        )
    else:
        content = (
            f"已查询后端：{', '.join(response.successful_backends)}；"
            f"这些后端没有找到结果。关键词：{args.query}"
        )
    if response.failed_backends:
        failures = ", ".join(
            f"{name}（{error_type}）"
            for name, error_type in response.failed_backends.items()
        )
        content += f"\n部分搜索后端不可用：{failures}。"

    return ToolResult(
        content=content,
        structured_data={
            "query": args.query,
            "time_range": args.time_range,
            "results": [
                result.model_dump(mode="json") for result in response.results
            ],
            "successful_backends": response.successful_backends,
            "failed_backends": response.failed_backends,
        },
    )
