"""Agent 使用的 DuckDuckGo 搜索工具插件。"""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from harness_agent.core.exceptions import WebSearchError
from harness_agent.core.registry import ToolContext, tool
from harness_agent.core.schemas import ToolResult


class WebSearchArgs(BaseModel):
    """websearch 工具参数。"""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=400, description="要搜索的关键词或问题")
    max_results: int = Field(default=5, ge=1, le=10, description="最多返回的结果数")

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
        "使用 DuckDuckGo 搜索公开网页，返回标题、链接和摘要。"
        "当用户询问最新信息、要求搜索网页或未提供具体 URL 时调用。"
    ),
    timeout_seconds=20.0,
)
async def websearch(args: WebSearchArgs, context: ToolContext) -> ToolResult:
    """搜索网页并向模型返回精简来源信息。"""

    service = context.services.get("websearch")
    if service is None:
        raise WebSearchError("搜索服务未注入，请检查 Runtime 装配")

    results = await service.search(args.query, limit=args.max_results)
    if results:
        formatted_results = []
        for index, result in enumerate(results, start=1):
            snippet = result.snippet or "（无摘要）"
            formatted_results.append(
                f"{index}. {result.title}\n"
                f"   摘要：{snippet[:600]}\n"
                f"   来源：{result.url}"
            )
        content = f"搜索关键词：{args.query}\n" + "\n".join(formatted_results)
    else:
        content = f"没有找到搜索结果。关键词：{args.query}"

    return ToolResult(
        content=content,
        structured_data={
            "query": args.query,
            "results": [result.model_dump(mode="json") for result in results],
        },
    )
