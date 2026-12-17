"""Tavily 搜索后端。"""

import json
from typing import Literal

from loguru import logger

from harness_agent.core.exceptions import WebSearchError
from harness_agent.tools.search.fusion import (
    SearchTimeRange,
    WebSearchResult,
    _canonical_url,
    _resolve_http_result_url,
    _validate_search_request,
)
from harness_agent.tools.search.http_retry import (
    MAX_SEARCH_RESPONSE_BYTES,
    _MAX_RETRY_DELAY_SECONDS,
    _BackendCircuit,
    _ClientSession,
    _post_with_retries,
)
from harness_agent.utils.retry import RetryPolicy

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


class TavilySearch:
    """Tavily JSON 搜索客户端。"""

    name = "tavily"

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = TAVILY_SEARCH_URL,
        search_depth: Literal["basic", "advanced"] = "advanced",
        chunks_per_source: int = 3,
        timeout_seconds: float = 15.0,
        max_response_bytes: int = MAX_SEARCH_RESPONSE_BYTES,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.5,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Tavily API Key 不能为空")
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.search_depth = search_depth
        self.chunks_per_source = max(1, min(5, int(chunks_per_source)))
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self._retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay_seconds=retry_base_delay_seconds,
            max_delay_seconds=_MAX_RETRY_DELAY_SECONDS,
            jitter_ratio=0.2,
        )
        self._client = _ClientSession(
            timeout_seconds=timeout_seconds,
            connector_limit=5,
        )
        self._circuit = _BackendCircuit()

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        time_range: SearchTimeRange | None = None,
        search_depth: Literal["basic", "advanced"] | None = None,
    ) -> list[WebSearchResult]:
        normalized_query = _validate_search_request(query, limit, time_range)
        self._circuit.ensure_available("Tavily")
        depth = search_depth or self.search_depth
        request_payload: dict[str, object] = {
            "api_key": self.api_key,
            "query": normalized_query,
            "search_depth": depth,
            "max_results": limit,
        }
        if depth == "advanced":
            request_payload["chunks_per_source"] = self.chunks_per_source
        if time_range is not None:
            request_payload["time_range"] = time_range
        session = await self._client.get()
        body, _ = await _post_with_retries(
            session=session,
            endpoint=self.endpoint,
            backend_name="Tavily",
            headers={"Accept": "application/json"},
            json_payload=request_payload,
            max_response_bytes=self.max_response_bytes,
            retry_policy=self._retry_policy,
            redact_values=(self.api_key,),
            circuit=self._circuit,
        )

        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WebSearchError("Tavily 返回了无效 JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise WebSearchError("Tavily 响应缺少 results 数组")

        logger.debug("Tavily 搜索完成 depth={} query={}", depth, normalized_query[:60])
        results: list[WebSearchResult] = []
        seen_urls: set[str] = set()
        for item in payload["results"]:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            url = _resolve_http_result_url(str(item.get("url") or ""))
            snippet = item.get("content")
            published_date = item.get("published_date")
            if not isinstance(title, str) or not title.strip() or url is None:
                continue
            key = _canonical_url(url)
            if key in seen_urls:
                continue
            seen_urls.add(key)
            results.append(
                WebSearchResult(
                    title=" ".join(title.split()),
                    url=url,
                    snippet=" ".join(snippet.split()) if isinstance(snippet, str) else "",
                    published_date=(
                        " ".join(published_date.split())
                        if isinstance(published_date, str)
                        else ""
                    ),
                    sources=[self.name],
                )
            )
            if len(results) >= limit:
                break
        return results

    async def close(self) -> None:
        """关闭共享连接池。"""

        await self._client.close()

    async def __aenter__(self) -> "TavilySearch":
        """作为异步上下文使用时返回自身。"""

        return self

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        """退出异步上下文时关闭连接池。"""

        await self.close()
