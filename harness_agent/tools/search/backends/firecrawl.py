"""Firecrawl 搜索后端。"""

import asyncio
import json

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

FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"

_FIRECRAWL_TIME_RANGE_TBS = {
    "day": "qdr:d",
    "week": "qdr:w",
    "month": "qdr:m",
    "year": "qdr:y",
}


class FirecrawlSearch:
    """Firecrawl Search API 搜索客户端。"""

    name = "firecrawl"

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = FIRECRAWL_SEARCH_URL,
        timeout_seconds: float = 20.0,
        max_response_bytes: int = MAX_SEARCH_RESPONSE_BYTES,
        max_retries: int = 1,
        retry_base_delay_seconds: float = 0.5,
        concurrency: int = 1,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Firecrawl API Key 不能为空")
        if concurrency not in {1, 2}:
            raise ValueError("Firecrawl 搜索并发度只能是 1 或 2")
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self._semaphore = asyncio.Semaphore(concurrency)
        self._retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay_seconds=retry_base_delay_seconds,
            max_delay_seconds=_MAX_RETRY_DELAY_SECONDS,
            jitter_ratio=0.2,
        )
        self._client = _ClientSession(
            timeout_seconds=timeout_seconds,
            connector_limit=max(2, concurrency + 1),
        )
        self._circuit = _BackendCircuit()

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        time_range: SearchTimeRange | None = None,
    ) -> list[WebSearchResult]:
        normalized_query = _validate_search_request(query, limit, time_range)
        request_payload: dict[str, object] = {
            "query": normalized_query,
            "limit": limit,
            "sources": ["web"],
        }
        if time_range is not None:
            request_payload["tbs"] = _FIRECRAWL_TIME_RANGE_TBS[time_range]
        async with self._semaphore:
            self._circuit.ensure_available("Firecrawl")
            session = await self._client.get()
            body, _ = await _post_with_retries(
                session=session,
                endpoint=self.endpoint,
                backend_name="Firecrawl",
                headers={
                    "Accept": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                json_payload=request_payload,
                max_response_bytes=self.max_response_bytes,
                retry_policy=self._retry_policy,
                redact_values=(self.api_key,),
                circuit=self._circuit,
            )
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WebSearchError("Firecrawl 返回了无效 JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
            raise WebSearchError("Firecrawl 响应缺少 data")
        web_results = payload["data"].get("web")
        if not isinstance(web_results, list):
            raise WebSearchError("Firecrawl 响应缺少 web 结果")

        results: list[WebSearchResult] = []
        seen_urls: set[str] = set()
        for item in web_results:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            url = _resolve_http_result_url(str(item.get("url") or ""))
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
                    snippet=str(item.get("description") or "").strip(),
                    sources=[self.name],
                )
            )
            if len(results) >= limit:
                break
        return results

    async def close(self) -> None:
        """关闭共享连接池。"""

        await self._client.close()

    async def __aenter__(self) -> "FirecrawlSearch":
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
