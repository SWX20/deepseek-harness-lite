"""百度千帆 AI 搜索后端。"""

import json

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

BAIDU_SEARCH_URL = "https://qianfan.baidubce.com/v2/ai_search/web_search"


class BaiduSearch:
    """百度千帆 AI 搜索客户端。"""

    name = "baidu"

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = BAIDU_SEARCH_URL,
        timeout_seconds: float = 15.0,
        max_response_bytes: int = MAX_SEARCH_RESPONSE_BYTES,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.5,
    ) -> None:
        if not api_key.strip():
            raise ValueError("百度搜索 API Key 不能为空")
        self.api_key = api_key.strip()
        self.endpoint = endpoint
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
    ) -> list[WebSearchResult]:
        normalized_query = _validate_search_request(query, limit, time_range)
        self._circuit.ensure_available("Baidu")
        request_payload: dict[str, object] = {
            "messages": [{"role": "user", "content": normalized_query}],
            "search_source": "baidu_search_v2",
            "resource_type_filter": [{"type": "web", "top_k": limit}],
        }
        session = await self._client.get()
        body, _ = await _post_with_retries(
            session=session,
            endpoint=self.endpoint,
            backend_name="Baidu",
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
            raise WebSearchError("Baidu 返回了无效 JSON") from exc
        if not isinstance(payload, dict):
            raise WebSearchError("Baidu 响应不是 JSON 对象")
        if "code" in payload and "references" not in payload:
            raise WebSearchError(
                str(payload.get("message") or "Baidu 搜索失败"),
                details={"backend_error_code": payload.get("code")},
            )
        raw_results = payload.get("references")
        if not isinstance(raw_results, list):
            raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise WebSearchError("Baidu 响应缺少 references 数组")

        logger.debug("Baidu 搜索完成 query={}", normalized_query[:60])
        results: list[WebSearchResult] = []
        seen_urls: set[str] = set()
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            url = _resolve_http_result_url(str(item.get("url") or ""))
            snippet = item.get("snippet")
            if not isinstance(snippet, str) or not snippet.strip():
                snippet = item.get("content")
            published_date = item.get("date") or item.get("publish_time")
            if not isinstance(title, str) or not title.strip() or url is None:
                continue
            key = _canonical_url(url)
            if not key or key in seen_urls:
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

    async def __aenter__(self) -> "BaiduSearch":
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
