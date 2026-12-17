"""多后端搜索融合。"""

from ._legacy import (
    MultiBackendSearch,
    SearchBackend,
    WebSearchResponse,
    WebSearchResult,
    _RankedResult,
    _canonical_url,
    _search_error_summary,
    _validate_search_request,
)

__all__ = [
    "MultiBackendSearch",
    "SearchBackend",
    "WebSearchResponse",
    "WebSearchResult",
    "_RankedResult",
    "_canonical_url",
    "_search_error_summary",
    "_validate_search_request",
]
