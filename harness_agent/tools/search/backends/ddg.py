"""DuckDuckGo HTML 搜索后端。"""

from .._legacy import (
    DUCKDUCKGO_HTML_URL,
    DuckDuckGoSearch,
    _DuckDuckGoParser,
    _resolve_result_url,
    parse_duckduckgo_html,
)

__all__ = [
    "DUCKDUCKGO_HTML_URL",
    "DuckDuckGoSearch",
    "_DuckDuckGoParser",
    "_resolve_result_url",
    "parse_duckduckgo_html",
]
