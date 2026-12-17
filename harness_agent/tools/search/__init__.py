"""搜索后端包：对外保持与旧 websearch 模块兼容。"""

from ._legacy import (
    BING_SEARCH_URL,
    DUCKDUCKGO_HTML_URL,
    FIRECRAWL_SCRAPE_URL,
    FIRECRAWL_SEARCH_URL,
    MAX_EXTRACT_RESPONSE_BYTES,
    MAX_SEARCH_RESPONSE_BYTES,
    SearchTimeRange,
    TAVILY_EXTRACT_URL,
    TAVILY_SEARCH_URL,
)
from .fusion import (
    MultiBackendSearch,
    SearchBackend,
    WebSearchResponse,
    WebSearchResult,
)
from .backends import BingSearch, DuckDuckGoSearch, FirecrawlSearch, TavilySearch
from .extractors import FirecrawlExtractor, TavilyExtractor
from .backends.ddg import parse_duckduckgo_html
from .backends.bing import parse_bing_html

__all__ = [
    "BING_SEARCH_URL",
    "DUCKDUCKGO_HTML_URL",
    "FIRECRAWL_SCRAPE_URL",
    "FIRECRAWL_SEARCH_URL",
    "MAX_EXTRACT_RESPONSE_BYTES",
    "MAX_SEARCH_RESPONSE_BYTES",
    "SearchTimeRange",
    "TAVILY_EXTRACT_URL",
    "TAVILY_SEARCH_URL",
    "MultiBackendSearch",
    "SearchBackend",
    "WebSearchResponse",
    "WebSearchResult",
    "BingSearch",
    "DuckDuckGoSearch",
    "FirecrawlSearch",
    "TavilySearch",
    "FirecrawlExtractor",
    "TavilyExtractor",
    "parse_duckduckgo_html",
    "parse_bing_html",
]
