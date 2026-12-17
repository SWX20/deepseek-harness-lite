"""搜索后端包：对外保持与旧 websearch 模块兼容。"""

from .backends import BaiduSearch, BingSearch, DuckDuckGoSearch, FirecrawlSearch, TavilySearch
from .backends.baidu import BAIDU_SEARCH_URL
from .backends.bing import BING_SEARCH_URL, parse_bing_html
from .backends.ddg import DUCKDUCKGO_HTML_URL, parse_duckduckgo_html
from .backends.firecrawl import FIRECRAWL_SEARCH_URL
from .backends.tavily import TAVILY_SEARCH_URL
from .extractors import (
    ChainedExtractor,
    FIRECRAWL_SCRAPE_URL,
    TAVILY_EXTRACT_URL,
    FirecrawlExtractor,
    TavilyExtractor,
)
from .fusion import (
    MultiBackendSearch,
    SearchTimeRange,
    SearchBackend,
    WebSearchResponse,
    WebSearchResult,
)
from .http_retry import MAX_EXTRACT_RESPONSE_BYTES, MAX_SEARCH_RESPONSE_BYTES

__all__ = [
    "BING_SEARCH_URL",
    "BAIDU_SEARCH_URL",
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
    "BaiduSearch",
    "DuckDuckGoSearch",
    "FirecrawlSearch",
    "TavilySearch",
    "FirecrawlExtractor",
    "ChainedExtractor",
    "TavilyExtractor",
    "parse_duckduckgo_html",
    "parse_bing_html",
]
