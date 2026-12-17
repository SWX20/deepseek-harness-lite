"""网页正文提取回退实现。"""

from ._legacy import (
    FIRECRAWL_SCRAPE_URL,
    TAVILY_EXTRACT_URL,
    FirecrawlExtractor,
    TavilyExtractor,
)

__all__ = ["FIRECRAWL_SCRAPE_URL", "TAVILY_EXTRACT_URL", "FirecrawlExtractor", "TavilyExtractor"]
