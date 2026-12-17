"""Bing HTML 搜索后端。"""

from .._legacy import BING_SEARCH_URL, BingSearch, _BingParser, _resolve_bing_url, parse_bing_html

__all__ = ["BING_SEARCH_URL", "BingSearch", "_BingParser", "_resolve_bing_url", "parse_bing_html"]
