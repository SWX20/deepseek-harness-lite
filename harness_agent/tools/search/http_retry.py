"""搜索 HTTP 重试、熔断和限流实现。"""

from ._legacy import (
    MAX_EXTRACT_RESPONSE_BYTES,
    MAX_SEARCH_RESPONSE_BYTES,
    _AUTH_CIRCUIT_COOLDOWN_SECONDS,
    _AUTH_CIRCUIT_STATUSES,
    _MAX_RETRY_DELAY_SECONDS,
    _RETRY_AFTER_FAST_FAIL_SECONDS,
    _BackendCircuit,
    _ClientSession,
    _get_with_retries,
    _post_with_retries,
    _read_response_snippet,
    _redact_values_from_text,
)

__all__ = [
    "MAX_EXTRACT_RESPONSE_BYTES",
    "MAX_SEARCH_RESPONSE_BYTES",
    "_AUTH_CIRCUIT_COOLDOWN_SECONDS",
    "_AUTH_CIRCUIT_STATUSES",
    "_MAX_RETRY_DELAY_SECONDS",
    "_RETRY_AFTER_FAST_FAIL_SECONDS",
    "_BackendCircuit",
    "_ClientSession",
    "_get_with_retries",
    "_post_with_retries",
    "_read_response_snippet",
    "_redact_values_from_text",
]
