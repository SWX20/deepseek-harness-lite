"""HTTP 客户端共享的 TLS 上下文。

评测平台可能通过环境变量注入临时 CA。所有 aiohttp 客户端统一从这里读取，
避免搜索、抓取、模型和附件请求各自使用不同的证书链。
"""

import os
import ssl
from pathlib import Path

import aiohttp


def create_ssl_context() -> ssl.SSLContext:
    """创建信任平台临时 CA 的 SSL 上下文。"""

    for name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        value = os.environ.get(name, "").strip()
        if value and Path(value).is_file():
            return ssl.create_default_context(cafile=value)
    cert_dir = os.environ.get("SSL_CERT_DIR", "").strip()
    if cert_dir and Path(cert_dir).is_dir():
        return ssl.create_default_context(capath=cert_dir)
    return ssl.create_default_context()


def create_tcp_connector(**kwargs) -> aiohttp.TCPConnector:
    """创建统一使用平台 CA 的 TCP 连接池。"""

    return aiohttp.TCPConnector(ssl=create_ssl_context(), **kwargs)
