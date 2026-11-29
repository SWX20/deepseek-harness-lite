"""URL 规范化与 SSRF 安全校验。

大模型可以生成任意 URL，如果不做校验，攻击者可能诱导 Agent 访问云元数据地址、
本机管理端口或内网服务。这里在每一次请求和每一次重定向前都重新校验目标。
"""

# asyncio 用于把阻塞的 DNS 查询放进线程池。
import asyncio
# ipaddress 可以判断 IP 是否属于回环、私网、链路本地等非公网范围。
import ipaddress
# re 用于基础协议检查。
import re
# socket 提供 DNS 解析。
import socket
# time 用于 DNS 缓存时间戳。
import time
# urljoin/urlsplit/urlunsplit 用于安全地解析与拼接 URL。
from urllib.parse import urljoin, urlsplit, urlunsplit

# 项目异常统一使用爬虫 URL 拦截错误。
from harness_agent.core.exceptions import CrawlBlockedURLError


def normalize_url(raw_url: str) -> str:
    """补全协议并做基础规范化。

    用户输入可能是不带协议的 shturl.cc/ogLMN，这里默认补 https://。
    """

    # 去掉首尾空白。
    url = raw_url.strip()
    # 空 URL 没有继续处理的意义。
    if not url:
        # 抛出明确错误。
        raise CrawlBlockedURLError("URL 不能为空", details={"url": raw_url})
    # 明显的协议相对 URL 也补 https。
    if url.startswith("//"):
        # 保留域名部分并补协议。
        url = f"https:{url}"
    # 没有 scheme 时默认使用 HTTPS。
    elif "://" not in url:
        # 短链接和普通域名都适用。
        url = f"https://{url}"
    # 解析 URL 结构。
    parsed = urlsplit(url)
    # 只允许 HTTP/HTTPS，禁止 file、ftp、gopher 等 SSRF 高风险协议。
    if parsed.scheme.lower() not in {"http", "https"}:
        # 拒绝非 Web 协议。
        raise CrawlBlockedURLError(
            "只允许 http 或 https URL",
            details={"url": raw_url, "scheme": parsed.scheme},
        )
    # 必须存在主机名。
    if not parsed.hostname:
        # 空主机名无法建立连接。
        raise CrawlBlockedURLError("URL 缺少主机名", details={"url": raw_url})
    # 带用户名或密码的 URL 容易隐藏真实目标，直接拒绝。
    if parsed.username or parsed.password:
        # 例如 http://expected.com@127.0.0.1/ 是典型绕过方式。
        raise CrawlBlockedURLError("URL 不允许包含用户名或密码", details={"url": raw_url})
    # 限制 URL 长度，避免异常输入。
    if len(url) > 2048:
        # 正常网页 URL 很少超过该上限。
        raise CrawlBlockedURLError("URL 长度超过 2048 字符", details={"url": raw_url})
    # IDN 域名需要转成 punycode，避免 DNS 解析差异。
    try:
        # hostname 可能包含中文域名。
        ascii_hostname = parsed.hostname.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        # 非法域名编码直接拒绝。
        raise CrawlBlockedURLError("URL 主机名编码非法", details={"url": raw_url}) from exc
    # 端口由 urlsplit 的 port 属性验证；非法端口会抛 ValueError。
    try:
        # 读取端口以触发校验。
        port = parsed.port
    except ValueError as exc:
        # 例如 :99999 属于非法端口。
        raise CrawlBlockedURLError("URL 端口非法", details={"url": raw_url}) from exc
    # 重建 netloc，IPv6 地址需要方括号。
    if ":" in ascii_hostname and not ascii_hostname.startswith("["):
        # IPv6 主机必须用 [] 包裹。
        netloc = f"[{ascii_hostname}]"
    else:
        # 普通域名直接使用。
        netloc = ascii_hostname
    # 只有显式端口才写入 netloc。
    if port is not None:
        # 拼接端口。
        netloc = f"{netloc}:{port}"
    # 路径为空时补 /，很多站点对空路径处理不一致。
    path = parsed.path or "/"
    # 去掉 fragment，片段只在浏览器端生效，对 HTTP 请求无意义。
    normalized = urlunsplit((parsed.scheme.lower(), netloc, path, parsed.query, ""))
    # 返回规范化 URL。
    return normalized


class URLSafetyValidator:
    """校验 URL 是否指向公网地址，并缓存 DNS 结果。"""

    def __init__(self, *, allow_private_network: bool = False, cache_seconds: int = 60) -> None:
        """保存安全策略。"""

        # 测试本地服务器时需要允许私网。
        self.allow_private_network = allow_private_network
        # DNS 缓存有效期，降低每个请求都解析域名的开销。
        self.cache_seconds = cache_seconds
        # 缓存结构：hostname -> (过期时间, IP 列表)。
        self._dns_cache: dict[str, tuple[float, list[str]]] = {}

    async def validate(self, url: str) -> None:
        """规范化由调用方负责，这里验证 DNS 解析结果全部是公网 IP。"""

        # 解析主机名。
        hostname = urlsplit(url).hostname
        # 理论上前面已经校验过，这里再做防御性判断。
        if not hostname:
            # 没有主机名直接拒绝。
            raise CrawlBlockedURLError("URL 缺少主机名", details={"url": url})
        # 测试环境允许私网时，不解析也不阻断。
        if self.allow_private_network:
            # 直接返回。
            return
        # 本地域名无需 DNS 就应该拒绝。
        lowered = hostname.lower()
        # localhost、.local、.internal 常指向本机或内网。
        if (
            lowered == "localhost"
            or lowered.endswith(".local")
            or lowered.endswith(".internal")
            or lowered.endswith(".localhost")
        ):
            # 抛出 SSRF 错误。
            raise CrawlBlockedURLError(
                "禁止访问本机或内网域名",
                details={"url": url, "hostname": hostname},
            )
        # 获取解析后的 IP 列表。
        addresses = await self._resolve(hostname)
        # 只要任一解析结果不是公网地址就拒绝，防止 DNS 轮询绕过。
        for address in addresses:
            # 转成 ipaddress 对象。
            ip = ipaddress.ip_address(address)
            # is_global 为 False 覆盖私网、回环、链路本地、保留地址等。
            if not ip.is_global:
                # 返回命中的具体 IP，便于调试。
                raise CrawlBlockedURLError(
                    "禁止访问非公网 IP 地址",
                    details={"url": url, "hostname": hostname, "ip": address},
                )

    async def _resolve(self, hostname: str) -> list[str]:
        """异步解析 DNS，并缓存 60 秒。"""

        # 当前时间用于判断缓存是否过期。
        now = time.monotonic()
        # 读取缓存。
        cached = self._dns_cache.get(hostname)
        # 缓存存在且未过期时直接复用。
        if cached and cached[0] > now:
            # 返回缓存 IP 列表副本。
            return list(cached[1])
        # 如果 hostname 本身就是 IP，则不需要 DNS。
        try:
            # 直接解析 IP 字符串。
            ipaddress.ip_address(hostname)
            # IP 地址作为唯一结果。
            addresses = [hostname]
        except ValueError:
            # 非 IP 域名通过 getaddrinfo 查询。
            try:
                # to_thread 避免阻塞事件循环。
                infos = await asyncio.to_thread(
                    socket.getaddrinfo,
                    hostname,
                    None,
                    type=socket.SOCK_STREAM,
                )
            except socket.gaierror as exc:
                # DNS 失败属于网络问题，交给爬虫层统一转换为可重试错误。
                raise CrawlBlockedURLError(
                    "DNS 解析失败",
                    details={"hostname": hostname, "reason": str(exc)},
                ) from exc
            # 提取并去重 IP 地址。
            addresses = sorted({str(info[4][0]) for info in infos})
        # 空结果无法继续连接。
        if not addresses:
            # 抛出明确错误。
            raise CrawlBlockedURLError(
                "DNS 未返回可用地址",
                details={"hostname": hostname},
            )
        # 写入缓存，保存过期时刻。
        self._dns_cache[hostname] = (now + self.cache_seconds, addresses)
        # 返回地址列表。
        return addresses


def resolve_redirect(current_url: str, location: str) -> str:
    """把 Location 响应头转换成下一跳绝对 URL。"""

    # 空 Location 无法跳转。
    if not location.strip():
        # 使用爬虫错误表达无效重定向。
        raise CrawlBlockedURLError("重定向缺少 Location 响应头", details={"url": current_url})
    # urljoin 正确处理相对路径和协议相对地址。
    next_url = urljoin(current_url, location.strip())
    # 再经过规范化，确保协议和主机名合法。
    return normalize_url(next_url)


def is_probably_url(value: str) -> bool:
    """轻量判断字符串是否像 URL，供提示词和测试使用。"""

    # 匹配常见域名或协议开头。
    return bool(re.match(r"^(https?://|//)?[\w.-]+\.[a-zA-Z]{2,}(/|$)", value.strip()))

