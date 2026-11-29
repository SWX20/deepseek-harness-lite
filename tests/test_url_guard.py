"""URL 规范化与 SSRF 防护测试。"""

# unittest 标准库。
import unittest

# 被测异常和函数。
from harness_agent.core.exceptions import CrawlBlockedURLError
from harness_agent.utils.url_guard import URLSafetyValidator, normalize_url


class URLGuardTests(unittest.IsolatedAsyncioTestCase):
    """验证短链接补协议和危险协议拦截。"""

    def test_normalize_short_url(self) -> None:
        """没有协议的域名自动补 https。"""

        # 用户示例中的短链接。
        self.assertEqual(
            normalize_url("shturl.cc/ogLMN"),
            "https://shturl.cc/ogLMN",
        )

    def test_reject_file_scheme(self) -> None:
        """file 协议必须被拒绝。"""

        # 期望抛出专用异常。
        with self.assertRaises(CrawlBlockedURLError):
            # 本地文件读取是典型 SSRF/LFI 风险。
            normalize_url("file:///etc/passwd")

    def test_reject_embedded_credentials(self) -> None:
        """带用户名的伪 URL 必须拒绝。"""

        # 这种形式可能隐藏真实主机。
        with self.assertRaises(CrawlBlockedURLError):
            # 解析后会看到 hostname 是 127.0.0.1。
            normalize_url("http://example.com@127.0.0.1/")

    async def test_private_network_blocked_by_default(self) -> None:
        """默认策略拒绝 127.0.0.1。"""

        # 创建默认安全校验器。
        validator = URLSafetyValidator(allow_private_network=False)
        # 回环 IP 应被拦截。
        with self.assertRaises(CrawlBlockedURLError):
            # 直接验证。
            await validator.validate("http://127.0.0.1:8080/")


if __name__ == "__main__":
    # 直接运行。
    unittest.main()

