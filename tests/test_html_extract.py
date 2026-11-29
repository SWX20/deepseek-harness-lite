"""HTML 清洗与 Markdown 转换测试。"""

# unittest 是标准库测试框架。
import unittest

# 被测函数。
from harness_agent.utils.html_extract import html_to_markdown
# 测试页面。
from tests.helpers import ARTICLE_HTML


class HTMLExtractTests(unittest.TestCase):
    """验证正文提取不会混入导航和广告。"""

    def test_clean_article_and_convert_markdown(self) -> None:
        """article 正文被保留，nav/footer/ad/sidebar 被删除。"""

        # 执行转换。
        result = html_to_markdown(
            ARTICLE_HTML,
            base_url="https://example.com/post/1",
            max_chars=12000,
        )
        # 标题来自 head meta。
        self.assertEqual(result.title, "测试文章标题")
        # 描述正确提取。
        self.assertEqual(result.description, "这是一篇用于测试的页面")
        # 正文包含主标题。
        self.assertIn("Agent 工程实践", result.markdown)
        # 加粗被转换。
        self.assertIn("**重点内容**", result.markdown)
        # 相对链接被转换为绝对链接。
        self.assertIn("(https://example.com/detail)", result.markdown)
        # 导航文案不应出现在正文中。
        self.assertNotIn("导航链接", result.markdown)
        # 广告文案不应出现在正文中。
        self.assertNotIn("立即购买", result.markdown)
        # 侧边栏不应出现。
        self.assertNotIn("推荐阅读", result.markdown)
        # footer 不应出现。
        self.assertNotIn("版权所有", result.markdown)
        # 代码块保留。
        self.assertIn('print("hello")', result.markdown)

    def test_truncate_markdown(self) -> None:
        """超长正文按字符上限截断并添加标记。"""

        # 生成明显超过上限的段落。
        long_html = "<article><p>" + ("长文本" * 3000) + "</p></article>"
        # 限制为 1000 字符。
        result = html_to_markdown(long_html, base_url="https://example.com", max_chars=1000)
        # truncated 必须为真。
        self.assertTrue(result.truncated)
        # 截断标记必须存在。
        self.assertIn("[正文已截断]", result.markdown)
        # 输出长度不会远超限制。
        self.assertLess(len(result.markdown), 1100)


if __name__ == "__main__":
    # 支持直接运行单文件测试。
    unittest.main()

