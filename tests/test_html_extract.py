"""HTML 清洗与 Markdown 转换测试。"""

# unittest 是标准库测试框架。
import unittest

# 被测函数。
from harness_agent.utils.html_extract import extract_focused_markdown, html_to_markdown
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

    def test_content_images_are_kept_and_decorative_images_filtered(self) -> None:
        """正文图表应转绝对 URL 保留，icon/avatar/1x1 像素图应被过滤。"""

        html = (
            "<html><head><title>图表页面</title></head><body>"
            "<article>"
            "<h1>公司营收分析</h1>"
            "<p>下面这张图展示了公司过去三年的收入增长情况，需要结合图表解读后续问题。</p>"
            '<img src="/charts/revenue.png" alt="营收趋势图">'
            '<img class="icon avatar" src="/avatars/me.png" width="1" height="1" alt="头像">'
            '<img class="logo" src="/images/logo.png" alt="公司 Logo">'
            '<img class="spacer" src="/images/spacer.gif">'
            "<p>这是图表之后的正文段落，足以让提取器把当前 article 判定为有效正文区域。</p>"
            "</article></body></html>"
        )

        result = html_to_markdown(html, base_url="https://example.com/report/")

        self.assertEqual(len(result.images), 1)
        self.assertEqual(result.images[0]["url"], "https://example.com/charts/revenue.png")
        self.assertEqual(result.images[0]["alt"], "营收趋势图")
        self.assertIn("![营收趋势图](https://example.com/charts/revenue.png)", result.markdown)
        self.assertNotIn("/avatars/me.png", result.markdown)
        self.assertNotIn("/images/logo.png", result.markdown)
        self.assertNotIn("/images/spacer.gif", result.markdown)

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

    def test_body_with_boilerplate_class_is_not_removed(self) -> None:
        """body 节点即使携带 header/menu 等类名，也不得把整页正文清空。"""

        html = (
            "<html><head><title>测试</title></head>"
            '<body class="has-header main-menu">'
            "<p>重要正文内容需要完整保留。</p>"
            "</body></html>"
        )
        result = html_to_markdown(html, base_url="https://example.com")
        self.assertIn("重要正文内容需要完整保留。", result.markdown)
        self.assertGreater(result.raw_text_length, 10)

    def test_head_title_only_page_extracts_empty_body(self) -> None:
        """仅含 title 而正文为空的空壳页，不应把 head/title 当成正文文本。"""

        html = (
            "<html><head><title>Resolution 3 (2022) - BIPM</title></head>"
            "<body><script>window.x=1;</script></body></html>"
        )
        result = html_to_markdown(html, base_url="https://example.com")
        self.assertEqual(result.title, "Resolution 3 (2022) - BIPM")
        self.assertEqual(result.markdown, "")
        self.assertEqual(result.raw_text_length, 0)

    def test_html_to_markdown_focus_extracts_matching_tail_section(self) -> None:
        """提供焦点词时，应优先截取长网页末尾匹配的表格并保留开头概览与上下邻段。"""

        filler = "\n\n".join(f"<p>第 {i} 段背景说明与常规业务陈述内容。</p>" for i in range(1, 60))
        html = (
            "<html><head><title>2026 中期报告</title></head><body>"
            "<article><h1>公司 2026 年中期业绩</h1>"
            "<p>报告期间：截至 2026 年 6 月 30 日止六个月（单位：千美元）。</p>"
            f"{filler}"
            "<p>非国际财务报告准则调节表如下：</p>"
            "<p>上市开支为 5,733 千美元，上年同期为 2,943 千美元。</p>"
            "<p>经调整净亏损为 293,031 千美元。</p>"
            "</article></body></html>"
        )
        result = html_to_markdown(
            html,
            base_url="https://example.com",
            max_chars=1200,
            focus="上市开支 5733 千美元",
        )
        self.assertTrue(result.truncated)
        self.assertIn("截至 2026 年 6 月 30 日止六个月", result.markdown)
        self.assertIn("5,733 千美元", result.markdown)
        self.assertIn("非国际财务报告准则调节表", result.markdown)
        self.assertIn("已按焦点关键词截取相关片段", result.markdown)

    def test_extract_focused_markdown_handles_single_giant_block_and_miss(self) -> None:
        """无空行超长文本块应可定位窗口，未命中焦点词时应优雅回退前缀并给出提示。"""

        giant = ("前面是冗长的业务介绍。" * 80) + "关键指标：Listing expenses 5,733 thousand USD。" + ("后面是附录说明。" * 80)
        hit_text, hit_truncated = extract_focused_markdown(giant, "Listing expenses", 900)
        self.assertTrue(hit_truncated)
        self.assertIn("5,733 thousand USD", hit_text)
        self.assertIn("已按焦点关键词截取相关片段", hit_text)

        miss_text, miss_truncated = extract_focused_markdown(giant, "不存在的关键词", 900)
        self.assertTrue(miss_truncated)
        self.assertIn("未在全文匹配到焦点词", miss_text)
        self.assertIn("前面是冗长的业务介绍", miss_text)


if __name__ == "__main__":
    # 支持直接运行单文件测试。
    unittest.main()

