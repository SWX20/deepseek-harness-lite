"""HTML 正文提取与 Markdown 转换。

实现使用 Python 标准库 HTMLParser 构建轻量 DOM，不依赖 lxml。流程是：
解析 DOM -> 移除非正文节点 -> 选择 article/main/body -> 递归渲染 Markdown。
"""

# HTMLParser 是标准库的容错 HTML 解析器。
from html.parser import HTMLParser
# re 用于空白归一化和广告类名匹配。
import re
# urljoin 用于把相对链接转为绝对链接。
from urllib.parse import urljoin
# Any 表示属性字典的灵活类型。
from typing import Any

# Pydantic 用来约束提取结果。
from pydantic import BaseModel, Field


# HTML 空元素不需要入栈，遇到后立即结束。
VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}

# 这些标签整体丢弃，包括不可执行脚本、元信息头与典型页面框架。
BLOCKED_TAGS = {
    "head",
    "title",
    "script",
    "style",
    "noscript",
    "template",
    "iframe",
    "svg",
    "canvas",
    "form",
    "button",
    "input",
    "select",
    "textarea",
    "nav",
    "footer",
    "aside",
}

# 广告、导航、推荐等 class/id 的精确词元，避免误伤正文单词。
BOILERPLATE_TOKENS = {
    "ad",
    "ads",
    "advert",
    "advertisement",
    "advertising",
    "banner",
    "breadcrumb",
    "breadcrumbs",
    "cookie",
    "cookies",
    "comment",
    "comments",
    "footer",
    "header",
    "menu",
    "modal",
    "nav",
    "navbar",
    "navigation",
    "popup",
    "promo",
    "recommend",
    "recommendation",
    "related",
    "share",
    "sidebar",
    "social",
    "sponsor",
    "sponsored",
    "subscribe",
    "toolbar",
}


class _Node:
    """轻量 DOM 节点。"""

    __slots__ = ("tag", "attrs", "children", "parent")

    def __init__(
        self,
        tag: str,
        attrs: dict[str, str | None] | None = None,
        parent: "_Node | None" = None,
    ) -> None:
        """创建节点并保存标签、属性和父节点。"""

        # 标签统一小写，便于比较。
        self.tag = tag.lower()
        # HTMLParser 的属性是列表，这里转成字典。
        self.attrs = attrs or {}
        # 子节点既可以是 _Node，也可以是纯文本 str。
        self.children: list["_Node | str"] = []
        # 父指针用于调试和祖先判断。
        self.parent = parent


class _DOMParser(HTMLParser):
    """把 HTML 事件流构造成轻量节点树。"""

    def __init__(self) -> None:
        """初始化根节点和当前栈。"""

        # convert_charrefs=True 会自动解码 &amp; 等实体。
        super().__init__(convert_charrefs=True)
        # 虚拟根节点不参与输出。
        self.root = _Node("#document")
        # 当前解析位置从根开始。
        self.stack: list[_Node] = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """处理开始标签。"""

        # 属性列表转字典，重复属性保留最后一个。
        attributes = {key.lower(): value for key, value in attrs}
        # 创建节点并挂到当前父节点。
        node = _Node(tag, attributes, self.stack[-1])
        # 加入父节点子列表。
        self.stack[-1].children.append(node)
        # 非空元素入栈，后续内容成为它的子节点。
        if tag.lower() not in VOID_TAGS:
            # 更新当前解析位置。
            self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """处理 <tag /> 形式。"""

        # 自闭合标签只创建节点，不入栈。
        attributes = {key.lower(): value for key, value in attrs}
        # 创建节点并添加。
        node = _Node(tag, attributes, self.stack[-1])
        # 完成挂载。
        self.stack[-1].children.append(node)

    def handle_endtag(self, tag: str) -> None:
        """处理结束标签，容错关闭到最近匹配节点。"""

        # 转小写比较。
        lowered = tag.lower()
        # 从栈顶向下寻找同名标签。
        for index in range(len(self.stack) - 1, 0, -1):
            # 找到匹配项。
            if self.stack[index].tag == lowered:
                # 截断到匹配项之前，等价于关闭该标签及其未闭合子标签。
                del self.stack[index:]
                # 结束本次处理。
                return

    def handle_data(self, data: str) -> None:
        """处理文本节点。"""

        # 完全空白且父节点不是 pre 时可以不保留，但保留更利于后续规范化。
        if data:
            # 添加原始文本，后续渲染时统一清洗空白。
            self.stack[-1].children.append(data)


class ExtractedContent(BaseModel):
    """HTML 正文提取结果。"""

    # 页面标题。
    title: str = ""
    # meta description。
    description: str = ""
    # 清洗后的 Markdown 正文。
    markdown: str
    # 原始正文长度，便于判断是否为空页。
    raw_text_length: int = 0
    # 是否发生截断。
    truncated: bool = False
    # 正文区保留的关键图片，最多 8 张；每项包含 url、alt，可选尺寸信息。
    images: list[dict[str, Any]] = Field(default_factory=list)


def _attr(node: _Node, name: str) -> str:
    """安全读取字符串属性。"""

    # HTML 布尔属性值可能为 None，因此统一转成空字符串。
    return str(node.attrs.get(name) or "")


def _class_tokens(node: _Node) -> set[str]:
    """把 class 和 id 拆成小写词元。"""

    # 组合 class 与 id。
    raw = f"{_attr(node, 'class')} {_attr(node, 'id')}".lower()
    # 按非字母数字字符切分。
    return {token for token in re.split(r"[^a-z0-9\u4e00-\u9fff]+", raw) if token}


def _is_hidden(node: _Node) -> bool:
    """判断节点是否通过 hidden 属性或内联样式隐藏。"""

    # hidden 属性表示不展示。
    if "hidden" in node.attrs:
        # 隐藏内容不进入正文。
        return True
    # aria-hidden=true 通常用于装饰性内容。
    if _attr(node, "aria-hidden").lower() == "true":
        # 同样丢弃。
        return True
    # 读取内联样式并去掉空格。
    style = _attr(node, "style").lower().replace(" ", "")
    # display:none 和 visibility:hidden 都是常见隐藏方式。
    return "display:none" in style or "visibility:hidden" in style


def _is_decorative_image(node: _Node) -> bool:
    """过滤 icon、头像、Logo、spacer 和 1x1 像素图。"""

    if node.tag != "img":
        return False
    tokens = _class_tokens(node) | set(
        re.split(r"[^a-z0-9]+", (_attr(node, "alt") or "").lower())
    )
    if tokens & {
        "icon",
        "icons",
        "avatar",
        "logo",
        "spacer",
        "pixel",
        "pixelated",
    }:
        return True
    try:
        width = int(_attr(node, "width") or 0)
        height = int(_attr(node, "height") or 0)
    except ValueError:
        width = height = 0
    if width == 1 and height == 1:
        return True
    style = _attr(node, "style").lower().replace(" ", "")
    return "width:1px" in style and "height:1px" in style


def _should_remove(node: _Node) -> bool:
    """判断非根节点是否属于脚本、广告或页面导航。"""

    # 绝不删除顶层 html/body 容器，避免整个页面因 body 上的 header/menu 类名被清空。
    if node.tag in {"html", "body"}:
        return False
    # 标签黑名单优先级最高。
    if node.tag in BLOCKED_TAGS:
        # 整棵子树都不需要。
        return True
    if _is_decorative_image(node):
        return True
    # 隐藏节点不应作为正文。
    if _is_hidden(node):
        # 丢弃隐藏节点。
        return True
    # class/id 词元与广告词表有交集时丢弃。
    if _class_tokens(node) & BOILERPLATE_TOKENS:
        # 该规则能过滤 nav、sidebar、ad-container 等常见命名。
        return True
    # role=navigation/banner 也是语义化导航。
    return _attr(node, "role").lower() in {"navigation", "banner", "complementary"}


def _clean_tree(node: _Node, *, is_root: bool = False) -> None:
    """递归删除导航、广告和脚本节点。"""

    # 保留的 children 列表。
    kept: list[_Node | str] = []
    # 遍历当前节点内容。
    for child in node.children:
        # 文本节点直接保留。
        if isinstance(child, str):
            # 继续处理下一个。
            kept.append(child)
            continue
        # 非根节点命中过滤规则时跳过整棵子树。
        if not is_root and _should_remove(child):
            # 不加入保留列表。
            continue
        # 递归清理子节点。
        _clean_tree(child)
        # 保留清洗后的节点。
        kept.append(child)
    # 用清洗后的列表替换原 children。
    node.children = kept


def _iter_nodes(node: _Node):
    """深度优先遍历所有元素节点。"""

    # 当前节点可能是根或实际元素。
    if node.tag != "#document":
        # 产出当前节点。
        yield node
    # 继续递归元素子节点。
    for child in node.children:
        # 文本节点没有遍历价值。
        if isinstance(child, _Node):
            # yield from 保持深度优先。
            yield from _iter_nodes(child)


def _text_content(node: _Node) -> str:
    """提取节点内全部纯文本并合并空白。"""

    # 递归收集文本片段。
    fragments: list[str] = []
    # 遍历子节点。
    for child in node.children:
        # 文本直接加入。
        if isinstance(child, str):
            # 保留原始文本。
            fragments.append(child)
        else:
            # 元素递归提取。
            fragments.append(_text_content(child))
    # 使用空格连接并合并连续空白。
    return re.sub(r"\s+", " ", " ".join(fragments)).strip()


def _first_node(root: _Node, predicate) -> _Node | None:
    """返回第一个满足条件的节点。"""

    # 遍历所有元素。
    for node in _iter_nodes(root):
        # pred 返回真时立即返回。
        if predicate(node):
            # 找到目标。
            return node
    # 没有匹配项。
    return None


def _extract_meta(root: _Node) -> tuple[str, str]:
    """提取 title 和 meta description。"""

    # 默认空值。
    title = ""
    # 查找 title 标签。
    title_node = _first_node(root, lambda node: node.tag == "title")
    # 存在则提取文本。
    if title_node:
        # title 通常位于 head，但正文清洗不会删掉它。
        title = _text_content(title_node)
    # 遍历 meta 标签。
    description = ""
    # 优先描述顺序：description、og:description。
    description_candidates: dict[str, str] = {}
    # 查找全部 meta。
    for node in _iter_nodes(root):
        # 只处理 meta。
        if node.tag != "meta":
            # 跳过其他标签。
            continue
        # name/property 和 content 组合。
        meta_key = (_attr(node, "name") or _attr(node, "property")).lower()
        # 记录关心的键。
        if meta_key in {"description", "og:description"}:
            # 保存内容。
            description_candidates[meta_key] = _attr(node, "content").strip()
    # 按优先级取描述。
    description = (
        description_candidates.get("description")
        or description_candidates.get("og:description")
        or ""
    )
    # 返回标题和描述。
    return title, description


def _choose_content_root(root: _Node) -> _Node:
    """按 article、main、role=main、body 的优先级选择正文根。"""

    # 优先语义化 article。
    article = _first_node(root, lambda node: node.tag == "article")
    # 找到 article 且文本足够时使用。
    if article and len(_text_content(article)) >= 50:
        # 返回 article。
        return article
    # 其次 main 标签。
    main = _first_node(root, lambda node: node.tag == "main")
    # 文本太短时继续回退。
    if main and len(_text_content(main)) >= 50:
        # 返回 main。
        return main
    # 再次 role=main。
    role_main = _first_node(root, lambda node: _attr(node, "role").lower() == "main")
    # 检查正文长度。
    if role_main and len(_text_content(role_main)) >= 50:
        # 返回 role=main。
        return role_main
    # 最后使用 body。
    body = _first_node(root, lambda node: node.tag == "body")
    # 没有 body 的异常 HTML 使用虚拟根。
    return body or root


def _collapse_inline(text: str) -> str:
    """把行内文本的连续空白压成一个空格。"""

    # \s 同时覆盖换行、制表符和全角空格以外的常见空白。
    return re.sub(r"[ \t\r\n\f\v]+", " ", text)


def _resolve_href(base_url: str, href: str) -> str:
    """解析链接；脚本链接和空链接返回空字符串。"""

    # 去空格。
    value = href.strip()
    # 过滤不可点击协议。
    if not value or value.lower().startswith(("javascript:", "data:", "mailto:", "tel:")):
        # 返回空值表示不输出链接。
        return ""
    # 相对链接转绝对链接。
    return urljoin(base_url, value)


def _render_children(node: _Node, base_url: str, *, in_pre: bool = False) -> str:
    """递归渲染节点子内容。"""

    # 收集每个子节点的渲染结果。
    parts: list[str] = []
    # 逐个处理子节点。
    for child in node.children:
        # 文本节点根据父标签决定是否压缩空白。
        if isinstance(child, str):
            # pre 内保留原始空白，其他地方压缩为单空格。
            parts.append(child if in_pre else _collapse_inline(child))
            continue
        # 元素节点交给标签渲染函数。
        parts.append(_render_node(child, base_url, in_pre=in_pre))
    # 拼接结果。
    return "".join(parts)


def _render_node(node: _Node, base_url: str, *, in_pre: bool = False) -> str:
    """把一个 HTML 元素渲染成 Markdown 片段。"""

    # 读取标签名。
    tag = node.tag
    # br 直接换行。
    if tag == "br":
        # 保留 Markdown 硬换行。
        return "  \n"
    # hr 转分隔线。
    if tag == "hr":
        # 前后加空行。
        return "\n\n---\n\n"
    # 标题 1-6。
    if tag in {f"h{i}" for i in range(1, 7)}:
        # 计算级别。
        level = int(tag[1])
        # 提取纯文本并渲染。
        text = _collapse_inline(_text_content(node)).strip()
        # 空标题不输出。
        return f"\n\n{'#' * level} {text}\n\n" if text else ""
    # 段落和常见块级标签。
    if tag in {"p", "section", "div", "article", "main", "header"}:
        # 递归渲染子内容。
        content = _render_children(node, base_url, in_pre=in_pre).strip()
        # 空块不占空间。
        return f"\n\n{content}\n\n" if content else ""
    # 行内加粗。
    if tag in {"strong", "b"}:
        # 递归渲染后包裹 **。
        content = _render_children(node, base_url, in_pre=in_pre).strip()
        # 空内容不输出标记。
        return f"**{content}**" if content else ""
    # 行内斜体。
    if tag in {"em", "i"}:
        # 使用 * 包裹。
        content = _render_children(node, base_url, in_pre=in_pre).strip()
        # 返回结果。
        return f"*{content}*" if content else ""
    # 行内代码。
    if tag == "code" and not in_pre:
        # 读取原始文本，避免 Markdown 特殊字符被再次解析。
        content = _text_content(node).replace("`", "\\`")
        # 使用反引号包裹。
        return f"`{content}`" if content else ""
    # 代码块。
    if tag == "pre":
        # 查找内部 code 标签的 class，尝试提取语言名。
        content = _text_content_preserve(node)
        # 直接输出围栏代码块；语言信息无法可靠识别时留空。
        return f"\n\n```\n{content.strip()}\n```\n\n"
    # 超链接。
    if tag == "a":
        # 读取 href。
        href = _resolve_href(base_url, _attr(node, "href"))
        # 递归渲染链接文字。
        label = _render_children(node, base_url, in_pre=in_pre).strip()
        # 没有文本时退化为 URL。
        label = label or href
        # href 合法时输出 Markdown 链接。
        return f"[{label}]({href})" if href else label
    # 图片输出 alt 和绝对地址，不主动下载二进制。
    if tag == "img":
        # 相对 src 转绝对 URL。
        src = _resolve_href(base_url, _attr(node, "src"))
        # alt 为无障碍文本。
        alt = _attr(node, "alt").strip()
        # 无 src 时丢弃。
        return f"![{alt}]({src})" if src else ""
    # 无序列表。
    if tag == "ul":
        # 列表项逐行处理。
        return "\n\n" + _render_list(node, base_url, ordered=False) + "\n\n"
    # 有序列表。
    if tag == "ol":
        # 使用数字序号。
        return "\n\n" + _render_list(node, base_url, ordered=True) + "\n\n"
    # 引用块。
    if tag == "blockquote":
        # 递归渲染并给每行加 >。
        content = _render_children(node, base_url, in_pre=in_pre).strip()
        # splitlines 后逐行加前缀。
        quoted = "\n".join(f"> {line}" for line in content.splitlines() if line.strip())
        # 返回引用块。
        return f"\n\n{quoted}\n\n" if quoted else ""
    # 表格。
    if tag == "table":
        # 使用简单 Markdown 表格渲染。
        return "\n\n" + _render_table(node, base_url) + "\n\n"
    # 表格行和单元格通常由 table 处理；单独遇到时退化为文本。
    if tag in {"tr", "thead", "tbody", "tfoot", "td", "th"}:
        # 避免在 table 外产生重复内容。
        return ""
    # 其他标签继续渲染子内容。
    return _render_children(node, base_url, in_pre=in_pre)


def _text_content_preserve(node: _Node) -> str:
    """提取 pre 内容并保留空白。"""

    # 递归拼接原始文本。
    parts: list[str] = []
    # 处理子节点。
    for child in node.children:
        # 文本原样保留。
        if isinstance(child, str):
            # 加入结果。
            parts.append(child)
        else:
            # 元素继续递归。
            parts.append(_text_content_preserve(child))
    # 不做空白压缩。
    return "".join(parts)


def _render_list(node: _Node, base_url: str, *, ordered: bool) -> str:
    """渲染 ul/ol 的 li 子项。"""

    # 收集输出行。
    lines: list[str] = []
    # 当前序号。
    index = 0
    # 只处理直接 li 子节点。
    for child in node.children:
        # 跳过文本和嵌套列表容器之外的元素。
        if not isinstance(child, _Node) or child.tag != "li":
            # 继续搜索。
            continue
        # 序号从 1 开始。
        index += 1
        # 渲染 li 内部内容。
        content = _render_children(child, base_url).strip()
        # 压缩内部换行，列表项保持单行。
        content = re.sub(r"\s+", " ", content)
        # 选择编号前缀。
        prefix = f"{index}. " if ordered else "- "
        # 加入结果。
        lines.append(f"{prefix}{content}")
    # 用换行连接。
    return "\n".join(lines)


def _direct_children(node: _Node, tag: str) -> list[_Node]:
    """返回指定标签的直接子节点。"""

    # 过滤并保持顺序。
    return [
        child
        for child in node.children
        if isinstance(child, _Node) and child.tag == tag
    ]


def _render_table(node: _Node, base_url: str) -> str:
    """把简单 HTML 表格渲染成 Markdown 表格。"""

    # 收集所有行，兼容 thead/tbody 嵌套。
    rows: list[_Node] = []
    # 遍历表格内部节点。
    for child in _iter_nodes(node):
        # 只取 tr。
        if child.tag == "tr":
            # 加入行列表。
            rows.append(child)
    # 没有行时返回空。
    if not rows:
        # 空表格无意义。
        return ""
    # 渲染每一行的单元格文本。
    rendered_rows: list[list[str]] = []
    # 逐行处理。
    for row in rows:
        # th 和 td 都是单元格。
        cells = [
            child
            for child in row.children
            if isinstance(child, _Node) and child.tag in {"th", "td"}
        ]
        # 渲染每个单元格。
        rendered_rows.append(
            [
                re.sub(r"\s+", " ", _render_children(cell, base_url)).strip()
                for cell in cells
            ]
        )
    # 过滤全空行。
    rendered_rows = [row for row in rendered_rows if any(cell for cell in row)]
    # 仍然为空则返回。
    if not rendered_rows:
        # 无需输出。
        return ""
    # 表格列数取最大行长度。
    column_count = max(len(row) for row in rendered_rows)
    # 补齐短行。
    for row in rendered_rows:
        # 缺少的单元格补空字符串。
        row.extend([""] * (column_count - len(row)))
    # 第一行作为表头。
    header = rendered_rows[0]
    # 分隔行。
    separator = ["---"] * column_count
    # 其余行作为数据。
    body = rendered_rows[1:]
    # 生成 Markdown 行。
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(separator) + " |"]
    # 添加数据行。
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    # 返回表格文本。
    return "\n".join(lines)


def _extract_images(root: _Node, base_url: str) -> list[dict[str, Any]]:
    """收集正文区关键图片并转为绝对 URL，最多保留 8 张。"""

    images: list[dict[str, Any]] = []
    seen: set[str] = set()
    for node in _iter_nodes(root):
        if node.tag != "img":
            continue
        src = _resolve_href(base_url, _attr(node, "src"))
        if not src or not src.lower().startswith(("http://", "https://")):
            continue
        if src in seen:
            continue
        seen.add(src)
        item: dict[str, Any] = {
            "url": src,
            "alt": _attr(node, "alt").strip(),
        }
        try:
            width = int(_attr(node, "width") or 0)
            height = int(_attr(node, "height") or 0)
        except ValueError:
            width = height = 0
        if width > 0:
            item["width"] = width
        if height > 0:
            item["height"] = height
        images.append(item)
        if len(images) >= 8:
            break
    return images


def _normalize_markdown(markdown: str) -> str:
    """清理多余空行并保证段落间距稳定。"""

    # 行尾空格会影响某些 Markdown 渲染器，但两个空格代表硬换行，需要保留。
    lines = [line.rstrip() if not line.endswith("  ") else line for line in markdown.splitlines()]
    # 去掉连续三个以上空行。
    normalized = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    # 去掉首尾空白。
    return normalized.strip()


def _split_focus_terms(focus: str) -> list[str]:
    """把焦点查询拆分为去重关键词，优先保留有效词与数字。"""

    raw_terms = [
        term.strip()
        for term in re.split(r"[\s,，、;；|/\(\)（）\[\]【】\"'“”‘’]+", focus)
        if term.strip()
    ]
    preferred = [
        term
        for term in raw_terms
        if len(term) >= 2 or any(char.isdigit() for char in term)
    ]
    selected = preferred or raw_terms
    deduped: list[str] = []
    seen: set[str] = set()
    for term in selected:
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            deduped.append(term)
    return deduped


def _split_focus_blocks(markdown: str, max_chars: int) -> list[str]:
    """按段落拆块，并对过长的单一整块按行或滑窗细分以便精确定位。"""

    sub_block_limit = max(800, max_chars // 2)
    blocks: list[str] = []
    for raw_block in re.split(r"\n{2,}", markdown):
        block = raw_block.strip()
        if not block:
            continue
        if len(block) <= sub_block_limit:
            blocks.append(block)
            continue
        lines = block.splitlines()
        if len(lines) > 1:
            current_lines: list[str] = []
            current_len = 0
            for line in lines:
                line_len = len(line) + 1
                if current_lines and current_len + line_len > 800:
                    blocks.append("\n".join(current_lines))
                    current_lines = [line]
                    current_len = len(line)
                else:
                    current_lines.append(line)
                    current_len += line_len
            if current_lines:
                blocks.append("\n".join(current_lines))
            continue
        # 既无空行又无换行的超长文本（如压缩 PDF/JSON 行），按 800 字符滑窗切分。
        start = 0
        step = 600
        while start < len(block):
            blocks.append(block[start : start + 800])
            if start + 800 >= len(block):
                break
            start += step
    return blocks


def _prefix_truncate(markdown: str, max_chars: int) -> str:
    """按段落边界截取前缀，保留尽可能完整的开头语境。"""

    cut_at = markdown.rfind("\n\n", 0, max_chars)
    cut_at = cut_at if cut_at > max_chars * 0.7 else max_chars
    return markdown[:cut_at].rstrip()


def _head_overview(markdown: str, limit: int) -> str:
    """提取文档开头概览（标题、时间与单位口径），控制在预算范围内。"""

    if limit <= 0:
        return ""
    snippet = markdown[:limit]
    para_break = snippet.rfind("\n\n")
    if para_break > limit * 0.4:
        return snippet[:para_break].rstrip()
    line_break = snippet.rfind("\n")
    if line_break > limit * 0.4:
        return snippet[:line_break].rstrip()
    return snippet.rstrip()


def extract_focused_markdown(
    markdown: str,
    focus: str | None,
    max_chars: int,
) -> tuple[str, bool]:
    """按焦点关键词优先抽取匹配段落与相邻上下文；未传焦点或未超限时按前缀规则返回。"""

    if max_chars <= 0 or len(markdown) <= max_chars:
        return markdown, False

    focus_text = (focus or "").strip()
    if not focus_text:
        return _prefix_truncate(markdown, max_chars) + "\n\n[正文已截断]", True

    terms = _split_focus_terms(focus_text)
    if not terms:
        return _prefix_truncate(markdown, max_chars) + "\n\n[正文已截断]", True

    blocks = _split_focus_blocks(markdown, max_chars)
    if not blocks:
        return _prefix_truncate(markdown, max_chars) + "\n\n[正文已截断]", True

    lower_terms = [term.lower() for term in terms]
    scored_hits: list[tuple[int, int, int]] = []
    block_scores: dict[int, tuple[int, int]] = {}
    for index, block in enumerate(blocks):
        lowered = block.lower()
        distinct_hits = 0
        total_hits = 0
        for term in lower_terms:
            count = lowered.count(term)
            if count > 0:
                distinct_hits += 1
                total_hits += count
        if distinct_hits > 0:
            score = (distinct_hits, total_hits)
            block_scores[index] = score
            scored_hits.append((distinct_hits, total_hits, index))

    if not scored_hits:
        notice = f"（未在全文匹配到焦点词「{focus_text}」，以下返回页面开头正文）\n\n"
        body_budget = max(200, max_chars - len(notice) - 16)
        return notice + _prefix_truncate(markdown, body_budget) + "\n\n[正文已截断]", True

    # 按命中不同词数、总命中次数降序，同分时保留较靠前位置。
    scored_hits.sort(key=lambda item: (-item[0], -item[1], item[2]))

    overview = _head_overview(markdown, min(700, max_chars // 5))
    suffix = "\n\n[已按焦点关键词截取相关片段]"
    gap_marker_len = len("\n\n[...]\n\n")
    reserved = (len(overview) + gap_marker_len if overview else 0) + len(suffix)
    remaining_budget = max(300, max_chars - reserved)

    # 先收集候选块优先级（命中块及其紧邻上下块，以保留表头、单位或上下文）。
    priority_indices: list[int] = []
    seen_candidate: set[int] = set()
    for _distinct, _total, hit_idx in scored_hits:
        for candidate in (hit_idx, hit_idx - 1, hit_idx + 1):
            if 0 <= candidate < len(blocks) and candidate not in seen_candidate:
                seen_candidate.add(candidate)
                priority_indices.append(candidate)

    chosen: set[int] = set()
    used_chars = 0
    for idx in priority_indices:
        block_text = blocks[idx]
        addition = len(block_text) + (gap_marker_len if chosen else 0)
        if chosen and used_chars + addition > remaining_budget:
            continue
        if not chosen and len(block_text) > remaining_budget:
            # 单个最高分块仍大于剩余预算时，以首个命中关键词为中心截取窗口。
            block_lower = block_text.lower()
            positions = [
                pos
                for term in lower_terms
                if (pos := block_lower.find(term)) >= 0
            ]
            anchor = min(positions) if positions else 0
            half = max(120, remaining_budget // 2)
            win_start = max(0, anchor - half)
            win_end = min(len(block_text), win_start + remaining_budget)
            win_start = max(0, win_end - remaining_budget)
            window = block_text[win_start:win_end].strip()
            parts = [part for part in (overview, window) if part]
            joined = "\n\n[...]\n\n".join(parts)
            return joined + suffix, True
        chosen.add(idx)
        used_chars += addition

    ordered_indices = sorted(chosen)
    segments: list[str] = []
    prev_idx: int | None = None
    for idx in ordered_indices:
        if prev_idx is None:
            if idx > 0 and overview:
                segments.append(overview)
                segments.append("[...]")
        elif idx > prev_idx + 1:
            segments.append("[...]")
        segments.append(blocks[idx])
        prev_idx = idx

    return "\n\n".join(segments).rstrip() + suffix, True


def html_to_markdown(
    html: str,
    *,
    base_url: str,
    max_chars: int = 12000,
    focus: str | None = None,
) -> ExtractedContent:
    """HTML 转干净 Markdown 的主入口。"""

    # 空 HTML 直接返回空结果。
    if not html.strip():
        # 保持统一返回结构。
        return ExtractedContent(markdown="", raw_text_length=0)
    # 创建解析器。
    parser = _DOMParser()
    # feed 可能因极端畸形 HTML 抛错，调用方会捕获。
    parser.feed(html)
    # 显式关闭解析器。
    parser.close()
    # 先提取元信息，避免清洗 footer/header 后丢失 meta。
    title, description = _extract_meta(parser.root)
    # 清洗 DOM。
    _clean_tree(parser.root, is_root=True)
    # 选择正文根。
    content_root = _choose_content_root(parser.root)
    # 正文区图片统一转绝对 URL 并过滤装饰小图。
    images = _extract_images(content_root, base_url)
    # 渲染 Markdown。
    markdown = _render_node(content_root, base_url)
    # 规范化空行。
    markdown = _normalize_markdown(markdown)
    # 如果正文没有标题，可以把 h1 文本作为标题补充。
    if not title:
        # 查找 h1。
        h1 = _first_node(content_root, lambda node: node.tag == "h1")
        # 存在 h1 时使用。
        if h1:
            # 提取纯文本。
            title = _text_content(h1)
    # 原文长度用于反爬和空正文判断。
    raw_length = len(_text_content(content_root))
    # 超长内容按焦点窗口或前缀规则截断，控制模型上下文成本。
    markdown, truncated = extract_focused_markdown(markdown, focus, max_chars)
    # 返回校验后的结果对象。
    return ExtractedContent(
        # 页面标题。
        title=title.strip(),
        # 页面描述。
        description=description.strip(),
        # 清理后的正文。
        markdown=markdown,
        # 清洗前正文长度。
        raw_text_length=raw_length,
        # 截断标记。
        truncated=truncated,
        # 正文关键图片。
        images=images,
    )

