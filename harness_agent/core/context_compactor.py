"""Agent 上下文估算与裁剪策略。"""

import re

from harness_agent.core.schemas import ChatMessage
from harness_agent.core.session import AgentSession
from harness_agent.core.tracing import image_data_url_context_cost, redact_data_urls


VISUAL_MESSAGE_PREFIX = "![网页图片]("


def _is_visual_user_message(message: ChatMessage) -> bool:
    """视觉补充消息属于当前工具结果的一部分，不应作为历史对话轮次边界。"""

    return bool(message.role == "user" and (message.content or "").startswith(VISUAL_MESSAGE_PREFIX))


def compact_websearch_output(content: str, max_chars: int) -> str:
    """结构化折叠 websearch 输出，保留条目标题、日期和来源链接。"""

    if len(content) <= max_chars:
        return content

    prefetch_marker = "\n\n深层正文摘录"
    without_prefetch = content
    if prefetch_marker in content:
        head, _tail = content.split(prefetch_marker, 1)
        candidate = head.rstrip() + "\n\n[较早预读正文已折叠]"
        if len(candidate) <= max_chars:
            return candidate
        without_prefetch = candidate

    lines = without_prefetch.splitlines()
    item_start_re = re.compile(r"^\d+\.\s+")
    header_lines: list[str] = []
    items: list[list[str]] = []
    footer_lines: list[str] = []
    current_item: list[str] | None = None
    for line in lines:
        if item_start_re.match(line):
            if current_item is not None:
                items.append(current_item)
            current_item = [line]
        elif current_item is not None:
            if line.startswith(("   摘要：", "   发布日期：", "   来源：", "   ")):
                current_item.append(line)
            else:
                items.append(current_item)
                current_item = None
                footer_lines.append(line)
        elif items:
            footer_lines.append(line)
        else:
            header_lines.append(line)
    if current_item is not None:
        items.append(current_item)

    if not items:
        suffix = "\n...[较早工具输出已裁剪以控制上下文长度]"
        keep = max(200, max_chars - len(suffix))
        return content[:keep].rstrip() + suffix

    parsed_items: list[tuple[str, str, list[str]]] = []
    skeleton_chars = sum(len(line) + 1 for line in header_lines) + sum(
        len(line) + 1 for line in footer_lines
    )
    for item_lines in items:
        title_line = item_lines[0]
        summary_text = ""
        extra_lines: list[str] = []
        for extra in item_lines[1:]:
            if extra.startswith("   摘要："):
                summary_text = extra[len("   摘要：") :]
            else:
                extra_lines.append(extra)
        skeleton_chars += len(title_line) + len("   摘要：\n") + 2
        skeleton_chars += sum(len(line) + 1 for line in extra_lines)
        parsed_items.append((title_line, summary_text, extra_lines))

    notice = "[较早搜索摘要已压缩，保留全部条目标题与来源链接]"
    available_for_summaries = max(0, max_chars - skeleton_chars - len(notice) - 4)
    per_item_summary = max(180, available_for_summaries // len(parsed_items))

    rebuilt_lines: list[str] = list(header_lines)
    for title_line, summary_text, extra_lines in parsed_items:
        rebuilt_lines.append(title_line)
        if summary_text:
            short_summary = summary_text[:per_item_summary].rstrip()
            if len(summary_text) > per_item_summary:
                short_summary += "…"
            rebuilt_lines.append(f"   摘要：{short_summary}")
        rebuilt_lines.extend(extra_lines)
    rebuilt_lines.extend(footer_lines)
    rebuilt_lines.append(notice)
    return "\n".join(rebuilt_lines)


def compact_tool_output(content: str, max_chars: int) -> str:
    """按工具输出类型选择结构化或前缀折叠策略。"""

    if len(content) <= max_chars:
        return content
    if content.startswith("搜索关键词："):
        return compact_websearch_output(content, max_chars)
    suffix = "\n...[较早工具输出已裁剪以控制上下文长度]"
    keep = max(200, max_chars - len(suffix))
    if len(content) <= keep + len(suffix):
        return content
    return content[:keep].rstrip() + suffix


def compact_earlier_tool_batches(
    messages: list[ChatMessage],
    *,
    max_context_chars: int,
) -> None:
    """仅当当前上下文接近上限时折叠较早批次工具输出。"""

    if context_size(messages) <= int(max_context_chars * 0.75):
        return

    last_user = max(
        (
            index
            for index, message in enumerate(messages)
            if message.role == "user" and not _is_visual_user_message(message)
        ),
        default=-1,
    )
    batches: list[list[int]] = []
    cursor = last_user + 1
    while cursor < len(messages):
        message = messages[cursor]
        if message.role == "assistant" and message.tool_calls:
            cursor += 1
            batch: list[int] = []
            while cursor < len(messages) and messages[cursor].role == "tool":
                batch.append(cursor)
                cursor += 1
            if batch:
                batches.append(batch)
            continue
        cursor += 1

    if len(batches) < 2:
        return
    max_earlier_chars = max(1200, min(3500, max_context_chars // 4))
    for batch in batches[:-1]:
        for index in batch:
            content = messages[index].content or ""
            compacted = compact_tool_output(content, max_earlier_chars)
            if compacted != content:
                messages[index] = messages[index].model_copy(
                    update={"content": compacted}
                )


def trim_context(session: AgentSession, *, max_context_chars: int) -> int:
    """压缩较早工具批次并按完整轮次与工具长度裁剪上下文。"""

    compact_earlier_tool_batches(
        session.messages,
        max_context_chars=max_context_chars,
    )
    messages = session.messages
    if context_size(messages) <= max_context_chars:
        return 0
    user_indices = [
        position
        for position, message in enumerate(messages)
        if message.role == "user" and not _is_visual_user_message(message)
    ]
    if not user_indices:
        return 0
    head = messages[: user_indices[0]]
    turns = [
        (
            start,
            user_indices[position + 1]
            if position + 1 < len(user_indices)
            else len(messages),
        )
        for position, start in enumerate(user_indices)
    ]
    keep_from = len(turns) - 1
    while keep_from > 0:
        candidate = head + [
            message
            for start, end in turns[keep_from - 1 :]
            for message in messages[start:end]
        ]
        if context_size(candidate) > max_context_chars:
            break
        keep_from -= 1
    kept = head + [
        message
        for start, end in turns[keep_from:]
        for message in messages[start:end]
    ]
    removed = len(messages) - len(kept)
    excess = context_size(kept) - max_context_chars
    if excess > 0:
        tool_indices = [
            index for index, message in enumerate(kept) if message.role == "tool"
        ]
        compaction_order = (
            [*tool_indices[:-1], *tool_indices[-1:]] if tool_indices else []
        )
        min_keep = 600
        for index in compaction_order:
            if excess <= 0:
                break
            content = kept[index].content or ""
            reducible = len(content) - min_keep
            if reducible <= 0:
                continue
            target_len = max(min_keep, len(content) - excess)
            compacted = compact_tool_output(content, target_len)
            if len(compacted) >= len(content):
                continue
            kept[index] = kept[index].model_copy(update={"content": compacted})
            excess -= len(content) - len(compacted)
    session.messages = kept
    return removed


def context_size(messages: list[ChatMessage]) -> int:
    """估算消息占用的字符预算。"""

    total = 0
    for message in messages:
        total += text_context_size(message.content or "")
        total += text_context_size(message.name or "")
        total += 32
        for call in message.tool_calls:
            total += text_context_size(call.raw_arguments)
            total += text_context_size(call.name)
            total += 32
    return total


def text_context_size(text: str) -> int:
    """按固定开销计入图片 data URL，其余文本按字符数估算。"""

    if not text:
        return 0
    redacted = redact_data_urls(text)
    return len(redacted) + image_data_url_context_cost(text)
