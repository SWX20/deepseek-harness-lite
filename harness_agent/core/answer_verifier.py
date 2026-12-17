"""答案复核与链接验活策略。

这里承载链接提取、失败链接清理、补写可用来源，以及工具型答案的事实核验。
Agent 只调用这些函数，不再保留重复实现，也不得反向回调 Agent 的方法。
"""

import asyncio
import re
import time
from typing import Any
from urllib.parse import urlsplit

from loguru import logger

from harness_agent.core.context_compactor import compact_earlier_tool_batches, compact_tool_output, context_size
from harness_agent.core.schemas import ChatMessage, ModelRequest, TokenUsage
from harness_agent.core.session import AgentSession
from harness_agent.core.tracing import TraceRecorder


_URL_PATTERN = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[@!$&'()*+,;=%]+")
_MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)")
_URL_TRAILING = ".,;:!?，。；：！？)]}）】"


def _normalize_answer_url(raw_url: str) -> str:
    """去掉模型写作时粘在 URL 末尾的标点。"""

    return raw_url.rstrip(_URL_TRAILING)


def _extract_answer_urls(answer: str) -> list[str]:
    """提取回答里所有 HTTP(S) 链接，保持首次出现顺序并去重。"""

    urls: list[str] = []
    for match in _MARKDOWN_LINK_PATTERN.finditer(answer):
        urls.append(_normalize_answer_url(match.group(2)))
    for match in _URL_PATTERN.finditer(answer):
        urls.append(_normalize_answer_url(match.group(0)))
    return list(dict.fromkeys(url for url in urls if url))


def _link_is_working(url: str, results: dict[str, Any]) -> bool:
    """只有明确返回可访问状态的链接才保留。"""

    result = results.get(url)
    return bool(result is not None and getattr(result, "ok", False))


def _remove_failed_links(answer: str, results: dict[str, Any]) -> str:
    """从 Markdown 链接和裸 URL 中移除不可访问地址。"""

    def replace_markdown(match: re.Match[str]) -> str:
        url = _normalize_answer_url(match.group(2))
        if _link_is_working(url, results):
            return match.group(0)
        return f"{match.group(1).strip()}（原链接无法访问）"

    def replace_bare(match: re.Match[str]) -> str:
        url = _normalize_answer_url(match.group(0))
        if _link_is_working(url, results):
            return match.group(0)
        return "（原链接无法访问）"

    without_markdown_failures = _MARKDOWN_LINK_PATTERN.sub(replace_markdown, answer)
    cleaned = _URL_PATTERN.sub(replace_bare, without_markdown_failures)
    cleaned = cleaned.replace("来源：（原链接无法访问）", "来源：原链接无法访问")
    lines: list[str] = []
    for line in cleaned.splitlines():
        if (
            line.strip() == "（原链接无法访问）"
            and lines
            and lines[-1].strip() == line.strip()
        ):
            continue
        lines.append(line)
    return "\n".join(lines)


def _collect_source_candidates(session: AgentSession) -> list[tuple[str, str]]:
    """从已执行的工具结果收集可补写的来源，优先已经读取过的页面。"""

    trusted: list[tuple[str, str]] = []
    untrusted: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(url_value: object, title_value: object, *, is_trusted: bool) -> None:
        if not isinstance(url_value, str):
            return
        url = _normalize_answer_url(url_value.strip())
        if not url.startswith(("http://", "https://")) or url in seen:
            return
        title = re.sub(r"\s+", " ", str(title_value or "")).strip()[:100]
        seen.add(url)
        target = trusted if is_trusted else untrusted
        target.append((url, title))

    for record in session.tool_history:
        if not record.success:
            continue
        data = record.structured_data
        prefetched_pages = data.get("prefetched_pages")
        if isinstance(prefetched_pages, list):
            for page in prefetched_pages:
                if isinstance(page, dict):
                    add(page.get("url"), page.get("title"), is_trusted=True)
        add(data.get("final_url"), data.get("title"), is_trusted=True)
        search_results = data.get("results")
        if isinstance(search_results, list):
            for result in search_results:
                if isinstance(result, dict):
                    add(result.get("url"), result.get("title"), is_trusted=False)
    return [*trusted, *untrusted]


async def ensure_working_links(
    agent: Any,
    *,
    session: AgentSession,
    answer: str,
    tracer: TraceRecorder,
) -> str:
    """验证最终回答中的链接，并在缺少可用来源时补充已验证地址。"""

    checker = agent.services.get("link_checker")
    check_many = getattr(checker, "check_many", None)
    if not callable(check_many):
        return answer

    urls = _extract_answer_urls(answer)
    if not urls and not session.tool_history:
        return answer
    try:
        results = await check_many(urls) if urls else {}
    except Exception as exc:
        logger.warning("链接可用性检查失败，保留原回答: {}", exc)
        await tracer.emit("agent.links.failed", message=str(exc))
        return answer

    cleaned = _remove_failed_links(answer, results)
    working = [url for url in urls if _link_is_working(url, results)]
    failed = [url for url in urls if not _link_is_working(url, results)]
    appended = 0

    if not working and session.tool_history:
        candidates = [
            (url, title)
            for url, title in _collect_source_candidates(session)
            if url not in results
        ][:8]
        candidate_results: dict[str, Any] = {}
        if candidates:
            try:
                candidate_results = await check_many(
                    [url for url, _title in candidates]
                )
            except Exception as exc:
                logger.warning("补充来源链接检查失败: {}", exc)
                await tracer.emit("agent.links.failed", message=str(exc))
        working_sources = [
            (url, title)
            for url, title in candidates
            if _link_is_working(url, candidate_results)
        ][:3]
        if working_sources:
            lines = ["可访问来源："]
            for index, (url, title) in enumerate(working_sources, start=1):
                host = urlsplit(url).hostname or "来源"
                lines.append(f"{index}. {title or host} — {url}")
            cleaned = f"{cleaned.rstrip()}\n\n" + "\n".join(lines)
            appended = len(working_sources)

    await tracer.emit(
        "agent.links.checked",
        total=len(urls),
        ok=len(working),
        failed=len(failed),
        removed=len(failed),
        appended=appended,
    )
    return cleaned.strip()


def verification_context(agent: Any, session: AgentSession) -> list[ChatMessage]:
    """为核验阶段构造独立的紧凑上下文，避免重复发送完整搜索历史。"""

    budget = min(agent.config.max_context_chars, 22_000)
    messages = [message.model_copy(deep=True) for message in session.messages]
    compact_earlier_tool_batches(messages, max_context_chars=budget)
    excess = context_size(messages) - budget
    if excess <= 0:
        return messages

    tool_indices = [
        index for index, message in enumerate(messages) if message.role == "tool"
    ]
    if not tool_indices:
        return messages
    latest_tool = tool_indices[-1]
    for index in tool_indices:
        if excess <= 0:
            break
        content = messages[index].content or ""
        min_keep = 5_000 if index == latest_tool else 1_200
        if len(content) <= min_keep:
            continue
        target_len = max(min_keep, len(content) - excess)
        compacted = compact_tool_output(content, target_len)
        if len(compacted) >= len(content):
            continue
        messages[index] = messages[index].model_copy(update={"content": compacted})
        excess -= len(content) - len(compacted)
    return messages


async def verify_answer(
    agent: Any,
    *,
    session: AgentSession,
    draft: str,
    tracer: TraceRecorder,
    deadline: float | None = None,
) -> str:
    """对工具型回答做一次保守的事实核验，失败时保留原答案。"""

    await tracer.emit("agent.verification.started", draft_chars=len(draft))
    verification_messages = verification_context(agent, session)
    await tracer.emit(
        "agent.verification.context_compacted",
        original_chars=context_size(session.messages),
        verification_chars=context_size(verification_messages),
    )
    instruction = ChatMessage(
        role="user",
        content=(
            "请对最新问题和上面的回答做一次事实核验与答题契约核对。"
            "先列出最新问题中明确要求的对象、属性、字段、时间口径和格式，再逐项核对"
            "当前对话中的全部工具结果（包括排名靠后的搜索条目与当事人一手表述）：\n"
            "1. 若问题只要求一个事实或简短回答，首句必须先给该唯一主答案，并按题目要求删除依据、URL、候选对比、长表格和推导过程；不得为了保留原结构而输出额外内容；\n"
            "2. 每个要求字段都必须直接给出证据支持的标准值；来源中的状态、过程或口语描述可以作为限定，但不能替代标准值；\n"
            "3. 若问题涉及复合说法的最早提出者，先判断问的是完整组合还是单个子概念，按对应范围建立实体、首发日期和原文覆盖度候选表；纠正用传播量或“带火”叙事选错主实体的问题；\n"
            "4. 若问题涉及“最早/首次/截止某日”，严格对照工具结果中的日期与先后关系，纠正时间线倒置；\n"
            "5. 若草稿只采信单篇二手转述里的相似缩写、院校名、机构或数据，而忽略了本人一手表述、官方原文或多篇独立来源指向的不同事实，必须予以修正；\n"
            "6. 删除或标注“未核实”缺少工具依据的陈述，不遗漏题目明确要求的字段；"
            "不要新增任何 URL 或替换题目要求保留的有效来源；"
            "保持精简，篇幅与原回答相当，切勿长篇扩写。"
            "没有需要修改的地方就原样返回回答正文。只输出最终答案，不要解释核验过程。"
        ),
    )
    request = ModelRequest(
        messages=[
            *verification_messages,
            ChatMessage(role="assistant", content=draft),
            instruction,
        ],
        tools=[],
        temperature=agent.config.temperature,
        max_tokens=agent.config.max_tokens,
        stream=False,
    )
    session.model_calls += 1
    await tracer.emit(
        "model.prompt",
        iteration=session.model_calls,
        model=agent.adapter.model_name,
        messages=[message.model_dump(mode="json") for message in request.messages],
        tools=[],
        verification=True,
    )
    try:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            verify_timeout = min(60.0, max(10.0, remaining - 2.0))
            response = await asyncio.wait_for(
                agent.adapter.complete(request),
                timeout=verify_timeout,
            )
        else:
            response = await agent.adapter.complete(request)
    except Exception as exc:
        logger.warning("事实核验失败，保留原始回答: {}", exc)
        await tracer.emit("agent.verification.failed", message=str(exc))
        await tracer.emit(
            "model.response",
            iteration=session.model_calls,
            content=draft,
            tool_calls=[],
            finish_reason="stop",
            usage=TokenUsage().model_dump(mode="json"),
            streamed=False,
            verification=True,
            fallback=True,
        )
        return draft
    revised = (
        response.content.strip()
        if response.content and response.content.strip()
        else draft
    )
    await tracer.emit(
        "model.response",
        iteration=session.model_calls,
        content=revised,
        tool_calls=[],
        finish_reason=response.finish_reason,
        usage=response.usage.model_dump(mode="json"),
        streamed=False,
        verification=True,
    )
    await tracer.emit(
        "agent.verification.completed",
        revised=revised != draft,
        revised_chars=len(revised),
    )
    return revised
