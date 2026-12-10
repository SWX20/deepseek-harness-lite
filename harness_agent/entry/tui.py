"""网页调研 Agent 的交互式终端入口。"""

import asyncio
import os
import re
import shutil
import sys
import unicodedata
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from harness_agent.bootstrap import Runtime, build_runtime_async
from harness_agent.config import load_settings
from harness_agent.core.tracing import TraceRecorder

_MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
_URL_PATTERN = re.compile(r"https?://[^\s<>\"'`]+")
_TRAILING_URL_PUNCTUATION = ".,;:!?，。；：！？)]}）】"


def _search_task_message(query: str) -> str:
    return (
        "请调用 websearch 搜索以下内容；如果问题较宽泛，请用 additional_queries "
        "补充最多 2 个不同角度的查询。综合比较来源后，如果摘要足以回答就直接作答；"
        "只有需要核验关键事实时，才调用 web_fetch 读取最相关的一条结果页面，最多尝试一次。"
        "不要猜测网址或连续抓取多个页面。如果抓取失败，请基于已有搜索结果回答，"
        "并说明原文未能读取。如果搜索本身也失败，请基于模型已有知识回答，"
        f"并明确说明未联网核实。查询：{query}"
    )


def _display_width(value: str) -> int:
    return sum(
        0
        if unicodedata.combining(char)
        else 2
        if unicodedata.east_asian_width(char) in {"F", "W"}
        else 1
        for char in value
    )


def _terminal_width() -> int:
    return max(32, min(shutil.get_terminal_size((88, 24)).columns, 100))


def _styled(value: str, color_code: str) -> str:
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return value
    return f"\033[{color_code}m{value}\033[0m"


def _wrap_display_text(value: str, width: int) -> list[str]:
    lines: list[str] = []
    for source_line in value.replace("\t", "    ").splitlines() or [""]:
        line = ""
        line_width = 0
        for char in source_line:
            char_width = _display_width(char)
            if line and line_width + char_width > width:
                split_at = line.rfind(" ")
                if split_at > 0:
                    lines.append(line[:split_at].rstrip())
                    line = line[split_at + 1 :]
                    line_width = _display_width(line)
                else:
                    lines.append(line)
                    line = ""
                    line_width = 0
            line += char
            line_width += char_width
        lines.append(line)
    return lines


def _prepare_terminal_links(value: str) -> tuple[str, dict[str, str]]:
    value = "".join(
        char
        for char in value
        if char in "\n\t" or unicodedata.category(char) != "Cc"
    )
    links: dict[str, str] = {}

    def replace_url(url: str) -> str:
        target = url.rstrip(_TRAILING_URL_PUNCTUATION)
        if not target:
            return url
        try:
            hostname = urlsplit(target).hostname
        except ValueError:
            hostname = None
        if not hostname:
            return target
        display_host = hostname.removeprefix("www.")
        if len(display_host) > 16:
            display_host = f"{display_host[:13]}…"
        label = f"[链接{len(links) + 1} · {display_host}]"
        links[label] = target
        return label + url[len(target) :]

    def replace_markdown_link(match: re.Match[str]) -> str:
        return replace_url(match.group(2))

    value = _MARKDOWN_LINK_PATTERN.sub(replace_markdown_link, value)
    value = _URL_PATTERN.sub(lambda match: replace_url(match.group()), value)
    return value, links


def _terminal_hyperlink(label: str, url: str) -> str:
    return f"\033]8;;{url}\033\\{label}\033]8;;\033\\"


def _box_top(title: str, width: int, color_code: str) -> str:
    heading = f"╭─ {title} "
    rule = "─" * max(1, width - _display_width(heading) - 1)
    return _styled(f"{heading}{rule}╮", color_code)


def _box_bottom(width: int, color_code: str) -> str:
    return _styled(f"╰{'─' * (width - 2)}╯", color_code)


_FACES = {
    "idle": "(o_o)",
    "think": "(o.O)",
    "search": "(o*O)",
    "read": "(o.o)",
    "success": "(^v^)",
    "error": "(x_x)",
}

_TONE_COLORS = {
    "idle": "38;5;117",
    "think": "38;5;245",
    "search": "38;5;208",
    "read": "38;5;117",
    "success": "38;5;114",
    "error": "38;5;203",
}

_MASCOT = {
    "idle": [
        "     *     ",
        " ╭───────╮ ",
        " │ o   o │ ",
        " │   ω   │ ",
        " ╰──┬─┬──╯ ",
        "    ╱ ╲    ",
    ],
    "think": [
        "     *     ",
        " ╭───────╮ ",
        " │ o   o │ ",
        " │   _   │ ",
        " ╰──┬─┬──╯ ",
        "    ╱ ╲    ",
    ],
    "search": [
        "     +     ",
        " ╭───────╮ ",
        " │ o   o │ ",
        " │   o   │ ",
        " ╰──┬─┬──╯ ",
        "    ╱ ╲    ",
    ],
    "read": [
        "     ◌     ",
        " ╭───────╮ ",
        " │ o   o │ ",
        " │   o   │ ",
        " ╰──┬─┬──╯ ",
        "    ╱ ╲    ",
    ],
    "success": [
        "     *     ",
        " ╭───────╮ ",
        " │ ^   ^ │ ",
        " │   v   │ ",
        " ╰──┬─┬──╯ ",
        "    ╱ ╲    ",
    ],
    "error": [
        "     !     ",
        " ╭───────╮ ",
        " │ x   x │ ",
        " │   ~   │ ",
        " ╰──┬─┬──╯ ",
        "    ╱ ╲    ",
    ],
}


def _mascot_lines(state: str = "idle") -> list[str]:
    """返回某个状态下的小机器人 ASCII 形象。"""

    return list(_MASCOT.get(state, _MASCOT["idle"]))


def _truncate_display(value: str, width: int) -> str:
    """按终端显示宽度截断文本，避免破坏边框。"""

    if _display_width(value) <= width:
        return value
    result = ""
    used = 0
    for char in value:
        char_width = _display_width(char)
        if used + char_width > max(0, width - 1):
            break
        result += char
        used += char_width
    return f"{result}…"


def _print_hero(model_label: str, preset: str, tools: list[str]) -> None:
    """打印带 DSH-01 小玩偶的启动面板。"""

    box_width = _terminal_width()
    inner_width = box_width - 4
    mascot = _mascot_lines("idle")
    info = [
        "DSH-01 已上线",
        f"模型  {model_label}",
        f"预设  {preset}",
        f"工具  {' · '.join(tools)}",
        "输入问题开始，或输入 /help 查看命令",
    ]
    mascot_width = max(_display_width(line) for line in mascot)
    rows: list[tuple[str, str]] = []
    if inner_width >= mascot_width + 30:
        for index in range(max(len(mascot), len(info))):
            left = mascot[index] if index < len(mascot) else " " * mascot_width
            right = info[index] if index < len(info) else ""
            rows.append((left, right))
    else:
        rows.extend((line, "") for line in mascot)
        rows.extend(("", line) for line in info)

    cyan = _TONE_COLORS["read"]
    orange = _TONE_COLORS["search"]
    print(_box_top("DSH-01 · 终端调研助手", box_width, orange))
    for left, right in rows:
        left_padded = left + " " * max(0, mascot_width - _display_width(left))
        if right:
            available = max(10, inner_width - mascot_width - 4)
            right = _truncate_display(right, available)
            visible = f"{left_padded}    {right}"
            styled = f"{_styled(left_padded, cyan)}    {right}"
        else:
            visible = left_padded.rstrip()
            styled = _styled(left_padded.rstrip(), cyan)
        padding = " " * max(0, inner_width - _display_width(visible))
        print(f"{_styled('│', cyan)} {styled}{padding} {_styled('│', cyan)}")
    print(_box_bottom(box_width, orange), flush=True)
    print(
        _styled(
            "  /search 搜索  ·  /fetch 读取网页  ·  /reset 新会话  ·  /help 帮助",
            "2",
        ),
        flush=True,
    )


def _status(face_state: str, label: str, detail: str = "") -> None:
    """打印一行带表情的状态提示。"""

    color = _TONE_COLORS.get(face_state, _TONE_COLORS["idle"])
    face = _styled(_FACES.get(face_state, _FACES["idle"]), color)
    text = _styled(label, color)
    line = f"  {face}  {text}"
    if detail:
        detail = _truncate_display(detail, max(18, _terminal_width() - 16))
        line += f"  {_styled(detail, '2')}"
    print(line, flush=True)


def _answer_rule(width: int, *, color_code: str = "38;5;114") -> str:
    """回答区顶部的细分割线。"""

    heading = "── DSH-01 · 回答 "
    rule = "─" * max(1, width - _display_width(heading) - 2)
    return _styled(f"  {heading}{rule}", color_code)


def _print_box(title: str, content: str, *, color_code: str = "36", width: int | None = None) -> None:
    box_width = width or _terminal_width()
    inner_width = box_width - 4
    links: dict[str, str] = {}
    if sys.stdout.isatty():
        content, links = _prepare_terminal_links(content)
    print(_box_top(title, box_width, color_code))
    for line in _wrap_display_text(content, inner_width):
        padding = " " * max(0, inner_width - _display_width(line))
        for label, url in links.items():
            line = line.replace(label, _terminal_hyperlink(label, url))
        print(f"{_styled('│', color_code)} {line}{padding} {_styled('│', color_code)}")
    print(_box_bottom(box_width, color_code), flush=True)


class _LiveTraceRecorder(TraceRecorder):
    """Write the normal JSONL trace and render concise progress in the TUI."""

    # 当前轮次是否已经通过流式回调输出过文本。
    streaming = False

    async def emit(self, event: str, **payload: Any) -> None:
        await super().emit(event, **payload)
        self._render(event, payload)

    @staticmethod
    def _safe_url(value: object) -> str:
        if not isinstance(value, str):
            return ""
        try:
            parsed = urlsplit(value)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                return "(invalid URL)"
            host = parsed.hostname
            if parsed.port is not None:
                host = f"{host}:{parsed.port}"
            return urlunsplit((parsed.scheme, host, parsed.path, "", ""))
        except ValueError:
            return "(invalid URL)"

    @classmethod
    def _render(cls, event: str, payload: dict[str, Any]) -> None:
        if event == "agent.turn.started":
            print()
            _status("think", "收到任务", "DSH-01 开始调研")
        elif event == "model.prompt":
            if payload.get("verification"):
                _status("read", "事实核验", "核对来源与结论")
                return
            _status(
                "think",
                f"第 {payload.get('iteration', '?')} 轮",
                str(payload.get("model", "")),
            )
        elif event == "model.response":
            if payload.get("verification"):
                return
            calls = payload.get("tool_calls", [])
            names = [
                call.get("name", "unknown")
                for call in calls
                if isinstance(call, dict)
            ]
            if names:
                _status("think", "决策", f"调用 {'、'.join(names)}")
            elif not payload.get("streamed"):
                # 文本已经流式写到终端时，不再重复打印决策提示。
                _status("think", "整理答复")
        elif event == "tool.call":
            tool_name = payload.get("tool_name", "unknown")
            arguments = payload.get("arguments", {})
            if not isinstance(arguments, dict):
                arguments = {}
            if tool_name == "websearch":
                query = str(arguments.get("query", ""))[:120]
                time_range = arguments.get("time_range")
                detail = query
                if time_range:
                    detail += f"  ·  {time_range}"
                _status("search", "搜索", detail)
            elif tool_name in {"web_fetch", "crawl_webpage"}:
                url = cls._safe_url(arguments.get("url"))
                _status("read", "读取", url)
            else:
                _status("read", "调用工具", str(tool_name))
        elif event == "tool.result":
            tool_name = payload.get("tool_name", "unknown")
            success = bool(payload.get("success"))
            elapsed_ms = payload.get("elapsed_ms", 0)
            data = payload.get("structured_data", {})
            if not isinstance(data, dict):
                data = {}
            if tool_name == "websearch":
                successful = ", ".join(data.get("successful_backends", [])) or "无"
                failed = data.get("failed_backends", {})
                failed_queries = data.get("failed_queries", {})
                error = data.get("error")
                if isinstance(error, dict):
                    details = error.get("details", {})
                    if isinstance(details, dict):
                        failed = details.get("backend_errors", failed)
                count = len(data.get("results", []))
                summary = f"后端 {successful} · 结果 {count} 条"
                if failed:
                    summary += f" · 不可用 {', '.join(failed)}"
                if isinstance(failed_queries, dict) and failed_queries:
                    summary += f" · 查询失败 {len(failed_queries)} 组"
                prefetched = data.get("prefetched_pages")
                if isinstance(prefetched, list) and prefetched:
                    summary += f" · 预读 {len(prefetched)} 页"
                if data.get("cached"):
                    summary += " · 缓存"
                _status(
                    "success" if success else "error",
                    "搜索完成" if success else "搜索失败",
                    f"{summary} · {elapsed_ms}ms",
                )
            elif tool_name in {"web_fetch", "crawl_webpage"}:
                title = str(data.get("title") or "")[:100]
                status_code = data.get("status_code", "—")
                error = data.get("error")
                if not success and isinstance(error, dict):
                    _status(
                        "error",
                        "读取失败",
                        f"{error.get('message', '未知错误')} · {elapsed_ms}ms",
                    )
                    return
                detail = f"HTTP {status_code}"
                if title:
                    detail += f" · {title}"
                if data.get("cached"):
                    detail += " · 缓存"
                _status(
                    "success" if success else "error",
                    "读取完成" if success else "读取失败",
                    f"{detail} · {elapsed_ms}ms",
                )
            else:
                _status(
                    "success" if success else "error",
                    "工具完成" if success else "工具失败",
                    f"{tool_name} · {elapsed_ms}ms",
                )
        elif event == "agent.max_steps.fallback":
            _status("search", "轮数已满", "不再调用工具，基于已有证据收尾")
        elif event == "agent.tool_budget.exhausted":
            _status("search", "工具预算用尽", "基于已有结果收尾")
        elif event == "agent.verification.completed":
            _status(
                "success" if payload.get("revised") else "read",
                "核验完成",
                "已修订回答" if payload.get("revised") else "未发现需修改",
            )
        elif event == "agent.verification.failed":
            _status("error", "核验失败", "保留原回答")
        elif event == "agent.links.checked":
            detail = (
                f"{payload.get('ok', 0)}/{payload.get('total', 0)} 可访问"
            )
            if payload.get("failed"):
                detail += f" · 移除 {payload.get('failed', 0)}"
            if payload.get("appended"):
                detail += f" · 补充 {payload.get('appended', 0)} 来源"
            _status(
                "success" if not payload.get("failed") else "search",
                "链接检查",
                detail,
            )
        elif event == "agent.links.failed":
            _status("error", "链接检查失败", "保留原回答")
        elif event == "context.trimmed":
            _status(
                "think",
                "上下文裁剪",
                f"移除 {payload.get('dropped_messages', 0)} 条早期消息",
            )
        elif event == "agent.turn.completed":
            if cls.streaming:
                # 流式回答已经打印正文，结束提示改由调用方统一收尾。
                return
            _status(
                "success",
                "任务完成",
                f"工具 {payload.get('tool_call_count', 0)} 次 · {payload.get('elapsed_ms', 0)}ms",
            )
        elif event == "exception" and payload.get("stage") == "agent.turn.timeout":
            _status("error", "任务超时", str(payload.get("message", "任务超时")))


async def run_tui() -> int:
    """使用已配置的 Agent Runtime 启动交互循环。"""

    runtime: Runtime | None = None
    try:
        # TUI 自己渲染进度，控制台只保留警告和错误，避免打断流式正文。
        runtime = await build_runtime_async(
            load_settings(),
            console_level="WARNING",
        )
        trace_log_dir = runtime.settings.log_dir
        runtime.agent.trace_factory = lambda session_id: _LiveTraceRecorder(
            trace_log_dir, session_id
        )
        session = await runtime.sessions.create("交互式终端聊天")
        _print_hero(
            f"{runtime.settings.llm_provider}/{runtime.adapter.model_name}",
            runtime.settings.tool_preset,
            [spec.name for spec in runtime.registry.list_specs()],
        )

        while True:
            width = _terminal_width()
            try:
                print(_box_top("输入消息", width, _TONE_COLORS["search"]), flush=True)
                line = await asyncio.to_thread(
                    input,
                    _styled("│ 你 ▸ ", _TONE_COLORS["search"]),
                )
            except EOFError:
                print(_box_bottom(width, _TONE_COLORS["search"]), flush=True)
                break
            print(_box_bottom(width, _TONE_COLORS["search"]), flush=True)

            message = line.strip()
            if not message:
                continue
            if message.lower() in {"/quit", "/exit"}:
                break
            if message.lower() == "/help":
                _print_box(
                    "DSH-01 · 快捷命令",
                    f"{_FACES['idle']}  DSH-01 待命\n"
                    "/search <关键词> 搜索并读取一条相关网页\n"
                    "/fetch <URL> 读取指定网页\n"
                    "/reset 新建对话\n"
                    "/quit 退出",
                    color_code=_TONE_COLORS["read"],
                )
                continue
            if message.lower() == "/reset":
                session = await runtime.sessions.create("交互式终端聊天")
                _print_box(
                    "DSH-01 · 新会话",
                    "上下文已清空，DSH-01 重新待命。",
                    color_code=_TONE_COLORS["search"],
                )
                continue
            if message.startswith("/fetch"):
                url = message[len("/fetch") :].strip()
                if not url:
                    print(_styled("  用法：/fetch <网页 URL>", _TONE_COLORS["error"]))
                    continue
                message = f"请调用 web_fetch 读取并总结这个网页：{url}"
            if message.startswith("/search"):
                query = message[len("/search") :].strip()
                if not query:
                    print(_styled("  用法：/search <关键词>", _TONE_COLORS["error"]))
                    continue
                message = _search_task_message(query)

            streamed = False
            streamed_text: list[str] = []

            def on_text(delta: str) -> None:
                """把模型文本增量直接写到终端。"""

                nonlocal streamed
                if not streamed:
                    print()
                    print(_answer_rule(width), flush=True)
                    print(
                        f"  {_styled(_FACES['think'], _TONE_COLORS['read'])}  ",
                        end="",
                        flush=True,
                    )
                    streamed = True
                    _LiveTraceRecorder.streaming = True
                print(delta, end="", flush=True)
                streamed_text.append(delta)

            result = await runtime.agent.run_turn(session, message, on_text=on_text)
            _LiveTraceRecorder.streaming = False
            if streamed:
                print(flush=True)
                if result.success and result.answer.strip() != "".join(streamed_text).strip():
                    _print_box(
                        "DSH-01 · 核验修订",
                        result.answer,
                        color_code=_TONE_COLORS["success"],
                    )
            else:
                _print_box(
                    "DSH-01 · 回答",
                    result.answer,
                    color_code=_TONE_COLORS["success" if result.success else "error"],
                )
            face_state = "success" if result.success else "error"
            elapsed = result.elapsed_ms / 1000
            print(
                _styled(
                    f"  {_FACES[face_state]}  会话 {result.session_id} · "
                    f"工具 {result.tool_call_count} 次 · {elapsed:.1f}s",
                    "90",
                ),
                flush=True,
            )

    finally:
        if runtime is not None:
            await runtime.close()

    return 0


def main() -> int:
    try:
        return asyncio.run(run_tui())
    except KeyboardInterrupt:
        print("\n已退出。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
