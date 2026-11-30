"""网页调研 Agent 的交互式终端入口。"""

import asyncio
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from harness_agent.bootstrap import Runtime, build_runtime_async
from harness_agent.config import load_settings
from harness_agent.core.tracing import TraceRecorder


class _LiveTraceRecorder(TraceRecorder):
    """Write the normal JSONL trace and render concise progress in the TUI."""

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
            print("\n[任务] 开始执行", flush=True)
        elif event == "model.prompt":
            print(
                f"[第 {payload.get('iteration', '?')} 轮] 请求模型 "
                f"{payload.get('model', '')}",
                flush=True,
            )
        elif event == "model.response":
            calls = payload.get("tool_calls", [])
            names = [
                call.get("name", "unknown")
                for call in calls
                if isinstance(call, dict)
            ]
            if names:
                print(f"[模型决策] 调用工具：{', '.join(names)}", flush=True)
            else:
                print("[模型决策] 整理最终答复", flush=True)
        elif event == "tool.call":
            tool_name = payload.get("tool_name", "unknown")
            arguments = payload.get("arguments", {})
            if not isinstance(arguments, dict):
                arguments = {}
            if tool_name == "websearch":
                query = str(arguments.get("query", ""))[:120]
                time_range = arguments.get("time_range")
                suffix = f" | 时间范围：{time_range}" if time_range else ""
                print(f"[搜索开始] {query}{suffix}", flush=True)
            elif tool_name in {"web_fetch", "crawl_webpage"}:
                url = cls._safe_url(arguments.get("url"))
                print(f"[网页读取开始] {url}", flush=True)
            else:
                print(f"[工具开始] {tool_name}", flush=True)
        elif event == "tool.result":
            tool_name = payload.get("tool_name", "unknown")
            state = "完成" if payload.get("success") else "失败"
            elapsed_ms = payload.get("elapsed_ms", 0)
            data = payload.get("structured_data", {})
            if not isinstance(data, dict):
                data = {}
            if tool_name == "websearch":
                successful = ", ".join(data.get("successful_backends", [])) or "无"
                failed = data.get("failed_backends", {})
                error = data.get("error")
                if isinstance(error, dict):
                    details = error.get("details", {})
                    if isinstance(details, dict):
                        failed = details.get("backend_errors", failed)
                count = len(data.get("results", []))
                summary = f"后端：{successful} | 结果：{count} 条"
                if failed:
                    summary += f" | 不可用：{', '.join(failed)}"
                print(
                    f"[搜索{state}] {summary} | {elapsed_ms} ms",
                    flush=True,
                )
            elif tool_name in {"web_fetch", "crawl_webpage"}:
                title = str(data.get("title") or "")[:100]
                status_code = data.get("status_code", "—")
                error = data.get("error")
                if not payload.get("success") and isinstance(error, dict):
                    print(
                        f"[网页读取失败] {error.get('message', '未知错误')}"
                        f" | {elapsed_ms} ms",
                        flush=True,
                    )
                    return
                print(
                    f"[网页读取{state}] HTTP {status_code}"
                    f"{f' | {title}' if title else ''} | {elapsed_ms} ms",
                    flush=True,
                )
            else:
                print(f"[工具{state}] {tool_name} | {elapsed_ms} ms", flush=True)
        elif event == "agent.turn.completed":
            print(
                f"[任务完成] 工具调用：{payload.get('tool_call_count', 0)} 次"
                f" | 耗时：{payload.get('elapsed_ms', 0)} ms",
                flush=True,
            )
        elif event == "exception" and payload.get("stage") == "agent.turn.timeout":
            print(f"[任务超时] {payload.get('message', '任务超时')}", flush=True)


async def run_tui() -> int:
    """使用已配置的 Agent Runtime 启动交互循环。"""

    runtime: Runtime | None = None
    try:
        runtime = await build_runtime_async(load_settings())
        trace_log_dir = runtime.settings.log_dir
        runtime.agent.trace_factory = lambda session_id: _LiveTraceRecorder(
            trace_log_dir, session_id
        )
        session = await runtime.sessions.create("交互式终端聊天")
        print(
            "DeepSeek Harness Lite — 多轮聊天。直接输入问题，"
            "/search <关键词> 搜索，/reset 清空上下文，/help 帮助，/quit 退出。"
        )
        print(
            f"模型：{runtime.settings.llm_provider}/{runtime.adapter.model_name}"
            f" | preset：{runtime.settings.tool_preset}"
            f" | 工具：{', '.join(spec.name for spec in runtime.registry.list_specs())}",
            flush=True,
        )

        while True:
            try:
                line = await asyncio.to_thread(input, "\n你> ")
            except EOFError:
                break

            message = line.strip()
            if not message:
                continue
            if message.lower() in {"/quit", "/exit"}:
                break
            if message.lower() == "/help":
                print("直接输入问题继续当前对话。")
                print("/search <关键词> 强制搜索；/reset 开始新对话；/quit 退出。")
                continue
            if message.lower() == "/reset":
                session = await runtime.sessions.create("交互式终端聊天")
                print("已开始新对话。")
                continue
            if message.startswith("/fetch"):
                url = message[len("/fetch") :].strip()
                if not url:
                    print("用法：/fetch <网页 URL>")
                    continue
                message = f"请调用 web_fetch 读取并总结这个网页：{url}"
            if message.startswith("/search"):
                query = message[len("/search") :].strip()
                if not query:
                    print("用法：/search <关键词>")
                    continue
                message = (
                    "请调用 websearch 搜索以下内容，并直接依据搜索结果的标题、摘要和来源链接用中文回答。"
                    "除非我明确要求读取或核验某个网页，否则不要调用 web_fetch 或 crawl_webpage；"
                    f"如果搜索失败，请说明失败原因，不要猜测网址或反复抓取页面。查询：{query}"
                )

            result = await runtime.agent.run_turn(session, message)
            print(f"\n助手> {result.answer}")
            print(f"[session={result.session_id}，工具调用={result.tool_call_count}]")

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
