"""Agent 主循环使用的可复用运行时操作。"""

import asyncio
import re
import time
from typing import Any

from loguru import logger

from harness_agent.core.exceptions import (
    AgentMaxStepsError,
    AgentTimeoutError,
    HarnessError,
    ModelResponseError,
    ToolError,
)
from harness_agent.core.registry import ToolContext, ToolRegistry
from harness_agent.core.schemas import (
    AgentRunResult,
    ChatMessage,
    ModelRequest,
    ModelResponse,
    ToolCall,
    ToolExecutionRecord,
    ToolResult,
    ToolSpec,
    TokenUsage,
)
from harness_agent.core.session import AgentSession, now_utc
from harness_agent.core.tracing import TraceEventSink, TraceRecorder, redact_data_urls


INTERRUPTED_TOOL_CONTENT = "TOOL_ERROR[INTERRUPTED]: 工具执行被中断，未返回结果。"
_agent_logger = logger.patch(lambda record: record.update(name="harness_agent.core.agent"))


async def run_task(
    agent: Any,
    task: str,
    *,
    on_text: Any | None = None,
    on_event: TraceEventSink | None = None,
) -> AgentRunResult:
    normalized_task = task.strip()
    if not normalized_task:
        raise ValueError("task 不能为空")
    session = await agent.sessions.create(normalized_task)
    return await run_turn(
        agent,
        session,
        normalized_task,
        on_text=on_text,
        on_event=on_event,
    )


async def run_turn(
    agent: Any,
    session: AgentSession,
    user_message: str,
    *,
    on_text: Any | None = None,
    on_event: TraceEventSink | None = None,
) -> AgentRunResult:
    normalized_message = user_message.strip()
    if not normalized_message:
        raise ValueError("message 不能为空")

    tracer = agent.trace_factory(session.session_id)
    set_event_sink = getattr(tracer, "set_event_sink", None)
    if set_event_sink is not None:
        set_event_sink(on_event)
    started = time.monotonic()
    deadline = started + agent.config.timeout_seconds
    session.status = "running"
    session.last_active_at = now_utc()
    session.error = None
    session.finished_at = None
    await tracer.emit(
        "agent.turn.started",
        session_id=session.session_id,
        task=redact_data_urls(normalized_message),
        model=agent.adapter.model_name,
        tools=[spec.name for spec in agent.registry.list_specs()],
        max_steps=agent.config.max_steps,
        timeout_seconds=agent.config.timeout_seconds,
    )
    _agent_logger.info(
        "Agent 对话轮次开始 session_id={} task={}",
        session.session_id,
        redact_data_urls(normalized_message),
    )
    try:
        answer = await asyncio.wait_for(
            agent._run_loop(
                session=session,
                tracer=tracer,
                user_message=normalized_message,
                on_text=on_text,
                deadline=deadline,
            ),
            timeout=agent.config.timeout_seconds,
        )
        session.mark_completed()
        elapsed_ms = int((time.monotonic() - started) * 1000)
        await tracer.emit(
            "agent.turn.completed",
            answer=answer,
            iterations=session.model_calls,
            tool_call_count=len(session.tool_history),
            elapsed_ms=elapsed_ms,
        )
        _agent_logger.info(
            "Agent 对话轮次完成 session_id={} iterations={} tools={} elapsed_ms={}",
            session.session_id,
            session.model_calls,
            len(session.tool_history),
            elapsed_ms,
        )
        return AgentRunResult(
            task=normalized_message,
            session_id=session.session_id,
            success=True,
            answer=answer,
            iterations=session.model_calls,
            tool_call_count=len(session.tool_history),
            elapsed_ms=elapsed_ms,
        )
    except asyncio.TimeoutError:
        repair_incomplete_tool_calls(session)
        evidence = tool_evidence_answer(session)
        if evidence is not None:
            session.add_message(ChatMessage(role="assistant", content=evidence))
            session.mark_completed()
            elapsed_ms = int((time.monotonic() - started) * 1000)
            await tracer.emit(
                "agent.timeout.fallback",
                session_id=session.session_id,
                tool_calls=len(session.tool_history),
                elapsed_ms=elapsed_ms,
            )
            _agent_logger.warning(
                "Agent 硬超时但已有成功工具结果，返回证据兜底 session_id={} tools={} elapsed_ms={}",
                session.session_id,
                len(session.tool_history),
                elapsed_ms,
            )
            return AgentRunResult(
                task=normalized_message,
                session_id=session.session_id,
                success=True,
                answer=evidence,
                iterations=session.model_calls,
                tool_call_count=len(session.tool_history),
                elapsed_ms=elapsed_ms,
            )
        error = AgentTimeoutError(
            f"Agent 任务超过 {agent.config.timeout_seconds:.1f} 秒",
            details={"timeout_seconds": agent.config.timeout_seconds},
        )
        session.mark_failed(str(error))
        await tracer.exception(error, stage="agent.turn.timeout")
        return failed_result(
            session=session,
            task=normalized_message,
            started=started,
            error=error,
        )
    except asyncio.CancelledError:
        repair_incomplete_tool_calls(session)
        session.mark_failed("任务被取消")
        await tracer.emit("agent.turn.cancelled", session_id=session.session_id)
        raise
    except Exception as exc:
        error = exc if isinstance(exc, HarnessError) else HarnessError(
            f"Agent 执行失败: {exc}",
            details={"exception_type": exc.__class__.__name__},
        )
        repair_incomplete_tool_calls(session)
        session.mark_failed(str(error))
        await tracer.exception(error, stage="agent.turn")
        _agent_logger.exception("Agent 对话轮次失败 session_id={}", session.session_id)
        return failed_result(
            session=session,
            task=normalized_message,
            started=started,
            error=error,
        )


def available_tool_specs(
    registry: ToolRegistry,
    *,
    max_search_calls: int,
    max_fetch_calls: int,
    search_calls: int,
    fetch_calls: int,
) -> list[ToolSpec]:
    specs: list[ToolSpec] = []
    for spec in registry.list_specs():
        if spec.name == "websearch" and search_calls >= max_search_calls:
            continue
        if spec.name in {"web_fetch", "crawl_webpage"} and fetch_calls >= max_fetch_calls:
            continue
        specs.append(spec)
    return specs


def looks_like_tool_markup(content: str) -> bool:
    return bool(
        re.search(
            r"<tool[_-]?call\b|<invoke\s+name=|<function\s*=",
            content,
            flags=re.IGNORECASE,
        )
    )


def should_force_after_tool_results(user_message: str, session: AgentSession) -> bool:
    markers = ("只返回", "仅返回", "只输出", "仅输出", "only return", "return only")
    if not any(marker in user_message.lower() for marker in markers):
        return False
    return any(
        record.success
        and record.tool_name in {"web_fetch", "crawl_webpage"}
        and bool(record.content.strip())
        for record in session.tool_history
    )


def messages_with_budget_notice(
    messages: list[ChatMessage],
    *,
    search_exhausted: bool,
    fetch_exhausted: bool,
) -> list[ChatMessage]:
    notices: list[str] = []
    if search_exhausted:
        notices.append("本轮 websearch 额度已用尽，切勿再次调用 websearch")
    if fetch_exhausted:
        notices.append("本轮 web_fetch 额度已用尽，切勿再次调用 web_fetch")
    if not notices:
        return messages
    hint = f"\n\n（注意：{'；'.join(notices)}，请直接基于已有工具结果作答。）"
    updated = list(messages)
    for index, message in enumerate(updated):
        if message.role == "system":
            updated[index] = message.model_copy(
                update={"content": f"{message.content or ''}{hint}"}
            )
            return updated
    return [ChatMessage(role="system", content=hint.strip()), *updated]


def tool_evidence_answer(session: AgentSession) -> str | None:
    successful_tools = [
        record.content.strip()
        for record in session.tool_history
        if record.success and record.content.strip()
    ]
    if not successful_tools:
        return None
    snippets = "\n\n".join(item[:2400] for item in successful_tools[-2:])
    return (
        "模型最终归纳未返回有效正文，以下直接附上本次已经成功获取的"
        "工具证据，避免丢失已核实信息：\n\n"
        f"{snippets}"
    )


def budget_record(call: ToolCall, reason: str) -> ToolExecutionRecord:
    next_hint = (
        f"不要再次调用 {call.name}，请直接基于已有结果作答或改用其余可用工具。"
        if call.name in {"websearch", "web_fetch", "crawl_webpage"}
        else "请停止调用工具并基于已有结果回答。"
    )
    return ToolExecutionRecord(
        call_id=call.id,
        tool_name=call.name,
        arguments=call.arguments,
        success=False,
        content=f"TOOL_LIMIT: {reason}，{next_hint}",
        elapsed_ms=0,
        structured_data={"limit_exceeded": True, "reason": reason},
    )


async def complete_streaming(
    adapter: Any,
    request: ModelRequest,
    on_text: Any,
) -> ModelResponse:
    text_parts: list[str] = []
    tool_buffers: dict[int, dict[str, str]] = {}
    usage = TokenUsage()
    finish_reason: str | None = None
    async for event in adapter.stream(request):
        if event.event_type == "text_delta" and event.text:
            text_parts.append(event.text)
            on_text(event.text)
        elif event.event_type == "tool_call_delta" and event.tool_call:
            index = int(event.tool_call.get("index") or 0)
            buffer = tool_buffers.setdefault(index, {"id": "", "name": "", "arguments": ""})
            buffer["id"] = str(event.tool_call.get("id") or buffer["id"])
            function = event.tool_call.get("function") or {}
            if isinstance(function, dict):
                buffer["name"] = str(function.get("name") or buffer["name"])
                buffer["arguments"] += str(function.get("arguments") or "")
        elif event.event_type == "done":
            usage = event.usage
            finish_reason = event.finish_reason
        elif event.event_type == "error":
            raise ModelResponseError(event.text or "模型流式输出失败")

    tool_calls: list[ToolCall] = []
    for index in sorted(tool_buffers):
        buffer = tool_buffers[index]
        tool_calls.append(
            ToolCall.from_openai_dict(
                {
                    "id": buffer["id"] or f"stream-call-{index}",
                    "function": {
                        "name": buffer["name"],
                        "arguments": buffer["arguments"],
                    },
                }
            )
        )
    return ModelResponse(
        content="".join(text_parts) or None,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=usage,
        model=adapter.model_name,
    )


def repair_incomplete_tool_calls(session: AgentSession) -> None:
    messages = session.messages
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.role != "assistant" or not message.tool_calls:
            index += 1
            continue
        expected = [call.id for call in message.tool_calls]
        cursor = index + 1
        answered: set[str] = set()
        while cursor < len(messages) and messages[cursor].role == "tool":
            tool_call_id = messages[cursor].tool_call_id
            if tool_call_id in expected:
                answered.add(tool_call_id)
            cursor += 1
        insert_at = cursor
        for call in message.tool_calls:
            if call.id in answered:
                continue
            messages.insert(
                insert_at,
                ChatMessage(
                    role="tool",
                    content=INTERRUPTED_TOOL_CONTENT,
                    tool_call_id=call.id,
                    name=call.name,
                ),
            )
            insert_at += 1
        index = insert_at


async def execute_tool_call(
    registry: ToolRegistry,
    *,
    call: ToolCall,
    iteration: int,
    context: ToolContext,
    tracer: TraceRecorder,
) -> ToolExecutionRecord:
    tool_started = time.monotonic()
    await tracer.emit(
        "tool.call",
        iteration=iteration,
        call_id=call.id,
        tool_name=call.name,
        arguments=call.arguments,
        raw_arguments=call.raw_arguments,
    )
    success = True
    structured_data: dict[str, Any] = {}
    try:
        raw_result = await registry.execute(call.name, call.arguments, context)
        if not isinstance(raw_result, ToolResult):
            raise ToolError(
                f"工具 {call.name} 返回类型不是 ToolResult",
                details={"actual_type": type(raw_result).__name__},
            )
        result_content = raw_result.content
        structured_data = raw_result.structured_data
        success = not raw_result.is_error
    except ToolError as exc:
        success = False
        result_content = f"TOOL_ERROR[{exc.error_code}]: {exc.message}"
        structured_data = {"error": exc.to_dict()}
        await tracer.exception(
            exc,
            stage="tool.execute",
            tool_name=call.name,
            call_id=call.id,
        )
    tool_elapsed_ms = int((time.monotonic() - tool_started) * 1000)
    await tracer.emit(
        "tool.result",
        iteration=iteration,
        call_id=call.id,
        tool_name=call.name,
        success=success,
        content=result_content,
        structured_data=structured_data,
        elapsed_ms=tool_elapsed_ms,
    )
    return ToolExecutionRecord(
        call_id=call.id,
        tool_name=call.name,
        arguments=call.arguments,
        success=success,
        content=result_content,
        elapsed_ms=tool_elapsed_ms,
        structured_data=structured_data,
    )


def failed_result(
    *,
    session: AgentSession,
    task: str,
    started: float,
    error: AgentMaxStepsError,
) -> AgentRunResult:
    elapsed_ms = int((time.monotonic() - started) * 1000)
    return AgentRunResult(
        task=task,
        session_id=session.session_id,
        success=False,
        answer=f"任务失败：{error.message}",
        iterations=session.model_calls,
        tool_call_count=len(session.tool_history),
        elapsed_ms=elapsed_ms,
        error=error.to_dict(),
    )
