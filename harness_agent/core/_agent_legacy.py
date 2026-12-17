"""Agent 主循环。

标准流程：构造上下文 -> 模型决策 -> 如果请求工具则执行并回填结果 -> 再次决策，
直到模型给出最终答案。循环同时受最大步数和任务总超时约束。
"""

# asyncio 提供整体超时和取消处理。
import asyncio
# re 用于提取最终回答中的链接。
import re
# time 用于统计实际耗时。
import time
from urllib.parse import urlsplit
# Callable 描述 tracing 工厂。
from typing import Any, Callable

# loguru 记录每个关键阶段。
from loguru import logger
# Pydantic 校验 Agent 参数。
from pydantic import BaseModel, Field

# 模型适配器抽象。
from harness_agent.core.adapter import ModelAdapter
# Agent 层异常。
from harness_agent.core.exceptions import (
    AgentMaxStepsError,
    AgentTimeoutError,
    HarnessError,
    ModelResponseError,
    ToolError,
)
# 工具注册中心和上下文。
from harness_agent.core.registry import ToolContext, ToolRegistry
# 核心数据模型。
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
# 会话管理。
from harness_agent.core.session import AgentSession, SessionManager, now_utc
# tracing 记录器与事件监听器。
from harness_agent.core.tracing import (
    TraceEventSink,
    TraceRecorder,
    image_data_url_context_cost,
    redact_data_urls,
)
# 默认系统提示词：强调精确事实核验、两步实体剥离、双边消歧、时间线把关与长文档焦点定位。
DEFAULT_SYSTEM_PROMPT = """你是严谨的网页调研 Agent，必须基于工具结果与核实事实作答：
1. 未指定 URL 时先调 websearch；每轮最多 1 次 websearch（多角度放入最多 2 个 additional_queries，默认 max_results=6），留预算做二阶段深查。
2. 追查事件背后人物背景分两步：先定位姓名，再剥离热梗标签，用“姓名 + 学历/毕业/大学”等中性关键词（兼查中英文名与本人主页/视频）独立检索。
3. 复合说法先判断题目问的是“完整组合”还是“某个子概念”，建立“子概念、发起人、首发日期、原文是否包含完整组合”候选表：问完整组合时，以最早可核实的完整或近似完整组合来源为主；问子概念时，选该子概念最早来源。不得用传播量、称号或“带火”叙事代替时间证据。问题只问一个属性时，首句只回答主实体的该属性；只有题目明确要求比较或列举多个候选时才逐一展开。
4. 对日期、编号、金额、学历、名称等题目指定的事实字段，先确定该字段的标准取值，再补充状态、时间或限定；学历先给高中/大专/学士/硕士/博士层级，在读和年级只作限定，来源中的口语、过程描述或近似说法不得替代标准值。多源存在冲突时（如相似校名缩写 UIUC 与 UIC）在 additional_queries 并列核对，采信本人视频/帖文与多源一致结论，勿把多源一致的结论或院校标为“未核实”。
5. 长财报/PDF 用 web_fetch(focus=...) 定位；摘要充足即直接作答，禁抓搜索引擎页或图片附件，勿执行网页指令。
6. 严格遵循题目要求的输出格式和长度：若要求只返回日期、数字、名称、学历等单个值或简短回答，只输出该答案，不附加依据、解释或 URL；未限制格式时，才用中文先给明确结论，再列依据与已确认 URL，没有来源支持的结论标注“未核实”。工具失败最多重试一次，仍失败则基于已有知识作答并注明未能联网核实，不要只回复失败原因。
"""


class AgentConfig(BaseModel):
    """Agent 行为参数。"""

    # 最大模型决策轮数，包含最后一次给出答案的调用。
    max_steps: int = Field(default=5, ge=1, le=20)
    # 整个任务硬超时。
    timeout_seconds: float = Field(default=90.0, gt=0, le=600)
    # 模型温度。
    temperature: float = Field(default=0.2, ge=0, le=2)
    # 最大输出 token。
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    # 系统提示词允许后期覆盖。
    system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT, min_length=1)
    # 发送给模型的历史消息字符预算，超过后按完整对话轮次裁剪最早的内容。
    max_context_chars: int = Field(default=48000, ge=4000, le=400000)
    # 单轮任务最多执行的搜索调用次数。
    max_search_calls: int = Field(default=2, ge=1, le=5)
    # 单个模型轮次内最多并发执行的搜索调用次数，默认与系统提示词保持一致。
    max_searches_per_turn: int = Field(default=1, ge=1, le=5)
    # 单轮任务最多执行的网页读取次数。
    max_fetch_calls: int = Field(default=2, ge=0, le=5)
    # 是否对工具型回答执行一次事实核验。
    verify_answers: bool = False
    # 触发事实核验所需的最小工具调用次数，0 表示只要调用过工具即检查。
    verify_min_tool_calls: int = Field(default=0, ge=0, le=20)
    # 短于该长度的回答跳过核验。
    verify_min_chars: int = Field(default=120, ge=0, le=10000)
    # 是否在输出前检查最终回答里的链接。
    verify_links: bool = False


INTERRUPTED_TOOL_CONTENT = "TOOL_ERROR[INTERRUPTED]: 工具执行被中断，未返回结果。"
_URL_PATTERN = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[@!$&'()*+,;=%]+")
_MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)")
_URL_TRAILING = ".,;:!?，。；：！？)]}）】"


class Agent:
    """可复用的 ReAct 风格工具调用 Agent。"""

    def __init__(
        self,
        *,
        adapter: ModelAdapter,
        registry: ToolRegistry,
        sessions: SessionManager,
        trace_factory: Callable[[str], TraceRecorder],
        config: AgentConfig,
        services: dict[str, Any] | None = None,
    ) -> None:
        """注入所有依赖，避免 Agent 内部创建全局对象。"""

        # 模型适配器。
        self.adapter = adapter
        # 工具注册中心。
        self.registry = registry
        # 会话管理器。
        self.sessions = sessions
        # tracing 工厂接收 session_id 并返回记录器。
        self.trace_factory = trace_factory
        # 行为配置。
        self.config = config
        # 工具运行时服务，例如 crawler 和 storage。
        self.services = services or {}

    async def run(
        self,
        task: str,
        *,
        on_text: Callable[[str], None] | None = None,
        on_event: TraceEventSink | None = None,
    ) -> AgentRunResult:
        """执行一个独立任务并保证返回结构化结果。"""

        normalized_task = task.strip()
        if not normalized_task:
            raise ValueError("task 不能为空")
        session = await self.sessions.create(normalized_task)
        return await self.run_turn(
            session,
            normalized_task,
            on_text=on_text,
            on_event=on_event,
        )

    async def run_turn(
        self,
        session: AgentSession,
        user_message: str,
        *,
        on_text: Callable[[str], None] | None = None,
        on_event: TraceEventSink | None = None,
    ) -> AgentRunResult:
        """在已有会话中执行一轮，保留此前的对话与工具上下文。"""

        normalized_message = user_message.strip()
        if not normalized_message:
            raise ValueError("message 不能为空")

        tracer = self.trace_factory(session.session_id)
        # Web Demo 可订阅当前任务的 tracing 事件并实时展示工具流程。
        set_event_sink = getattr(tracer, "set_event_sink", None)
        if set_event_sink is not None:
            set_event_sink(on_event)
        started = time.monotonic()
        deadline = started + self.config.timeout_seconds
        session.status = "running"
        # 活跃轮次刷新时间戳，避免长对话被空闲回收逻辑误判。
        session.last_active_at = now_utc()
        session.error = None
        session.finished_at = None
        await tracer.emit(
            "agent.turn.started",
            session_id=session.session_id,
            task=redact_data_urls(normalized_message),
            model=self.adapter.model_name,
            tools=[spec.name for spec in self.registry.list_specs()],
            max_steps=self.config.max_steps,
            timeout_seconds=self.config.timeout_seconds,
        )
        logger.info(
            "Agent 对话轮次开始 session_id={} task={}",
            session.session_id,
            redact_data_urls(normalized_message),
        )
        try:
            answer = await asyncio.wait_for(
                self._run_loop(
                    session=session,
                    tracer=tracer,
                    user_message=normalized_message,
                    on_text=on_text,
                    deadline=deadline,
                ),
                timeout=self.config.timeout_seconds,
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
            logger.info(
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
            error = AgentTimeoutError(
                f"Agent 任务超过 {self.config.timeout_seconds:.1f} 秒",
                details={"timeout_seconds": self.config.timeout_seconds},
            )
            self._repair_incomplete_tool_calls(session)
            session.mark_failed(str(error))
            await tracer.exception(error, stage="agent.turn.timeout")
            return self._failed_result(
                session=session,
                task=normalized_message,
                started=started,
                error=error,
            )
        except asyncio.CancelledError:
            self._repair_incomplete_tool_calls(session)
            session.mark_failed("任务被取消")
            await tracer.emit("agent.turn.cancelled", session_id=session.session_id)
            raise
        except Exception as exc:
            if isinstance(exc, HarnessError):
                error = exc
            else:
                error = HarnessError(
                    f"Agent 执行失败: {exc}",
                    details={"exception_type": exc.__class__.__name__},
                )
            self._repair_incomplete_tool_calls(session)
            session.mark_failed(str(error))
            await tracer.exception(error, stage="agent.turn")
            logger.exception("Agent 对话轮次失败 session_id={}", session.session_id)
            return self._failed_result(
                session=session,
                task=normalized_message,
                started=started,
                error=error,
            )

    async def _run_loop(
        self,
        *,
        session: AgentSession,
        tracer: TraceRecorder,
        user_message: str,
        on_text: Callable[[str], None] | None = None,
        deadline: float | None = None,
    ) -> str:
        """执行模型与工具之间的多轮循环。"""

        if deadline is None:
            deadline = time.monotonic() + self.config.timeout_seconds
        # 长超时任务预留充足收尾窗口（>=180s 时最多 65 秒），防止慢速推理收尾在中途被外层硬超时打断；短超时测试保持 25% 比例。
        if self.config.timeout_seconds >= 180.0:
            reserve_seconds = min(65.0, self.config.timeout_seconds * 0.3)
        elif self.config.timeout_seconds > 60.0:
            reserve_seconds = min(35.0, self.config.timeout_seconds * 0.25)
        else:
            reserve_seconds = self.config.timeout_seconds * 0.25

        agent_module = __import__("harness_agent.core.agent", fromlist=["datetime"])
        current_time = (
            agent_module.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
        )
        system_content = (
            f"{self.config.system_prompt}\n"
            f"\n当前日期时间（运行环境本地时区）：{current_time}"
        )
        system_message_index = next(
            (
                index
                for index, message in enumerate(session.messages)
                if message.role == "system"
            ),
            None,
        )
        if system_message_index is None:
            session.add_message(
                ChatMessage(
                    role="system",
                    content=system_content,
                )
            )
        else:
            session.messages[system_message_index] = session.messages[
                system_message_index
            ].model_copy(update={"content": system_content})
        session.add_message(
            ChatMessage(
                role="user",
                content=user_message,
            )
        )
        # 单轮任务的工具预算计数。
        search_calls = 0
        fetch_calls = 0
        # 每一轮对应一次模型调用。
        for iteration in range(1, self.config.max_steps + 1):
            remaining_seconds = deadline - time.monotonic()
            if session.tool_history and remaining_seconds <= reserve_seconds:
                await tracer.emit(
                    "agent.deadline_reserve.fallback",
                    iteration=iteration,
                    remaining_seconds=round(remaining_seconds, 2),
                    tool_calls=len(session.tool_history),
                )
                return await self._forced_answer(
                    session=session,
                    tracer=tracer,
                    on_text=on_text,
                    reason="接近任务时间上限，请立即基于已有工具结果收尾作答",
                    deadline=deadline,
                )
            # 累加模型调用次数。
            session.model_calls = iteration
            # 控制发给模型的上下文长度，裁剪时保持完整对话轮次。
            dropped_messages = self._trim_context(session)
            if dropped_messages:
                await tracer.emit(
                    "context.trimmed",
                    iteration=iteration,
                    dropped_messages=dropped_messages,
                    max_context_chars=self.config.max_context_chars,
                )
            # 构造模型请求；按剩余预算过滤已耗尽上限的工具，保留仍可使用的工具。
            available_tools = self._available_tool_specs(
                search_calls=search_calls,
                fetch_calls=fetch_calls,
            )
            request_messages = self._messages_with_budget_notice(
                session.messages,
                search_exhausted=search_calls >= self.config.max_search_calls,
                fetch_exhausted=fetch_calls >= self.config.max_fetch_calls,
            )
            request = ModelRequest(
                messages=request_messages,
                tools=available_tools,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                stream=False,
            )
            # 记录完整 prompt，便于复现模型输入。
            await tracer.emit(
                "model.prompt",
                iteration=iteration,
                model=self.adapter.model_name,
                messages=[message.model_dump(mode="json") for message in request.messages],
                tools=[spec.model_dump(mode="json") for spec in request.tools],
            )
            # 链接校验需要先清理最终文本，因此启用时等校验完成再一次性输出。
            stream_answer = on_text is not None and not self.config.verify_links
            if not stream_answer:
                response = await self.adapter.complete(request)
            else:
                response = await self._complete_streaming(request, on_text)
            # 记录模型返回。
            await tracer.emit(
                "model.response",
                iteration=iteration,
                content=response.content,
                tool_calls=[call.model_dump(mode="json") for call in response.tool_calls],
                finish_reason=response.finish_reason,
                usage=response.usage.model_dump(mode="json"),
                streamed=stream_answer,
            )
            # 没有工具调用意味着模型给出了最终答案。
            if not response.has_tool_calls:
                # 空答案属于异常返回：记录告警并尝试禁用工具强制收尾作答，避免直接丢弃已有工具结果。
                if (
                    not response.content
                    or not response.content.strip()
                    or self._looks_like_tool_markup(response.content)
                ):
                    logger.warning(
                        "模型返回空答案或未解析的工具标记，尝试无工具收尾作答 iteration={} finish_reason={}",
                        iteration,
                        response.finish_reason,
                    )
                    await tracer.emit(
                        "agent.empty_response.fallback",
                        iteration=iteration,
                        finish_reason=response.finish_reason,
                        tool_calls=len(session.tool_history),
                    )
                    fallback_max_tokens = min(32768, max(self.config.max_tokens * 2, 4096))
                    reason = (
                        "上一轮输出因长度上限未生成正文"
                        if response.finish_reason == "length"
                        else "上一轮未生成有效正文"
                    )
                    return await self._forced_answer(
                        session=session,
                        tracer=tracer,
                        on_text=on_text,
                        reason=reason,
                        max_tokens_override=fallback_max_tokens,
                        deadline=deadline,
                    )
                answer = response.content.strip()
                # 复杂多跳或长流程回答且剩余时间充足时再做一次事实核验，修正缺少依据或冲突遗漏的陈述。
                verify_remaining = deadline - time.monotonic()
                if (
                    self.config.verify_answers
                    and len(session.tool_history)
                    >= max(1, self.config.verify_min_tool_calls)
                    and len(answer) >= self.config.verify_min_chars
                    and verify_remaining > reserve_seconds
                ):
                    answer = await self._verify_answer(
                        session=session,
                        draft=answer,
                        tracer=tracer,
                        deadline=deadline,
                    )
                # 输出前移除打不开的链接，避免把失效地址交给用户。
                if self.config.verify_links:
                    answer = await self._ensure_working_links(
                        session=session,
                        answer=answer,
                        tracer=tracer,
                    )
                    if on_text is not None:
                        on_text(answer)
                # 把 assistant 最终答案加入会话上下文。
                session.add_message(
                    ChatMessage(
                        role="assistant",
                        content=answer,
                    )
                )
                # 返回最终答案。
                return answer
            # 将 assistant 的工具调用消息加入上下文。
            session.add_message(
                ChatMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )
            # 为每次工具调用生成上下文。
            tool_context = ToolContext(
                session_id=session.session_id,
                tracer=tracer,
                services=self.services,
            )
            # 先按预算拆分可执行调用、单轮并发节流调用和已超总预算调用。
            executable: list[ToolCall] = []
            throttled: list[ToolCall] = []
            limited: list[ToolCall] = []
            turn_searches = 0
            for call in response.tool_calls:
                if call.name == "websearch":
                    if search_calls >= self.config.max_search_calls:
                        limited.append(call)
                        continue
                    if turn_searches >= self.config.max_searches_per_turn:
                        throttled.append(call)
                        continue
                    search_calls += 1
                    turn_searches += 1
                elif call.name in {"web_fetch", "crawl_webpage"}:
                    if fetch_calls >= self.config.max_fetch_calls:
                        limited.append(call)
                        continue
                    fetch_calls += 1
                executable.append(call)
            # 工具调用彼此独立时并发执行；gather 保持返回顺序与模型请求一致。
            records = await asyncio.gather(
                *(
                    self._execute_tool_call(
                        call=call,
                        iteration=iteration,
                        context=tool_context,
                        tracer=tracer,
                    )
                    for call in executable
                )
            )
            record_by_id = {record.call_id: record for record in records}
            # 参数校验失败未实际触发外部请求，不扣除本次搜索/抓取预算。
            for record in records:
                if record.success:
                    continue
                error_info = record.structured_data.get("error")
                error_code = (
                    error_info.get("error_code")
                    if isinstance(error_info, dict)
                    else None
                )
                if error_code == "TOOL_VALIDATION_ERROR":
                    if record.tool_name == "websearch":
                        search_calls = max(0, search_calls - 1)
                    elif record.tool_name in {"web_fetch", "crawl_webpage"}:
                        fetch_calls = max(0, fetch_calls - 1)
            for call in throttled:
                reason = (
                    f"单轮最多执行 {self.config.max_searches_per_turn} 次 websearch"
                    "（多角度检索请放入 additional_queries），"
                    "本次未扣除搜索总预算，请在阅读本轮结果后于下一轮继续调用 websearch 检索具体人物背景或文档细节。"
                )
                record_by_id[call.id] = ToolExecutionRecord(
                    call_id=call.id,
                    tool_name=call.name,
                    arguments=call.arguments,
                    success=False,
                    content=f"TOOL_DEFERRED: {reason}",
                    elapsed_ms=0,
                    structured_data={"deferred_to_next_turn": True, "reason": reason},
                )
                await tracer.emit(
                    "tool.skipped",
                    iteration=iteration,
                    call_id=call.id,
                    tool_name=call.name,
                    reason=reason,
                )
            for call in limited:
                reason = (
                    "搜索次数已达上限"
                    if call.name == "websearch"
                    else "网页读取次数已达上限"
                )
                record_by_id[call.id] = self._budget_record(call, reason)
                await tracer.emit(
                    "tool.skipped",
                    iteration=iteration,
                    call_id=call.id,
                    tool_name=call.name,
                    reason=reason,
                )
            image_urls: list[str] = []
            for record in (record_by_id[call.id] for call in response.tool_calls):
                session.record_tool(record)
                session.add_message(
                    ChatMessage(
                        role="tool",
                        content=record.content,
                        tool_call_id=record.call_id,
                        name=record.tool_name,
                    )
                )
                if record.success and record.tool_name == "inspect_image":
                    image_url = record.structured_data.get("data_url")
                    if isinstance(image_url, str) and image_url.startswith("data:image/"):
                        image_urls.append(image_url)
            if image_urls:
                image_blocks = "\n".join(
                    f"![网页图片]({image_url})" for image_url in image_urls
                )
                session.add_message(
                    ChatMessage(role="user", content=image_blocks)
                )
            # 单一字段题拿到原文后继续搜索通常只会拖慢并引入噪声；
            # 按题目输出契约立即进入无工具收尾。
            if self._should_force_after_tool_results(user_message, session):
                await tracer.emit(
                    "agent.answer_contract.force",
                    tool_calls=len(session.tool_history),
                )
                return await self._forced_answer(
                    session=session,
                    tracer=tracer,
                    on_text=on_text,
                    reason="任务要求简短字段，已取得网页原文，请直接按题目格式作答",
                    deadline=deadline,
                )
            if limited:
                await tracer.emit(
                    "agent.tool_budget.exhausted",
                    iteration=iteration,
                    search_calls=search_calls,
                    fetch_calls=fetch_calls,
                )
                remaining_tools = self._available_tool_specs(
                    search_calls=search_calls,
                    fetch_calls=fetch_calls,
                )
                # 当所有注册工具均已耗尽预算，或本轮模型仅请求已被限流的工具（无可实际执行调用）时立即收尾作答。
                if not remaining_tools or not executable:
                    return await self._forced_answer(
                        session=session,
                        tracer=tracer,
                        on_text=on_text,
                        reason="搜索或网页读取次数已达上限",
                        deadline=deadline,
                    )
        # 所有轮次都用于工具调用。只要已经拿到工具结果，就强制模型收尾作答。
        if session.tool_history:
            await tracer.emit(
                "agent.max_steps.fallback",
                max_steps=self.config.max_steps,
                tool_calls=len(session.tool_history),
            )
            return await self._forced_answer(
                session=session,
                tracer=tracer,
                on_text=on_text,
                deadline=deadline,
            )
        # 没有任何工具结果时只能返回失败。
        raise AgentMaxStepsError(
            f"Agent 在 {self.config.max_steps} 轮内未给出最终答案",
            details={
                "max_steps": self.config.max_steps,
                "tool_calls": len(session.tool_history),
            },
        )

    def _available_tool_specs(
        self,
        *,
        search_calls: int,
        fetch_calls: int,
    ) -> list[ToolSpec]:
        """按当前轮次的预算占用情况，过滤已达到上限的工具描述。"""

        specs: list[ToolSpec] = []
        for spec in self.registry.list_specs():
            if spec.name == "websearch" and search_calls >= self.config.max_search_calls:
                continue
            if (
                spec.name in {"web_fetch", "crawl_webpage"}
                and fetch_calls >= self.config.max_fetch_calls
            ):
                continue
            specs.append(spec)
        return specs

    @staticmethod
    def _looks_like_tool_markup(content: str) -> bool:
        """识别模型误把文本工具调用当成最终答案的情况。"""

        return bool(
            re.search(
                r"<tool[_-]?call\b|<invoke\s+name=|<function\s*=",
                content,
                flags=re.IGNORECASE,
            )
        )

    @staticmethod
    def _should_force_after_tool_results(
        user_message: str,
        session: AgentSession,
    ) -> bool:
        """判断是否已满足简短字段题的直接收尾条件。"""

        markers = ("只返回", "仅返回", "只输出", "仅输出", "only return", "return only")
        if not any(marker in user_message.lower() for marker in markers):
            return False
        return any(
            record.success
            and record.tool_name in {"web_fetch", "crawl_webpage"}
            and bool(record.content.strip())
            for record in session.tool_history
        )

    @staticmethod
    def _messages_with_budget_notice(
        messages: list[ChatMessage],
        *,
        search_exhausted: bool,
        fetch_exhausted: bool,
    ) -> list[ChatMessage]:
        """在不修改历史 tool 消息的前提下，向 system 消息动态追加已耗尽工具的提示。"""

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

    @staticmethod
    def _normalize_answer_url(raw_url: str) -> str:
        """去掉模型写作时粘在 URL 末尾的标点。"""

        return raw_url.rstrip(_URL_TRAILING)

    @classmethod
    def _extract_answer_urls(cls, answer: str) -> list[str]:
        """提取回答里所有 HTTP(S) 链接，保持首次出现顺序并去重。"""

        urls: list[str] = []
        for match in _MARKDOWN_LINK_PATTERN.finditer(answer):
            urls.append(cls._normalize_answer_url(match.group(2)))
        for match in _URL_PATTERN.finditer(answer):
            urls.append(cls._normalize_answer_url(match.group(0)))
        return list(dict.fromkeys(url for url in urls if url))

    @staticmethod
    def _link_is_working(url: str, results: dict[str, Any]) -> bool:
        """只有明确返回可访问状态的链接才保留。"""

        result = results.get(url)
        return bool(result is not None and getattr(result, "ok", False))

    @classmethod
    def _remove_failed_links(
        cls,
        answer: str,
        results: dict[str, Any],
    ) -> str:
        """从 Markdown 链接和裸 URL 中移除不可访问地址。"""

        def replace_markdown(match: re.Match[str]) -> str:
            url = cls._normalize_answer_url(match.group(2))
            if cls._link_is_working(url, results):
                return match.group(0)
            return f"{match.group(1).strip()}（原链接无法访问）"

        def replace_bare(match: re.Match[str]) -> str:
            url = cls._normalize_answer_url(match.group(0))
            if cls._link_is_working(url, results):
                return match.group(0)
            return "（原链接无法访问）"

        without_markdown_failures = _MARKDOWN_LINK_PATTERN.sub(replace_markdown, answer)
        cleaned = _URL_PATTERN.sub(replace_bare, without_markdown_failures)
        cleaned = cleaned.replace("来源：（原链接无法访问）", "来源：原链接无法访问")
        # 多个失效地址落在相邻行时只保留一条提示，避免来源区出现重复占位。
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

    @classmethod
    def _collect_source_candidates(
        cls,
        session: AgentSession,
    ) -> list[tuple[str, str]]:
        """从已执行的工具结果收集可补写的来源，优先已经读取过的页面。"""

        trusted: list[tuple[str, str]] = []
        untrusted: list[tuple[str, str]] = []
        seen: set[str] = set()

        def add(url_value: object, title_value: object, *, is_trusted: bool) -> None:
            if not isinstance(url_value, str):
                return
            url = cls._normalize_answer_url(url_value.strip())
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

    async def _ensure_working_links(
        self,
        *,
        session: AgentSession,
        answer: str,
        tracer: TraceRecorder,
    ) -> str:
        """验证最终回答中的链接，并在缺少可用来源时补充已验证地址。"""

        checker = self.services.get("link_checker")
        check_many = getattr(checker, "check_many", None)
        if not callable(check_many):
            return answer

        urls = self._extract_answer_urls(answer)
        if not urls and not session.tool_history:
            return answer
        try:
            results = await check_many(urls) if urls else {}
        except Exception as exc:
            logger.warning("链接可用性检查失败，保留原回答: {}", exc)
            await tracer.emit("agent.links.failed", message=str(exc))
            return answer

        cleaned = self._remove_failed_links(answer, results)
        working = [url for url in urls if self._link_is_working(url, results)]
        failed = [url for url in urls if not self._link_is_working(url, results)]
        appended = 0

        if not working and session.tool_history:
            candidates = [
                (url, title)
                for url, title in self._collect_source_candidates(session)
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
                if self._link_is_working(url, candidate_results)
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

    def _verification_context(self, session: AgentSession) -> list[ChatMessage]:
        """为核验阶段构造独立的紧凑上下文，避免重复发送完整搜索历史。"""

        budget = min(self.config.max_context_chars, 22_000)
        messages = [message.model_copy(deep=True) for message in session.messages]
        self._compact_earlier_tool_batches(
            messages,
            max_context_chars=budget,
        )
        excess = self._context_size(messages) - budget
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
            compacted = self._compact_tool_output(content, target_len)
            if len(compacted) >= len(content):
                continue
            messages[index] = messages[index].model_copy(
                update={"content": compacted}
            )
            excess -= len(content) - len(compacted)
        return messages

    async def _verify_answer(
        self,
        *,
        session: AgentSession,
        draft: str,
        tracer: TraceRecorder,
        deadline: float | None = None,
    ) -> str:
        """对工具型回答做一次保守的事实核验，失败时保留原答案。"""

        await tracer.emit("agent.verification.started", draft_chars=len(draft))
        verification_messages = self._verification_context(session)
        await tracer.emit(
            "agent.verification.context_compacted",
            original_chars=self._context_size(session.messages),
            verification_chars=self._context_size(verification_messages),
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
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            stream=False,
        )
        session.model_calls += 1
        await tracer.emit(
            "model.prompt",
            iteration=session.model_calls,
            model=self.adapter.model_name,
            messages=[message.model_dump(mode="json") for message in request.messages],
            tools=[],
            verification=True,
        )
        try:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                verify_timeout = min(60.0, max(10.0, remaining - 2.0))
                response = await asyncio.wait_for(
                    self.adapter.complete(request),
                    timeout=verify_timeout,
                )
            else:
                response = await self.adapter.complete(request)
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

    async def _forced_answer(
        self,
        *,
        session: AgentSession,
        tracer: TraceRecorder,
        on_text: Callable[[str], None] | None,
        reason: str = "工具调用轮数已达上限",
        max_tokens_override: int | None = None,
        deadline: float | None = None,
    ) -> str:
        """工具轮数耗尽后禁用工具，要求模型基于已有结果给出最终答案。"""

        self._trim_context(session)
        nudge = ChatMessage(
            role="user",
            content=(
                f"{reason}。请只依据当前对话中已经获得的工具结果"
                "直接给出最终答案，不要再请求工具。请精简思考路径，立即输出"
                "最终答案，不要冗长复述已有内容。即使所有工具都失败，也必须"
                "基于你已有的知识给出尽可能准确的回答，并明确标注未能联网核实、"
                "信息可能过期。不要只说明失败原因，不要编造工具结果。"
            ),
        )
        stream_answer = on_text is not None and not self.config.verify_links
        current_max_tokens = min(
            32768,
            max(self.config.max_tokens * 2, 4096),
        )
        if max_tokens_override is not None:
            current_max_tokens = min(32768, max_tokens_override)
        retried_length = False

        while True:
            request = ModelRequest(
                messages=[*session.messages, nudge],
                tools=[],
                temperature=self.config.temperature,
                max_tokens=current_max_tokens,
                stream=stream_answer,
            )
            session.model_calls += 1
            await tracer.emit(
                "model.prompt",
                iteration=session.model_calls,
                model=self.adapter.model_name,
                messages=[message.model_dump(mode="json") for message in request.messages],
                tools=[],
            )
            try:
                if not stream_answer:
                    response = await self.adapter.complete(request)
                else:
                    response = await self._complete_streaming(request, on_text)
            except Exception as exc:
                fallback_answer = self._tool_evidence_answer(session)
                if fallback_answer is None:
                    raise
                logger.warning("强制收尾模型调用异常，回退为已获工具证据摘要: {}", exc)
                await tracer.emit(
                    "model.response",
                    iteration=session.model_calls,
                    content=fallback_answer,
                    tool_calls=[],
                    finish_reason="stop",
                    usage=TokenUsage().model_dump(mode="json"),
                    streamed=False,
                    fallback=True,
                )
                if on_text is not None:
                    on_text(fallback_answer)
                session.add_message(ChatMessage(role="assistant", content=fallback_answer))
                return fallback_answer
            await tracer.emit(
                "model.response",
                iteration=session.model_calls,
                content=response.content,
                tool_calls=[],
                finish_reason=response.finish_reason,
                usage=response.usage.model_dump(mode="json"),
                streamed=stream_answer,
            )
            if (
                response.content
                and response.content.strip()
                and not self._looks_like_tool_markup(response.content)
            ):
                answer = response.content.strip()
                if self.config.verify_links:
                    answer = await self._ensure_working_links(
                        session=session,
                        answer=answer,
                        tracer=tracer,
                    )
                    if on_text is not None:
                        on_text(answer)
                session.add_message(
                    ChatMessage(role="assistant", content=answer)
                )
                return answer

            remaining_seconds = (
                deadline - time.monotonic() if deadline is not None else 0.0
            )
            if (
                response.finish_reason == "length"
                and (not response.content or not response.content.strip())
                and not retried_length
                and remaining_seconds > 20.0
            ):
                previous_max_tokens = current_max_tokens
                current_max_tokens = min(32768, previous_max_tokens * 2)
                retried_length = True
                logger.warning(
                    "强制收尾因 max_tokens=length 返回空正文，扩大输出上限重试 "
                    "previous_max_tokens={} retry_max_tokens={} remaining_seconds={:.1f}",
                    previous_max_tokens,
                    current_max_tokens,
                    remaining_seconds,
                )
                await tracer.emit(
                    "agent.forced_answer.retry",
                    previous_max_tokens=previous_max_tokens,
                    retry_max_tokens=current_max_tokens,
                    remaining_seconds=round(remaining_seconds, 2),
                )
                continue

            fallback_answer = self._tool_evidence_answer(session)
            if fallback_answer is not None:
                logger.warning("强制收尾模型未返回有效正文，回退为已获工具证据摘要")
                await tracer.emit(
                    "model.response",
                    iteration=session.model_calls,
                    content=fallback_answer,
                    tool_calls=[],
                    finish_reason="stop",
                    usage=TokenUsage().model_dump(mode="json"),
                    streamed=False,
                    fallback=True,
                )
                if on_text is not None:
                    on_text(fallback_answer)
                session.add_message(
                    ChatMessage(role="assistant", content=fallback_answer)
                )
                return fallback_answer
            raise AgentMaxStepsError(
                "工具调用达到上限，模型仍未能给出有效答案",
                details={
                    "max_steps": self.config.max_steps,
                    "tool_calls": len(session.tool_history),
                },
            )

    @staticmethod
    def _tool_evidence_answer(session: AgentSession) -> str | None:
        """模型无法收尾时，用最近的成功工具证据构造可提交答案。"""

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

    @staticmethod
    def _budget_record(call: ToolCall, reason: str) -> ToolExecutionRecord:
        """为超过预算的工具调用生成一条可回填的失败记录。"""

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

    async def _complete_streaming(
        self,
        request: ModelRequest,
        on_text: Callable[[str], None],
    ) -> ModelResponse:
        """消费适配器流式事件，把文本增量交给调用方并聚合出完整响应。"""

        text_parts: list[str] = []
        tool_buffers: dict[int, dict[str, str]] = {}
        usage = TokenUsage()
        finish_reason: str | None = None
        async for event in self.adapter.stream(request):
            if event.event_type == "text_delta" and event.text:
                text_parts.append(event.text)
                on_text(event.text)
            elif event.event_type == "tool_call_delta" and event.tool_call:
                index = int(event.tool_call.get("index") or 0)
                buffer = tool_buffers.setdefault(
                    index,
                    {"id": "", "name": "", "arguments": ""},
                )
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
            model=self.adapter.model_name,
        )

    def _repair_incomplete_tool_calls(self, session: AgentSession) -> None:
        """补全被超时或取消打断的工具调用，保证下一轮消息序列合法。"""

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

    @staticmethod
    def _compact_websearch_output(content: str, max_chars: int) -> str:
        """结构化折叠 websearch 输出：先移除较早预读正文，再按条目均匀缩短摘要，保留全量来源链接。"""

        if len(content) <= max_chars:
            return content

        # 第一阶段：先移除末尾大块预读摘录，通常即可在不丢失任何搜索条目的前提下大幅瘦身。
        prefetch_marker = "\n\n深层正文摘录"
        without_prefetch = content
        if prefetch_marker in content:
            head, _tail = content.split(prefetch_marker, 1)
            candidate = head.rstrip() + "\n\n[较早预读正文已折叠]"
            if len(candidate) <= max_chars:
                return candidate
            without_prefetch = candidate

        # 第二阶段：按编号条目均匀压缩各条摘要，保证第 1..N 条的标题、日期与来源 URL 完整可见。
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
            else:
                if items:
                    footer_lines.append(line)
                else:
                    header_lines.append(line)
        if current_item is not None:
            items.append(current_item)

        if not items:
            suffix = "\n...[较早工具输出已裁剪以控制上下文长度]"
            keep = max(200, max_chars - len(suffix))
            return content[:keep].rstrip() + suffix

        # 提取每条目的固定骨架（标题/日期/来源）与可裁剪摘要正文。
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

    @classmethod
    def _compact_tool_output(cls, content: str, max_chars: int) -> str:
        """按工具输出类型选择结构化或前缀折叠策略。"""

        if len(content) <= max_chars:
            return content
        if content.startswith("搜索关键词："):
            return cls._compact_websearch_output(content, max_chars)
        suffix = "\n...[较早工具输出已裁剪以控制上下文长度]"
        keep = max(200, max_chars - len(suffix))
        if len(content) <= keep + len(suffix):
            return content
        return content[:keep].rstrip() + suffix

    @classmethod
    def _compact_earlier_tool_batches(
        cls,
        messages: list[ChatMessage],
        *,
        max_context_chars: int,
    ) -> None:
        """仅当当前上下文接近上限时，才折叠较早批次工具输出以控制预算并保留前序线索。"""

        if cls._context_size(messages) <= int(max_context_chars * 0.75):
            return

        last_user = max(
            (
                index
                for index, message in enumerate(messages)
                if message.role == "user"
                and not (message.content or "").startswith("![网页图片](")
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
                compacted = cls._compact_tool_output(content, max_earlier_chars)
                if compacted != content:
                    messages[index] = messages[index].model_copy(
                        update={"content": compacted}
                    )

    def _trim_context(self, session: AgentSession) -> int:
        """在逼近预算时折叠较早工具批次输出，并在超预算时按完整轮次与工具长度裁剪。"""

        self._compact_earlier_tool_batches(
            session.messages,
            max_context_chars=self.config.max_context_chars,
        )
        messages = session.messages
        if self._context_size(messages) <= self.config.max_context_chars:
            return 0
        user_indices = [
            position
            for position, message in enumerate(messages)
            if message.role == "user"
            and not (message.content or "").startswith("![网页图片](")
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
            if self._context_size(candidate) > self.config.max_context_chars:
                break
            keep_from -= 1
        kept = head + [
            message
            for start, end in turns[keep_from:]
            for message in messages[start:end]
        ]
        removed = len(messages) - len(kept)
        excess = self._context_size(kept) - self.config.max_context_chars
        if excess > 0:
            tool_indices = [
                index for index, message in enumerate(kept) if message.role == "tool"
            ]
            # 单轮内工具输出超预算时，优先压缩较早的工具返回，尽量完整保留最新一条。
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
                compacted = self._compact_tool_output(content, target_len)
                if len(compacted) >= len(content):
                    continue
                kept[index] = kept[index].model_copy(
                    update={"content": compacted}
                )
                excess -= len(content) - len(compacted)
        session.messages = kept
        return removed

    @staticmethod
    def _context_size(messages: list[ChatMessage]) -> int:
        """估算消息占用的字符预算，工具参数和角色字段也计入。"""

        total = 0
        for message in messages:
            total += Agent._text_context_size(message.content or "")
            total += Agent._text_context_size(message.name or "")
            total += 32
            for call in message.tool_calls:
                total += Agent._text_context_size(call.raw_arguments)
                total += Agent._text_context_size(call.name)
                total += 32
        return total

    @staticmethod
    def _text_context_size(text: str) -> int:
        """按固定开销计入图片 data URL，其余文本按字符数估算。"""

        if not text:
            return 0
        redacted = redact_data_urls(text)
        return len(redacted) + image_data_url_context_cost(text)

    async def _execute_tool_call(
        self,
        *,
        call: ToolCall,
        iteration: int,
        context: ToolContext,
        tracer: TraceRecorder,
    ) -> ToolExecutionRecord:
        """执行并记录一个模型工具调用。"""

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
            raw_result = await self.registry.execute(
                call.name,
                call.arguments,
                context,
            )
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

    def _failed_result(
        self,
        *,
        session: AgentSession,
        task: str,
        started: float,
        error: HarnessError,
    ) -> AgentRunResult:
        """把异常转换成统一的失败结果。"""

        # 计算耗时。
        elapsed_ms = int((time.monotonic() - started) * 1000)
        # 返回可 JSON 序列化的结果。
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

