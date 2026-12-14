"""FastAPI 极简任务接口。

启动：
    python -m harness_agent.entry.api
接口：
    POST /tasks          提交 Agent 任务
    GET  /health         健康检查
    GET  /sessions/{id}  查询内存会话
"""

# asyncio 用于并发信号量和异步任务。
import asyncio
# asynccontextmanager 定义 FastAPI lifespan。
from contextlib import asynccontextmanager, suppress
import json
from pathlib import Path
# secrets 用于常量时间比较 API Token。
import secrets
# Any 用于 app.state 动态属性。
from typing import Any
from urllib.parse import urlsplit

# FastAPI 相关类型。
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
# Pydantic 请求模型。
from pydantic import BaseModel, Field
# 异步 Runtime 装配。
from harness_agent.bootstrap import Runtime, build_runtime_async
# 配置加载。
from harness_agent.config import Settings, load_settings
# 最终结果模型。
from harness_agent.core.schemas import AgentRunResult
from harness_agent.core.session import AgentSession


WEB_DIR = Path(__file__).resolve().parents[1] / "web"

class TaskRequest(BaseModel):
    """提交任务的请求体。"""

    # 任务文本必须非空且有长度上限，避免误传超大 prompt。
    task: str = Field(
        min_length=1,
        max_length=20000,
        description="要执行的调研任务",
    )


class DemoTaskRequest(TaskRequest):
    """网页 Demo 请求，可请求服务端注入内置样例地址。"""

    use_sample: bool = False


class HealthResponse(BaseModel):
    """健康检查返回。"""

    # 进程是否可用。
    status: str
    # 当前模型提供商。
    provider: str
    # 当前模型名。
    model: str
    # 存储是否可用。
    storage: bool
    # 已发现工具。
    tools: list[str]


class _QueueFullError(Exception):
    """任务排队数超过配置上限时抛出。"""


def _truncate(value: Any, limit: int) -> str:
    """把工具输出压缩成适合网页时间线展示的短文本。"""

    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}..."


def _source_from_mapping(
    item: dict[str, Any],
    *,
    fallback_kind: str,
) -> dict[str, str] | None:
    """把搜索或抓取结构化数据转换成统一来源条目。"""

    url = str(
        item.get("final_url")
        or item.get("url")
        or item.get("requested_url")
        or ""
    ).strip()
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return {
        "url": url,
        "title": str(item.get("title") or parsed.netloc),
        "kind": str(item.get("source") or fallback_kind),
    }


def _extract_sources(structured_data: dict[str, Any]) -> list[dict[str, str]]:
    """从单个工具结果中提取可点击来源。"""

    sources: list[dict[str, str]] = []
    for item in structured_data.get("results") or []:
        if isinstance(item, dict):
            source = _source_from_mapping(item, fallback_kind="搜索")
            if source:
                sources.append(source)
    for item in structured_data.get("prefetched_pages") or []:
        if isinstance(item, dict):
            source = _source_from_mapping(item, fallback_kind="网页")
            if source:
                sources.append(source)
    if any(
        key in structured_data
        for key in ("final_url", "requested_url", "status_code")
    ):
        source = _source_from_mapping(structured_data, fallback_kind="网页")
        if source:
            sources.append(source)
    return sources


def _collect_sources(session: AgentSession | None) -> list[dict[str, str]]:
    """汇总会话工具轨迹中的来源并去重。"""

    if session is None:
        return []
    seen: set[str] = set()
    sources: list[dict[str, str]] = []
    for record in session.tool_history:
        for source in _extract_sources(record.structured_data):
            if source["url"] in seen:
                continue
            seen.add(source["url"])
            sources.append(source)
            if len(sources) >= 8:
                return sources
    return sources


def _public_demo_event(record: dict[str, Any]) -> dict[str, Any] | None:
    """把完整 tracing 事件裁剪成浏览器可安全展示的事件。"""

    event = str(record.get("event") or "")
    payload = record.get("payload") or {}
    common = {
        "sequence": record.get("sequence"),
        "timestamp": record.get("timestamp"),
    }
    if event == "agent.turn.started":
        return {
            **common,
            "type": "started",
            "model": payload.get("model"),
            "tools": payload.get("tools") or [],
        }
    if event == "model.response":
        tool_names = [
            str(call.get("name") or "")
            for call in (payload.get("tool_calls") or [])
            if isinstance(call, dict)
        ]
        return {
            **common,
            "type": "model",
            "iteration": payload.get("iteration"),
            "finish_reason": payload.get("finish_reason"),
            "tool_calls": tool_names,
            "usage": payload.get("usage") or {},
        }
    if event == "tool.call":
        arguments = payload.get("arguments") or {}
        detail = (
            str(arguments.get("query") or "")
            or str(arguments.get("url") or "")
            or _truncate(json.dumps(arguments, ensure_ascii=False), 180)
        )
        return {
            **common,
            "type": "tool_start",
            "tool": payload.get("tool_name"),
            "iteration": payload.get("iteration"),
            "detail": detail,
        }
    if event == "tool.result":
        structured_data = payload.get("structured_data") or {}
        results = structured_data.get("results") or []
        title = str(structured_data.get("title") or "").strip()
        markdown = str(structured_data.get("markdown") or "").strip()
        if title and markdown:
            detail = f"{title} · 清洗后 {len(markdown)} 字符"
        elif results:
            detail = f"获得 {len(results)} 条候选来源"
        else:
            detail = _truncate(payload.get("content"), 220)
        return {
            **common,
            "type": "tool_result",
            "tool": payload.get("tool_name"),
            "iteration": payload.get("iteration"),
            "success": bool(payload.get("success")),
            "elapsed_ms": payload.get("elapsed_ms") or 0,
            "detail": detail,
            "sources": _extract_sources(structured_data),
        }
    if event == "tool.skipped":
        return {
            **common,
            "type": "tool_skipped",
            "tool": payload.get("tool_name"),
            "detail": payload.get("reason"),
        }
    if event.startswith("agent.verification."):
        return {
            **common,
            "type": "verification",
            "stage": event.rsplit(".", 1)[-1],
            "detail": payload.get("message") or "正在核对工具结果与最终回答",
        }
    if event.startswith("agent.links."):
        return {
            **common,
            "type": "verification",
            "stage": event.rsplit(".", 1)[-1],
            "detail": payload.get("message") or "正在检查回答中的来源链接",
        }
    if event in {
        "agent.deadline_reserve.fallback",
        "agent.max_steps.fallback",
        "agent.empty_response.fallback",
        "agent.tool_budget.exhausted",
    }:
        return {
            **common,
            "type": "notice",
            "detail": "已触发收尾保护，基于现有结果生成最终回答",
        }
    if event in {"exception", "agent.turn.cancelled"}:
        return {
            **common,
            "type": "error",
            "detail": payload.get("message") or "任务未正常完成",
        }
    return None


def _ndjson(payload: dict[str, Any]) -> str:
    """序列化一行 NDJSON 响应。"""

    return json.dumps(payload, ensure_ascii=False, default=str) + "\n"


class _TaskGate:
    """限制并发任务数，并拒绝超过排队上限的新请求。"""

    def __init__(self, concurrency: int, max_queued: int) -> None:
        self._semaphore = asyncio.Semaphore(concurrency)
        self._max_queued = max_queued
        self._waiting = 0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """获取执行槽位，队列已满时立即拒绝。"""

        async with self._lock:
            if self._semaphore.locked() and self._waiting >= self._max_queued:
                raise _QueueFullError
            self._waiting += 1
        try:
            await self._semaphore.acquire()
        finally:
            async with self._lock:
                self._waiting -= 1

    def release(self) -> None:
        """释放执行槽位。"""

        self._semaphore.release()


def create_app(settings: Settings | None = None) -> FastAPI:
    """创建 FastAPI 应用，便于测试注入配置。"""

    # 允许外部传入测试配置，否则从环境加载。
    active_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """管理 Runtime 的启动和关闭。"""

        # 异步初始化 Agent 和存储。
        runtime = await build_runtime_async(active_settings)
        # 保存到 app.state，路由通过 Request 获取。
        app.state.runtime = runtime
        # 限制同时执行的 Agent 任务数。
        app.state.task_gate = _TaskGate(
            concurrency=active_settings.api_max_concurrent_tasks,
            max_queued=active_settings.api_max_queued_tasks,
        )
        try:
            # 交出控制权给应用生命周期。
            yield
        finally:
            # 应用关闭时释放连接。
            await runtime.close()

    # 构造应用。
    app = FastAPI(
        title="DeepSeek Harness Lite",
        version="0.1.0",
        description="最小可运行的爬虫智能 Agent 服务",
        lifespan=lifespan,
    )
    # Demo 静态资源不打进 API OpenAPI 文档，避免接口列表被前端文件干扰。
    app.mount(
        "/demo-assets",
        StaticFiles(directory=WEB_DIR),
        name="demo-assets",
    )

    def require_auth(request: Request) -> None:
        """配置了 API_AUTH_TOKEN 时校验 Bearer Token 或 X-API-Key。"""

        expected = active_settings.api_auth_token
        if not expected:
            return
        authorization = request.headers.get("Authorization", "")
        supplied = (
            authorization[7:].strip()
            if authorization.lower().startswith("bearer ")
            else ""
        )
        if not supplied:
            supplied = request.headers.get("X-API-Key", "").strip()
        if not supplied or not secrets.compare_digest(supplied, expected):
            raise HTTPException(
                status_code=401,
                detail="无效或缺失的 API 凭证",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        """返回进程、模型、工具和存储状态。"""

        # 从应用状态读取运行时。
        runtime: Runtime = request.app.state.runtime
        # 返回状态。
        return HealthResponse(
            status="ok",
            provider=active_settings.llm_provider,
            model=runtime.adapter.model_name,
            storage=runtime.storage is not None,
            tools=[spec.name for spec in runtime.registry.list_specs()],
        )

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        """默认进入面试 Demo。"""

        return RedirectResponse(url="/demo", status_code=307)

    @app.get("/demo", include_in_schema=False)
    async def demo_page() -> FileResponse:
        """返回面试演示页面。"""

        return FileResponse(WEB_DIR / "demo.html")

    @app.get("/demo/sample", include_in_schema=False)
    async def demo_sample() -> FileResponse:
        """返回可被 Agent 抓取的本地演示文章。"""

        return FileResponse(WEB_DIR / "sample.html")

    @app.post("/tasks", response_model=AgentRunResult)
    async def run_task(payload: TaskRequest, request: Request) -> AgentRunResult:
        """提交一个独立 Agent 任务。"""

        require_auth(request)
        # 获取运行时。
        runtime: Runtime = request.app.state.runtime
        # 获取并发闸门。
        gate: _TaskGate = request.app.state.task_gate
        try:
            await gate.acquire()
        except _QueueFullError:
            raise HTTPException(
                status_code=503,
                detail="任务队列已满，请稍后重试",
                headers={"Retry-After": "1"},
            )
        try:
            # 执行 Agent。
            result = await runtime.agent.run(payload.task)
        finally:
            gate.release()
        # 任务业务失败仍返回结构化结果，成功与否看 success 字段。
        return result

    @app.post("/demo/tasks/stream")
    async def stream_demo_task(
        payload: DemoTaskRequest,
        request: Request,
    ) -> StreamingResponse:
        """以 NDJSON 流实时返回 Agent 阶段、工具调用和最终结果。"""

        require_auth(request)
        runtime: Runtime = request.app.state.runtime
        gate: _TaskGate = request.app.state.task_gate
        try:
            await gate.acquire()
        except _QueueFullError:
            raise HTTPException(
                status_code=503,
                detail="任务队列已满，请稍后重试",
                headers={"Retry-After": "1"},
            )

        async def event_stream():
            """运行任务并把 tracing 事件压缩后流式发送。"""

            queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

            async def event_sink(record: dict[str, Any]) -> None:
                """把内部 tracing 记录转换成公开网页事件。"""

                public_event = _public_demo_event(record)
                if public_event is not None:
                    await queue.put(public_event)

            task = payload.task
            if payload.use_sample:
                # 使用服务端自身地址，兼容本地端口转发和反向代理。
                sample_url = (
                    f"http://127.0.0.1:{active_settings.api_port}/demo/sample"
                )
                task = f"请读取 {sample_url}。\n{task}"
            run_task = asyncio.create_task(runtime.agent.run(task, on_event=event_sink))
            try:
                yield _ndjson(
                    {
                        "type": "accepted",
                        "provider": active_settings.llm_provider,
                        "model": runtime.adapter.model_name,
                    }
                )
                while not (run_task.done() and queue.empty()):
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=8.0)
                    except asyncio.TimeoutError:
                        yield _ndjson({"type": "ping"})
                        continue
                    yield _ndjson(event)

                result = await run_task
                session = await runtime.sessions.get(result.session_id)
                yield _ndjson(
                    {
                        "type": "result",
                        "result": result.model_dump(mode="json"),
                        "sources": _collect_sources(session),
                    }
                )
            except asyncio.CancelledError:
                run_task.cancel()
                with suppress(asyncio.CancelledError):
                    await run_task
                raise
            except Exception as exc:
                yield _ndjson(
                    {
                        "type": "fatal",
                        "detail": f"Demo 任务异常：{exc}",
                    }
                )
            finally:
                gate.release()

        return StreamingResponse(
            event_stream(),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/sessions/{session_id}")
    async def get_session(
        session_id: str,
        request: Request,
        include_content: bool = False,
    ) -> dict[str, Any]:
        """查询独立会话上下文和工具轨迹。"""

        require_auth(request)
        # 获取运行时。
        runtime: Runtime = request.app.state.runtime
        # 查找会话。
        session = await runtime.sessions.get(session_id)
        # 不存在返回 404。
        if session is None:
            # 标准 HTTP 错误。
            raise HTTPException(status_code=404, detail="session 不存在")
        # model_dump 把 datetime 和嵌套模型转成 JSON 友好结构。
        payload = session.model_dump(mode="json")
        if not include_content:
            # 默认只返回会话元数据和工具摘要，避免把整页正文暴露给普通查询。
            payload.pop("messages", None)
            for record in payload.get("tool_history", []):
                record.pop("structured_data", None)
                content = record.get("content") or ""
                if len(content) > 200:
                    record["content"] = f"{content[:200]}…"
        return payload

    # 返回应用。
    return app


# Uvicorn 可以通过 harness_agent.entry.api:app 直接加载。
app = create_app()


def main() -> None:
    """直接运行本模块时启动 Uvicorn。"""

    # 延迟导入 uvicorn，使仅使用 CLI 时不要求安装 Web 服务依赖。
    import uvicorn

    # 读取配置以确定监听地址。
    settings = load_settings()
    # 启动 ASGI 服务。
    uvicorn.run(
        "harness_agent.entry.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


# 支持 python -m harness_agent.entry.api。
if __name__ == "__main__":
    # 启动服务。
    main()

