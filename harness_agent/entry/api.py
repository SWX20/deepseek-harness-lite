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
from contextlib import asynccontextmanager
# secrets 用于常量时间比较 API Token。
import secrets
# Any 用于 app.state 动态属性。
from typing import Any

# FastAPI 相关类型。
from fastapi import FastAPI, HTTPException, Request
# Pydantic 请求模型。
from pydantic import BaseModel, Field
# 异步 Runtime 装配。
from harness_agent.bootstrap import Runtime, build_runtime_async
# 配置加载。
from harness_agent.config import Settings, load_settings
# 最终结果模型。
from harness_agent.core.schemas import AgentRunResult

class TaskRequest(BaseModel):
    """提交任务的请求体。"""

    # 任务文本必须非空且有长度上限，避免误传超大 prompt。
    task: str = Field(
        min_length=1,
        max_length=20000,
        description="要执行的调研任务",
    )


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

