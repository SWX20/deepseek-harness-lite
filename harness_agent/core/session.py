"""任务会话管理。

每个任务拥有独立 AgentSession，保存消息上下文、工具轨迹、状态和耗时。
SessionManager 只负责创建与查找，不参与 Agent 决策，职责边界清晰。
"""

# asyncio 锁保证并发创建和查找时字典状态一致。
import asyncio
# datetime 用于记录任务起止时间。
from datetime import datetime, timedelta, timezone
# Literal 限定会话状态。
from typing import Literal
# uuid4 生成全局唯一会话 ID。
from uuid import uuid4

# Pydantic 模型提供字段校验和 JSON 序列化。
from pydantic import BaseModel, ConfigDict, Field

# 导入共享消息和工具轨迹模型。
from harness_agent.core.schemas import ChatMessage, ToolExecutionRecord


def now_utc() -> datetime:
    """返回带 UTC 时区的当前时间。"""

    # timezone.utc 避免 naive datetime 在数据库和 API 间产生歧义。
    return datetime.now(timezone.utc)


class AgentSession(BaseModel):
    """一次独立 Agent 任务的完整状态。"""

    # 启用字段赋值校验，防止状态被随意改成非法值。
    model_config = ConfigDict(validate_assignment=True)

    # 会话 ID 默认自动生成，测试时可以注入固定值。
    session_id: str = Field(default_factory=lambda: uuid4().hex)
    # 原始任务文本。
    task: str = Field(min_length=1)
    # 当前状态只允许明确枚举。
    status: Literal["running", "completed", "failed"] = "running"
    # 对话消息是模型下一轮推理的上下文。
    messages: list[ChatMessage] = Field(default_factory=list)
    # 工具执行轨迹用于调试和面试展示。
    tool_history: list[ToolExecutionRecord] = Field(default_factory=list)
    # 模型调用次数。
    model_calls: int = Field(default=0, ge=0)
    # 创建时间。
    created_at: datetime = Field(default_factory=now_utc)
    # 最近一次活跃时间，用于空闲会话回收。
    last_active_at: datetime = Field(default_factory=now_utc)
    # 完成或失败时间。
    finished_at: datetime | None = None
    # 失败原因摘要。
    error: str | None = None

    def add_message(self, message: ChatMessage) -> None:
        """添加一条经过校验的对话消息。"""

        # append 是 O(1)，项目上下文长度有限，不需要额外数据结构。
        self.messages.append(message)
        # 任何新消息都代表会话仍在使用。
        self.last_active_at = now_utc()

    def record_tool(self, record: ToolExecutionRecord) -> None:
        """记录一次工具调用结果。"""

        # 工具轨迹与对话消息分开保存，便于统计调用成功率。
        self.tool_history.append(record)

    def mark_completed(self) -> None:
        """把会话标记为成功完成。"""

        # 更新状态。
        self.status = "completed"
        # 记录结束时间。
        self.finished_at = now_utc()

    def mark_failed(self, error: str) -> None:
        """把会话标记为失败并保存原因。"""

        # 更新失败状态。
        self.status = "failed"
        # 保存可读错误。
        self.error = error
        # 记录结束时间。
        self.finished_at = now_utc()

    def elapsed_ms(self) -> int:
        """计算会话持续时间，未结束时以当前时间计算。"""

        # 已结束使用 finished_at，否则使用当前时间。
        end = self.finished_at or now_utc()
        # total_seconds 乘 1000 后转整数毫秒。
        return max(0, int((end - self.created_at).total_seconds() * 1000))


class SessionManager:
    """内存会话管理器。

    本项目定位单机最小版本，因此会话只保存在内存中；生产环境可以把这里替换成
    Redis/MySQL 实现，而 Agent 不需要改代码。
    """

    def __init__(
        self,
        *,
        max_sessions: int = 200,
        ttl_seconds: float = 7200.0,
    ) -> None:
        """初始化空会话表。"""

        if max_sessions < 1:
            raise ValueError("max_sessions 必须大于 0")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds 必须大于 0")
        # 字典键是 session_id，值是完整会话对象。
        self._sessions: dict[str, AgentSession] = {}
        # 内存中最多保留的会话数，超过后淘汰最久未活跃的会话。
        self._max_sessions = max_sessions
        # 空闲超过该秒数的会话会在下一次访问时被回收。
        self._ttl = timedelta(seconds=ttl_seconds)
        # 锁保护字典修改。
        self._lock = asyncio.Lock()

    def _purge_expired_locked(self, now: datetime) -> None:
        """在已持有锁的前提下删除空闲超时的会话。"""

        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if now - session.last_active_at > self._ttl
        ]
        for session_id in expired:
            del self._sessions[session_id]

    def _evict_oldest_locked(self) -> None:
        """在容量已满时淘汰最久未活跃的会话，腾出一个位置。"""

        while len(self._sessions) >= self._max_sessions:
            oldest_id = min(
                self._sessions,
                key=lambda session_id: self._sessions[session_id].last_active_at,
            )
            del self._sessions[oldest_id]

    async def create(self, task: str) -> AgentSession:
        """为新任务创建独立会话。"""

        # 加锁写入共享字典。
        async with self._lock:
            # 先回收空闲会话，再按容量上限淘汰最旧会话。
            self._purge_expired_locked(now_utc())
            if len(self._sessions) >= self._max_sessions:
                self._evict_oldest_locked()
            # 构造 Pydantic 对象时 task 必须非空。
            session = AgentSession(task=task)
            # session_id 由 uuid4 生成，碰撞概率可以忽略。
            self._sessions[session.session_id] = session
        # 返回可变会话对象供 Agent 更新。
        return session

    async def get(self, session_id: str) -> AgentSession | None:
        """按 ID 查找会话，不存在时返回 None。"""

        # 读取字典同样加锁，保证与写入操作的可见性一致。
        async with self._lock:
            # 访问时顺带回收空闲会话。
            self._purge_expired_locked(now_utc())
            # get 避免 KeyError。
            return self._sessions.get(session_id)

    async def count(self) -> int:
        """返回当前内存中的会话数量，供测试和指标使用。"""

        # 加锁读取，避免并发迭代问题。
        async with self._lock:
            # 统计前先清理超时会话。
            self._purge_expired_locked(now_utc())
            # 返回字典长度。
            return len(self._sessions)

