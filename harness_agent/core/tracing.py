"""日志与 tracing 模块。

普通日志用于人看，JSONL tracing 用于机器回放。每次 Agent 任务创建独立文件，
记录 prompt、模型响应、工具入参、工具返回值、存储结果和异常。
"""

# asyncio 提供异步锁，避免多个任务同时写文件导致 JSONL 行交错。
import asyncio
# inspect 判断事件监听器是否返回可等待对象。
import inspect
# json 用于序列化 tracing 事件。
import json
# re 用于把不安全的 session_id 字符替换成下划线。
import re
# datetime 和 timezone 生成带时区的时间戳。
from datetime import datetime, timezone
# Any 表示事件负载结构随事件类型变化；Awaitable/Callable 描述事件监听器。
from typing import Any, Awaitable, Callable

# logger 是 loguru 的全局日志对象。
from loguru import logger


TraceEventSink = Callable[[dict[str, Any]], Awaitable[None] | None]

# 图片 data URL 载荷不应按原文进入日志或上下文预算。
_DATA_URL_PATTERN = re.compile(r"data:image/[^;]+;base64,[A-Za-z0-9+/=]+")
# 上下文估算中，每个图片 data URL 只保留固定开销，忽略实际 Base64 长度。
_DATA_URL_CONTEXT_COST = 256


def redact_data_urls(text: str) -> str:
    """把图片 data URL 的 Base64 载荷折叠为可读占位符。"""

    if not text:
        return text
    return _DATA_URL_PATTERN.sub(
        lambda match: f"[image:data_url len={len(match.group(0))}]",
        text,
    )


def count_image_data_urls(text: str) -> int:
    """返回文本中完整图片 data URL 的数量。"""

    if not text:
        return 0
    return len(_DATA_URL_PATTERN.findall(text))


def image_data_url_context_cost(text: str) -> int:
    """返回图片 data URL 在上下文估算中的固定开销总和。"""

    return count_image_data_urls(text) * _DATA_URL_CONTEXT_COST


def utc_now_iso() -> str:
    """返回带时区的 ISO 8601 时间戳。"""

    # astimezone 后 isoformat 可以明确标出 +00:00，避免跨时区排查混乱。
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def configure_logging(
    log_dir: str | Any,
    *,
    console_level: str = "INFO",
    redact_values: tuple[str, ...] = (),
) -> None:
    """配置 loguru 的控制台和滚动文件日志。"""

    # 将任意路径对象转换成字符串，兼容 pathlib.Path。
    from pathlib import Path

    # 转换并创建目录。
    directory = Path(log_dir)
    # parents=True 允许一次性创建多级目录。
    directory.mkdir(parents=True, exist_ok=True)
    # 移除 loguru 默认 handler，避免重复输出。
    logger.remove()

    def redact_record(record: dict[str, Any]) -> bool:
        """遮蔽显式提供的凭据，并避免异常 traceback 暴露它们。"""

        message = redact_data_urls(str(record["message"]))
        for value in redact_values:
            if value:
                message = message.replace(value, "***REDACTED***")
        record["message"] = message
        if redact_values and record["exception"] is not None:
            record["exception"] = None
        return True

    # 控制台日志保留时间、级别和消息，便于开发时观察。
    logger.add(
        # sys.stderr 是标准错误流，不会污染 CLI 的标准输出结果。
        sink=lambda message: print(message, end=""),
        level=console_level,
        filter=redact_record,
        colorize=True,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    )
    # 应用日志按天滚动并保留 14 天。
    logger.add(
        # 文件 sink 使用 str，loguru 会自动创建目录。
        str(directory / "app.log"),
        level="DEBUG",
        filter=redact_record,
        rotation="00:00",
        retention="14 days",
        encoding="utf-8",
        enqueue=True,
        backtrace=True,
        diagnose=False,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
    )


def _redact(value: Any, *, key: str = "") -> Any:
    """递归遮蔽 API Key、Authorization 等敏感字段。"""

    # 字段名命中敏感关键词时直接返回占位符，不保留原文。
    sensitive_words = ("api_key", "apikey", "authorization", "secret", "password", "token")
    # token 用量和 max_tokens 是运行指标，不属于凭据。
    token_metrics = {"prompt_tokens", "completion_tokens", "total_tokens", "max_tokens"}
    # key 统一转小写后比较，覆盖不同命名风格。
    lowered = key.lower()
    # 只要字段名包含敏感词就遮蔽，宁可多遮蔽也不要泄露密钥。
    if lowered not in token_metrics and any(word in lowered for word in sensitive_words):
        # 返回固定占位符，同时保留“此处有值”的信息。
        return "***REDACTED***"
    # 字典需要递归处理每个键值对。
    if isinstance(value, dict):
        # 字典推导式保持原结构。
        return {str(item_key): _redact(item_value, key=str(item_key)) for item_key, item_value in value.items()}
    # 列表和元组逐项处理。
    if isinstance(value, (list, tuple)):
        # 保持列表形态，前端和调试工具更容易阅读。
        return [_redact(item, key=key) for item in value]
    # BaseModel 先转成字典再处理。
    if hasattr(value, "model_dump"):
        # mode=python 保留嵌套模型对象，随后递归遮蔽。
        return _redact(value.model_dump(mode="python"), key=key)
    # 普通字符串统一折叠图片 data URL，避免 Base64 进入 JSONL tracing。
    if isinstance(value, str):
        return redact_data_urls(value)
    # 其他基础类型可以直接返回。
    return value


class TraceRecorder:
    """单次任务级别的 JSONL tracing 记录器。"""

    def __init__(
        self,
        log_dir: str | Any,
        session_id: str,
        *,
        redact_values: tuple[str, ...] = (),
        event_sink: TraceEventSink | None = None,
    ) -> None:
        """创建记录器并确定本次任务日志文件。"""

        # 延迟导入 Path，模块顶层保持最小依赖。
        from pathlib import Path

        # 每次任务使用独立目录，避免文件被其他任务覆盖。
        self._run_dir = Path(log_dir) / "runs"
        # 创建目录。
        self._run_dir.mkdir(parents=True, exist_ok=True)
        # 只允许字母、数字、下划线和短横线，防止路径穿越。
        safe_session_id = re.sub(r"[^a-zA-Z0-9_.-]", "_", session_id)
        # 日志文件名包含 session_id，便于与结果关联。
        self._path = self._run_dir / f"{safe_session_id}.jsonl"
        # 文件写入锁保证同一任务的多个协程不会交错写半行。
        self._lock = asyncio.Lock()
        self._redact_values = tuple(value for value in redact_values if value)
        # Web Demo 等调用方可以订阅事件，而不需要轮询 JSONL 文件。
        self._event_sink = event_sink
        # 续写对话 tracing 时，从已有文件末尾继续编号。
        if self._path.exists():
            with self._path.open(encoding="utf-8") as trace_file:
                self._sequence = sum(1 for _ in trace_file)
        else:
            self._sequence = 0

    @property
    def path(self) -> str:
        """返回 tracing 文件路径，供 CLI 展示。"""

        # 转成字符串方便日志和 JSON 输出。
        return str(self._path)

    def set_event_sink(self, event_sink: TraceEventSink | None) -> None:
        """为当前任务设置事件监听器。"""

        self._event_sink = event_sink

    async def emit(self, event: str, **payload: Any) -> None:
        """追加一条结构化事件。

        event 是稳定的事件名，payload 可包含任意可序列化对象。
        """

        # 使用锁包住序号递增和写文件，保证行顺序与序号一致。
        async with self._lock:
            # 递增事件序号。
            self._sequence += 1
            # 构造统一事件结构。
            record = {
                # 时间戳使用本地时区的 ISO 字符串。
                "timestamp": utc_now_iso(),
                # 当前任务内递增序号。
                "sequence": self._sequence,
                # 事件类型。
                "event": event,
                # 将嵌套 Pydantic 对象转成可 JSON 序列化结构并遮蔽敏感字段。
                "payload": _redact(payload),
            }
            # 以追加模式打开文件，每次写完整一行。
            with self._path.open("a", encoding="utf-8") as file:
                # ensure_ascii=False 保留中文；default=str 兜底日期等对象。
                serialized = json.dumps(record, ensure_ascii=False, default=str)
                for value in self._redact_values:
                    serialized = serialized.replace(value, "***REDACTED***")
                serialized = redact_data_urls(serialized)
                file.write(serialized + "\n")
        # 文件落盘后再通知订阅者，监听器故障不能中断 Agent 主流程。
        event_sink = self._event_sink
        if event_sink is None:
            return
        try:
            callback_result = event_sink(record)
            if inspect.isawaitable(callback_result):
                await callback_result
        except Exception as exc:
            logger.warning("Tracing 事件监听器失败 event={} error={}", event, exc)

    async def exception(self, exc: BaseException, **context: Any) -> None:
        """记录异常类型、消息和诊断上下文。"""

        # 统一提取异常信息，避免各处重复拼字段。
        await self.emit(
            # 固定事件名便于过滤。
            "exception",
            # 异常类名。
            exception_type=exc.__class__.__name__,
            # 可读消息。
            message=str(exc),
            # 如果项目异常带有 details，则一并记录。
            details=getattr(exc, "details", {}),
            # 调用方提供的额外上下文。
            **context,
        )

