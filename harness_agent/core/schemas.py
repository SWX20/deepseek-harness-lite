"""Core 层共享的 Pydantic 数据模型。

这些模型是模型适配器、Agent、工具注册中心和 tracing 之间的契约。
把所有外部输入先转换成 Pydantic 对象，可以避免字典键拼写错误和类型漂移。
"""

# json 用于序列化工具参数和排查原始返回。
import json
# Any 表示模型原始 usage 等字段暂未穷举。
from typing import Any, Literal

# BaseModel 提供字段类型、默认值和 JSON Schema 能力。
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ChatMessage(BaseModel):
    """OpenAI 风格的一条对话消息。

    role 限定为四种协议角色；assistant 可能包含 tool_calls，tool 消息必须携带
    tool_call_id，这些约束会在发送给模型前得到统一校验。
    """

    # 禁止未知字段，尽早暴露协议拼写错误。
    model_config = ConfigDict(extra="forbid")

    # 角色决定消息在上下文中的语义。
    role: Literal["system", "user", "assistant", "tool"]
    # 普通文本内容；工具调用消息允许 content 为 None。
    content: str | None = None
    # tool 消息对应的调用编号，用于把结果和请求配对。
    tool_call_id: str | None = None
    # 某些 OpenAI 兼容服务要求 tool 消息携带工具名。
    name: str | None = None
    # assistant 消息可以同时请求零到多个工具。
    tool_calls: list["ToolCall"] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_role_fields(self) -> "ChatMessage":
        """校验不同角色必须或禁止出现的字段。"""

        # tool 消息没有调用编号时，模型无法知道它对应哪次调用。
        if self.role == "tool" and not self.tool_call_id:
            # 抛出 Pydantic 可读错误，而不是在后面发送请求时才失败。
            raise ValueError("role=tool 的消息必须提供 tool_call_id")
        # 非 assistant 消息不应带 tool_calls，避免协议歧义。
        if self.role != "assistant" and self.tool_calls:
            # 直接拒绝非法组合。
            raise ValueError("只有 assistant 消息可以包含 tool_calls")
        # 非 tool 消息不需要 tool_call_id。
        if self.role != "tool" and self.tool_call_id:
            # 防止错误字段被悄悄发送给第三方接口。
            raise ValueError("只有 role=tool 的消息可以设置 tool_call_id")
        # 校验通过后返回自身，这是 Pydantic v2 的约定。
        return self

    def to_openai_dict(self) -> dict[str, Any]:
        """转换成 OpenAI/DeepSeek 对话接口所需的消息字典。"""

        # 先构造最基本的角色和内容字段。
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        # tool 消息需要调用编号进行配对。
        if self.tool_call_id:
            # 只有存在值时才发送，避免 null 被部分服务拒绝。
            payload["tool_call_id"] = self.tool_call_id
        # tool 消息名属于可选扩展字段。
        if self.name:
            # 带上工具名有助于部分兼容服务解析。
            payload["name"] = self.name
        # assistant 的工具调用必须转换回 OpenAI 的嵌套结构。
        if self.tool_calls:
            # 列表推导逐条转换，保持顺序。
            payload["tool_calls"] = [call.to_openai_dict() for call in self.tool_calls]
        # 返回可直接 json.dumps 的字典。
        return payload


class ToolCall(BaseModel):
    """模型请求执行一次工具调用的结构。"""

    # 额外字段一律拒绝，防止适配器把错误结构带进内核。
    model_config = ConfigDict(extra="forbid")

    # 调用编号由模型生成，用于后续 tool 消息配对。
    id: str
    # 工具名称必须与注册中心中的名称一致。
    name: str
    # 参数已经过 JSON 解析；若模型输出非法 JSON，适配器会放入空字典并记录原始值。
    arguments: dict[str, Any] = Field(default_factory=dict)
    # 原始参数字符串用于 tracing，便于定位模型格式问题。
    raw_arguments: str = ""

    @classmethod
    def from_openai_dict(cls, payload: dict[str, Any]) -> "ToolCall":
        """把 OpenAI 响应中的 tool_call 转成内部模型。

        模型返回的 arguments 是 JSON 字符串而不是对象，这一步负责解析并保留原文。
        """

        # function 字段可能缺失，使用空字典兜底后再做显式校验。
        function = payload.get("function") or {}
        # 参数原文可能是空字符串。
        raw_arguments = str(function.get("arguments") or "")
        # 默认参数为空字典。
        arguments: dict[str, Any] = {}
        # 只有非空字符串才尝试 JSON 解析。
        if raw_arguments.strip():
            try:
                # json.loads 可能返回 list 或其他类型，因此需要再次判断。
                parsed = json.loads(raw_arguments)
                # 工具参数 schema 顶层必须是 object。
                if isinstance(parsed, dict):
                    # 保存合法字典。
                    arguments = parsed
            except json.JSONDecodeError:
                # 解析失败不让适配器直接崩溃，后续注册中心会以参数错误回传给模型。
                arguments = {}
        # 返回经过结构校验的内部对象。
        return cls(
            # 调用编号缺失时生成一个可追踪的占位编号。
            id=str(payload.get("id") or "missing-tool-call-id"),
            # 工具名缺失时用空字符串，执行阶段会得到明确的 not found 错误。
            name=str(function.get("name") or ""),
            # 解析后的字典参数。
            arguments=arguments,
            # 原始字符串用于日志。
            raw_arguments=raw_arguments,
        )

    def to_openai_dict(self) -> dict[str, Any]:
        """转换成 assistant 消息中的 OpenAI tool_calls 元素。"""

        # 返回固定结构；arguments 必须重新序列化成 JSON 字符串。
        return {
            # type 目前只支持 function。
            "type": "function",
            # 调用编号必须原样回传。
            "id": self.id,
            # function 内部包含名称和参数。
            "function": {
                # 工具名保持模型原值。
                "name": self.name,
                # ensure_ascii=False 保留中文参数，减少无意义转义。
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


class ToolSpec(BaseModel):
    """工具注册中心暴露给模型的工具描述。"""

    # 未知字段禁止出现，保证 OpenAI schema 稳定。
    model_config = ConfigDict(extra="forbid")

    # 工具名在单次注册中心内唯一。
    name: str = Field(min_length=1, max_length=64)
    # 描述会直接影响模型是否会在正确场景调用工具。
    description: str = Field(min_length=1)
    # JSON Schema 顶层必须是 object。
    parameters: dict[str, Any]

    def to_openai_tool(self) -> dict[str, Any]:
        """转换成 Chat Completions tools 数组中的单个元素。"""

        # 返回 OpenAI function calling 标准结构。
        return {
            # 当前仅支持 function 类型工具。
            "type": "function",
            # function 中携带名称、用途和 JSON Schema。
            "function": {
                # 工具名。
                "name": self.name,
                # 工具说明。
                "description": self.description,
                # 参数 schema 由 Pydantic 自动生成。
                "parameters": self.parameters,
            },
        }


class ModelRequest(BaseModel):
    """一次模型调用的完整参数。"""

    # 禁止多余字段，防止不同适配器悄悄产生行为差异。
    model_config = ConfigDict(extra="forbid")

    # 对话上下文至少包含一条消息。
    messages: list[ChatMessage] = Field(min_length=1)
    # 当前可用工具列表，空列表表示纯文本对话。
    tools: list[ToolSpec] = Field(default_factory=list)
    # 温度限制在 OpenAI 兼容接口通常接受的范围。
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    # 最大输出 token 必须有正数上限，避免误传超大值。
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    # 是否使用流式输出；模型适配器会据此选择不同方法。
    stream: bool = False

    @field_validator("messages")
    @classmethod
    def messages_must_have_non_system(cls, messages: list[ChatMessage]) -> list[ChatMessage]:
        """确保请求中至少有一条用户或工具消息，而不是只有 system。"""

        # 只有 system 的请求通常意味着调用方漏传任务，提前拒绝更清晰。
        if not any(message.role in {"user", "tool"} for message in messages):
            # 返回字段级校验错误。
            raise ValueError("messages 至少需要一条 user 或 tool 消息")
        # 校验通过后原样返回。
        return messages


class TokenUsage(BaseModel):
    """模型返回的 token 用量，便于后续计算任务成本。"""

    # prompt_tokens 表示输入上下文大小。
    prompt_tokens: int = 0
    # completion_tokens 表示模型生成部分大小。
    completion_tokens: int = 0
    # total_tokens 可能由服务端直接给出，也可能是两者之和。
    total_tokens: int = 0


class ModelResponse(BaseModel):
    """非流式模型调用的统一返回。"""

    # 最终文本内容；纯工具调用时可以为 None。
    content: str | None = None
    # 推理模型返回的思维链内容；普通模型通常为空。
    reasoning_content: str | None = None
    # content 为空但存在 reasoning_content 时标记，便于区分“推理中截断”和真正空响应。
    empty_content_with_reasoning: bool = False
    # 模型请求调用的工具列表。
    tool_calls: list[ToolCall] = Field(default_factory=list)
    # finish_reason 例如 stop、tool_calls、length。
    finish_reason: str | None = None
    # token 用量。
    usage: TokenUsage = Field(default_factory=TokenUsage)
    # 服务端响应模型名，便于确认实际路由。
    model: str = ""
    # 原始响应只用于调试，默认不写入日常日志。
    raw: dict[str, Any] = Field(default_factory=dict, exclude=True)

    @property
    def has_tool_calls(self) -> bool:
        """判断模型是否希望继续调用工具。"""

        # 空列表在布尔上下文中为 False。
        return bool(self.tool_calls)


class StreamEvent(BaseModel):
    """流式模型输出的单个事件。"""

    # 事件类型固定为文本增量、工具调用增量、结束和错误。
    event_type: Literal["text_delta", "reasoning_delta", "tool_call_delta", "done", "error"]
    # 文本增量只在 text_delta 中存在。
    text: str = ""
    # 工具调用增量结构保持原始字段，由适配器聚合后再转 ToolCall。
    tool_call: dict[str, Any] | None = None
    # finish_reason 在 done 事件中出现。
    finish_reason: str | None = None
    # usage 在服务端支持流式 usage 时出现。
    usage: TokenUsage = Field(default_factory=TokenUsage)


class ToolExecutionRecord(BaseModel):
    """Session 中保存的一次工具执行轨迹。"""

    # 对应模型生成的调用编号。
    call_id: str
    # 工具名称。
    tool_name: str
    # Pydantic 校验后的参数。
    arguments: dict[str, Any]
    # 是否执行成功。
    success: bool
    # 返回给模型的文本结果或错误消息。
    content: str
    # 工具耗时。
    elapsed_ms: int = 0
    # 结构化数据只在内部保存，避免把所有正文重复发给模型。
    structured_data: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """工具返回给 Agent 的统一结构。

    content 是进入模型上下文的文本；structured_data 留给 Session、tracing 和 API。
    """

    # 模型可读的工具结果。
    content: str
    # 工具领域数据，例如网页标题、URL 和持久化状态。
    structured_data: dict[str, Any] = Field(default_factory=dict)
    # 工具业务失败时也返回对象，让模型有机会调整策略。
    is_error: bool = False


class AgentRunResult(BaseModel):
    """Agent 任务的最终返回结构。"""

    # 原始任务文本。
    task: str
    # 独立会话 ID。
    session_id: str
    # 是否成功完成。
    success: bool
    # 最终答案或失败说明。
    answer: str
    # 模型决策轮数。
    iterations: int
    # 工具调用总次数。
    tool_call_count: int
    # 任务总耗时。
    elapsed_ms: int
    # 失败时的错误结构。
    error: dict[str, Any] | None = None


# 解决 ChatMessage 与 ToolCall 的前向引用，让 Pydantic 完成模型重建。
ChatMessage.model_rebuild()

