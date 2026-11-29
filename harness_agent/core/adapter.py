"""模型适配器抽象层。

Agent 只依赖本文件中的抽象类，不关心底层是 DeepSeek、OpenAI 还是本地 mock。
新增一个模型厂商时，只需实现 complete 和 stream 两个方法。
"""

# ABC 和 abstractmethod 用来强制子类实现协议。
from abc import ABC, abstractmethod
# AsyncIterator 描述流式输出的异步迭代器类型。
from typing import AsyncIterator

# BaseModel 用于校验适配器配置。
from pydantic import BaseModel, Field

# 导入统一请求、响应和流事件模型。
from harness_agent.core.schemas import ModelRequest, ModelResponse, StreamEvent


class ModelAdapterConfig(BaseModel):
    """所有模型适配器共享的基础配置。"""

    # 模型名称由具体适配器传给接口。
    model: str = Field(min_length=1)
    # API Key 不在日志中输出；默认空字符串供本地无鉴权服务使用。
    api_key: str = ""
    # 基础地址不能带末尾斜杠，具体适配器会拼接 /chat/completions。
    base_url: str = Field(min_length=1)
    # 单次请求超时。
    timeout_seconds: float = Field(default=60.0, gt=0, le=300)
    # 网络错误与 429/5xx 的最大重试次数。
    max_retries: int = Field(default=2, ge=0, le=8)
    # 默认采样温度。
    default_temperature: float = Field(default=0.2, ge=0, le=2)
    # 默认最大输出 token 数。
    default_max_tokens: int = Field(default=2048, ge=1, le=32768)


class ModelAdapter(ABC):
    """模型适配器基类，定义 Agent 可依赖的最小协议。"""

    def __init__(self, config: ModelAdapterConfig) -> None:
        """保存经过 Pydantic 校验的配置。"""

        # 保存为只读语义的实例属性；调用方仍可替换，但在本项目生命周期内不修改。
        self.config = config

    @property
    def model_name(self) -> str:
        """返回当前模型名，供日志和结果展示。"""

        # config 已由 Pydantic 保证存在。
        return self.config.model

    @abstractmethod
    async def complete(self, request: ModelRequest) -> ModelResponse:
        """执行一次非流式模型调用。"""

        # 抽象方法不提供实现，子类必须覆盖。
        raise NotImplementedError

    @abstractmethod
    def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """执行流式模型调用并逐条返回事件。"""

        # 抽象方法不提供实现，子类必须覆盖。
        raise NotImplementedError

    async def close(self) -> None:
        """释放适配器持有的网络资源。

        默认实现为空，具体适配器如果维护自己的 HTTP Session 需要覆盖。
        """

        # 默认没有需要释放的资源。
        return None

