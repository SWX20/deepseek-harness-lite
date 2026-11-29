"""DeepSeek 官方模型适配器。"""

# 配置模型来自 core。
from harness_agent.core.adapter import ModelAdapterConfig
# 复用 OpenAI 兼容 HTTP 实现。
from harness_agent.adapters.openai_compatible import OpenAICompatibleAdapter


class DeepSeekAdapter(OpenAICompatibleAdapter):
    """DeepSeek Chat Completions 适配器。"""

    def __init__(self, config: ModelAdapterConfig) -> None:
        """使用 DeepSeek 供应商名称初始化兼容适配器。"""

        # 请求协议无需重写，只需要在日志中标记 provider。
        super().__init__(config, provider_name="deepseek")

    @classmethod
    def from_settings(cls, settings) -> "DeepSeekAdapter":
        """从全局 Settings 构造实例，避免在入口重复拼配置。"""

        # 构造经过校验的适配器配置。
        config = ModelAdapterConfig(
            # DeepSeek API Key。
            api_key=settings.deepseek_api_key,
            # DeepSeek 官方基础地址。
            base_url=settings.deepseek_base_url,
            # 模型名。
            model=settings.llm_model,
            # 超时。
            timeout_seconds=settings.llm_timeout_seconds,
            # 重试次数。
            max_retries=settings.llm_max_retries,
            # 默认温度。
            default_temperature=settings.llm_temperature,
            # 默认最大输出。
            default_max_tokens=settings.llm_max_tokens,
        )
        # 返回适配器。
        return cls(config)

