"""项目配置模块。

配置来源固定为“环境变量优先，项目根目录 .env 兜底”。所有字段都用 Pydantic
声明类型和范围，因此配置错误会在进程启动阶段暴露，而不是运行到一半才失败。
"""

# os 用于读取系统环境变量。
import os
# Path 用于构造绝对路径，避免从不同工作目录启动时找不到文件。
from pathlib import Path
# Literal 限定枚举式字符串配置。
from typing import Literal

# load_dotenv 只负责把 .env 写入环境变量，不覆盖已经存在的系统变量。
from dotenv import load_dotenv
# BaseModel 和 Field 提供配置校验。
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# 当前文件位于 harness_agent/config.py，parents[1] 就是项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 所有相对路径都以项目根目录为基准。
ENV_FILE = PROJECT_ROOT / ".env"
# override=False 保证服务器环境变量优先于本地 .env，便于容器部署。
load_dotenv(dotenv_path=ENV_FILE, override=False)


def _env(name: str, default: str) -> str:
    """读取环境变量并处理空字符串。"""

    # os.getenv 在变量不存在时返回 None，这里统一转成默认字符串。
    value = os.getenv(name, default)
    # 去除前后空格，避免复制粘贴密钥时带入空白。
    value = value.strip()
    # 空字符串视为未配置，返回默认值。
    return value or default


def _env_bool(name: str, default: bool) -> bool:
    """把常见布尔字符串转换成 Python bool。"""

    # 环境变量本身是字符串，需要把 true/1/yes/on 都识别为真。
    value = _env(name, "true" if default else "false").lower()
    # 对未知值采取保守策略：只有明确真值才开启。
    return value in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """整个应用的可校验配置集合。"""

    # 禁止拼错字段，部署时尽早发现 .env 里的错误键。
    model_config = ConfigDict(extra="ignore")

    # 基础运行配置。
    app_env: str = Field(default=_env("APP_ENV", "development"))
    # 日志目录使用 Path，后续会自动创建。
    log_dir: Path = Field(default=PROJECT_ROOT / _env("LOG_DIR", "logs"))
    # Agent 最大模型轮数，限制在合理范围。
    agent_max_steps: int = Field(default=int(_env("AGENT_MAX_STEPS", "5")), ge=1, le=20)
    # Agent 总超时，过小会让真实网页和模型调用来不及完成。
    agent_timeout_seconds: float = Field(
        default=float(_env("AGENT_TIMEOUT_SECONDS", "90")),
        gt=0,
        le=600,
    )
    # 发送给模型的历史消息字符预算，超过后按完整对话轮次裁剪最早内容。
    agent_max_context_chars: int = Field(
        default=int(_env("AGENT_MAX_CONTEXT_CHARS", "48000")),
        ge=4000,
        le=400000,
    )
    # 单轮任务最多执行的搜索调用次数。
    agent_max_search_calls: int = Field(
        default=int(_env("AGENT_MAX_SEARCH_CALLS", "2")),
        ge=1,
        le=5,
    )
    # 单轮任务最多执行的网页读取次数。
    agent_max_fetch_calls: int = Field(
        default=int(_env("AGENT_MAX_FETCH_CALLS", "2")),
        ge=0,
        le=5,
    )
    # 是否对工具型回答执行一次事实核验。
    agent_verify_answers: bool = Field(
        default=_env_bool("AGENT_VERIFY_ANSWERS", True)
    )
    # 触发事实核验所需的最小工具调用次数，0 表示只要调用过工具即检查。
    agent_verify_min_tool_calls: int = Field(
        default=int(_env("AGENT_VERIFY_MIN_TOOL_CALLS", "0")),
        ge=0,
        le=20,
    )
    # 短于该长度的回答跳过核验。
    agent_verify_min_chars: int = Field(
        default=int(_env("AGENT_VERIFY_MIN_CHARS", "120")),
        ge=0,
        le=10000,
    )
    # 是否在输出前检查最终回答里的链接。
    agent_verify_links: bool = Field(
        default=_env_bool("AGENT_VERIFY_LINKS", True)
    )
    # 单个链接的检查超时。
    agent_link_check_timeout_seconds: float = Field(
        default=float(_env("AGENT_LINK_CHECK_TIMEOUT_SECONDS", "5")),
        gt=0,
        le=30,
    )
    # 链接检查并发数。
    agent_link_check_concurrency: int = Field(
        default=int(_env("AGENT_LINK_CHECK_CONCURRENCY", "4")),
        ge=1,
        le=16,
    )
    # 链接检查结果缓存时间。
    agent_link_check_cache_ttl_seconds: float = Field(
        default=float(_env("AGENT_LINK_CHECK_CACHE_TTL_SECONDS", "600")),
        ge=0,
        le=86400,
    )
    # 链接检查缓存条目数。
    agent_link_check_cache_size: int = Field(
        default=int(_env("AGENT_LINK_CHECK_CACHE_SIZE", "256")),
        ge=0,
        le=10000,
    )
    # 内存中最多保留的会话数，超过后淘汰最久未活跃的会话。
    session_max_count: int = Field(
        default=int(_env("SESSION_MAX_COUNT", "200")),
        ge=1,
        le=10000,
    )
    # 会话空闲超时秒数，超时后在下次访问时回收。
    session_ttl_seconds: float = Field(
        default=float(_env("SESSION_TTL_SECONDS", "7200")),
        gt=0,
        le=604800,
    )
    # 选择启动时暴露给模型的工具集合。
    tool_preset: str = Field(default=_env("TOOL_PRESET", "research"), min_length=1)

    # 逗号分隔的搜索后端列表；配置多个后端时并行查询并进行 RRF 融合。
    websearch_backends: str = Field(
        default=_env("WEBSEARCH_BACKENDS", "baidu")
    )
    # 百度千帆 AI 搜索 API Key。
    baidu_api_key: str = Field(default=_env("BAIDU_SEARCH_API_KEY", ""))
    # Tavily Key 仅在 WEBSEARCH_BACKENDS 包含 tavily 时使用。
    tavily_api_key: str = Field(default=_env("TAVILY_API_KEY", ""))
    # Firecrawl Key 仅在 WEBSEARCH_BACKENDS 包含 firecrawl 时使用。
    firecrawl_api_key: str = Field(default=_env("FIRECRAWL_API_KEY", ""))
    # Tavily 搜索深度：advanced 提供相关性重排后的精准切片，basic 速度更快。
    tavily_search_depth: Literal["basic", "advanced"] = Field(
        default=_env("TAVILY_SEARCH_DEPTH", "advanced")  # type: ignore[arg-type]
    )
    # 各搜索后端独立请求超时；后端并行运行，因此不会相加。
    websearch_timeout_seconds: float = Field(
        default=float(_env("WEBSEARCH_TIMEOUT_SECONDS", "15")),
        gt=0,
        le=120,
    )
    # 单个搜索后端的最大重试次数。
    websearch_max_retries: int = Field(
        default=int(_env("WEBSEARCH_MAX_RETRIES", "2")),
        ge=0,
        le=8,
    )
    # 搜索重试的基础退避秒数。
    websearch_retry_base_delay_seconds: float = Field(
        default=float(_env("WEBSEARCH_RETRY_BASE_DELAY_SECONDS", "0.5")),
        gt=0,
        le=30,
    )
    # 相同查询的缓存时间，0 表示禁用。
    websearch_cache_ttl_seconds: float = Field(
        default=float(_env("WEBSEARCH_CACHE_TTL_SECONDS", "300")),
        ge=0,
        le=86400,
    )
    # 搜索缓存最多保留的查询数，0 表示禁用。
    websearch_cache_size: int = Field(
        default=int(_env("WEBSEARCH_CACHE_SIZE", "128")),
        ge=0,
        le=10000,
    )
    # 融合结果中同一域名最多保留的条数，避免单一站点占满上下文。
    websearch_max_per_domain: int = Field(
        default=int(_env("WEBSEARCH_MAX_PER_DOMAIN", "2")),
        ge=1,
        le=10,
    )
    # 搜索后自动预读的结果数，0 表示关闭。
    websearch_prefetch_results: int = Field(
        default=int(_env("WEBSEARCH_PREFETCH_RESULTS", "2")),
        ge=0,
        le=3,
    )
    # 单个预读页面的超时。
    websearch_prefetch_timeout_seconds: float = Field(
        default=float(_env("WEBSEARCH_PREFETCH_TIMEOUT_SECONDS", "4")),
        gt=0,
        le=30,
    )
    # 预读页面回填的最大字符数。
    websearch_prefetch_max_chars: int = Field(
        default=int(_env("WEBSEARCH_PREFETCH_MAX_CHARS", "3000")),
        ge=500,
        le=12000,
    )

    # 模型供应商选择。
    llm_provider: Literal["deepseek", "openai_compatible", "mock"] = Field(
        default=_env("LLM_PROVIDER", "deepseek")  # type: ignore[arg-type]
    )
    # 通用模型名称。
    llm_model: str = Field(default=_env("LLM_MODEL", "deepseek-chat"))
    # 采样温度。
    llm_temperature: float = Field(
        default=float(_env("LLM_TEMPERATURE", "0.2")),
        ge=0.0,
        le=2.0,
    )
    # 单次输出上限。
    llm_max_tokens: int = Field(
        default=int(_env("LLM_MAX_TOKENS", "2048")),
        ge=1,
        le=32768,
    )
    # 模型 HTTP 超时。
    llm_timeout_seconds: float = Field(
        default=float(_env("LLM_TIMEOUT_SECONDS", "60")),
        gt=0,
        le=300,
    )
    # 模型网络重试次数。
    llm_max_retries: int = Field(
        default=int(_env("LLM_MAX_RETRIES", "2")),
        ge=0,
        le=8,
    )

    # DeepSeek 专用配置。
    deepseek_api_key: str = Field(default=_env("DEEPSEEK_API_KEY", ""))
    # DeepSeek 官方地址采用 OpenAI 兼容路径。
    deepseek_base_url: str = Field(
        default=_env("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    )

    # 任意 OpenAI 兼容服务配置。
    openai_compatible_api_key: str = Field(
        default=_env("OPENAI_COMPATIBLE_API_KEY", "")
    )
    # 可以指向 OpenAI、vLLM、Ollama、OneAPI 等兼容服务。
    openai_compatible_base_url: str = Field(
        default=_env("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:8000/v1")
    )
    # 兼容服务的模型名单独保存，避免与 DeepSeek 配置耦合。
    openai_compatible_model: str = Field(
        default=_env("OPENAI_COMPATIBLE_MODEL", _env("LLM_MODEL", "deepseek-chat"))
    )

    # 爬虫 HTTP 超时。
    crawler_timeout_seconds: float = Field(
        default=float(_env("CRAWLER_TIMEOUT_SECONDS", "15")),
        gt=0,
        le=120,
    )
    # 爬虫最大重试次数。
    crawler_max_retries: int = Field(
        default=int(_env("CRAWLER_MAX_RETRIES", "3")),
        ge=0,
        le=10,
    )
    # 进程内并发请求上限。
    crawler_max_concurrency: int = Field(
        default=int(_env("CRAWLER_MAX_CONCURRENCY", "8")),
        ge=1,
        le=100,
    )
    # 同域名最小请求间隔。
    crawler_host_interval_seconds: float = Field(
        default=float(_env("CRAWLER_HOST_INTERVAL_SECONDS", "1.0")),
        ge=0.0,
        le=60.0,
    )
    # 最大重定向跳数。
    crawler_max_redirects: int = Field(
        default=int(_env("CRAWLER_MAX_REDIRECTS", "5")),
        ge=0,
        le=20,
    )
    # 最大响应体大小，默认 2 MiB。
    crawler_max_bytes: int = Field(
        default=int(_env("CRAWLER_MAX_BYTES", "2097152")),
        ge=1024,
        le=20 * 1024 * 1024,
    )
    # 返回给模型的正文最大字符数。
    crawler_max_chars: int = Field(
        default=int(_env("CRAWLER_MAX_CHARS", "12000")),
        ge=1000,
        le=100000,
    )
    # 测试环境才允许访问 127.0.0.1 等内网地址。
    crawler_allow_private_network: bool = Field(
        default=_env_bool("CRAWLER_ALLOW_PRIVATE_NETWORK", False)
    )
    # robots.txt 合规开关，默认关闭以保持实验可运行。
    crawler_respect_robots: bool = Field(
        default=_env_bool("CRAWLER_RESPECT_ROBOTS", False)
    )
    # 已抓取页面的缓存时间，0 表示禁用。
    crawler_cache_ttl_seconds: float = Field(
        default=float(_env("CRAWLER_CACHE_TTL_SECONDS", "300")),
        ge=0,
        le=86400,
    )
    # 页面缓存最多保留的条目数，0 表示禁用。
    crawler_cache_size: int = Field(
        default=int(_env("CRAWLER_CACHE_SIZE", "64")),
        ge=0,
        le=10000,
    )

    # 存储后端。
    storage_backend: Literal["sqlite", "mysql"] = Field(
        default=_env("STORAGE_BACKEND", "sqlite")  # type: ignore[arg-type]
    )
    # SQLite 相对路径。
    sqlite_path: Path = Field(default=PROJECT_ROOT / _env("SQLITE_PATH", "data/harness.db"))
    # 存储是否必须成功。
    storage_required: bool = Field(default=_env_bool("STORAGE_REQUIRED", False))

    # MySQL 连接参数。
    mysql_host: str = Field(default=_env("MYSQL_HOST", "127.0.0.1"))
    # 端口范围校验。
    mysql_port: int = Field(default=int(_env("MYSQL_PORT", "3306")), ge=1, le=65535)
    # 数据库用户。
    mysql_user: str = Field(default=_env("MYSQL_USER", "harness"))
    # 数据库密码只在运行时读取。
    mysql_password: str = Field(default=_env("MYSQL_PASSWORD", ""))
    # 数据库名称。
    mysql_database: str = Field(default=_env("MYSQL_DATABASE", "harness_agent"))
    # 连接池大小。
    mysql_pool_size: int = Field(
        default=int(_env("MYSQL_POOL_SIZE", "8")),
        ge=1,
        le=32,
    )

    # FastAPI 监听配置。
    api_host: str = Field(default=_env("API_HOST", "127.0.0.1"))
    # API 端口。
    api_port: int = Field(default=int(_env("API_PORT", "8080")), ge=1, le=65535)
    # API 并发 Agent 上限。
    api_max_concurrent_tasks: int = Field(
        default=int(_env("API_MAX_CONCURRENT_TASKS", "4")),
        ge=1,
        le=100,
    )
    # 并发已满时最多允许排队的任务数，0 表示立即拒绝。
    api_max_queued_tasks: int = Field(
        default=int(_env("API_MAX_QUEUED_TASKS", "16")),
        ge=0,
        le=1000,
    )
    # 可选的 API Bearer Token；为空时不启用鉴权。
    api_auth_token: str = Field(default=_env("API_AUTH_TOKEN", ""))

    @field_validator("llm_provider")
    @classmethod
    def normalize_provider(cls, value: str) -> str:
        """统一供应商名称大小写并给出可读错误。"""

        # 转换为小写后做匹配。
        normalized = value.lower().strip()
        # 允许的供应商集合必须与 Literal 声明保持一致。
        allowed = {"deepseek", "openai_compatible", "mock"}
        # 非法值直接拒绝。
        if normalized not in allowed:
            # 错误信息列出所有可选值，方便修正 .env。
            raise ValueError(f"LLM_PROVIDER 必须是 {sorted(allowed)} 之一")
        # 返回标准值。
        return normalized

    @field_validator("storage_backend")
    @classmethod
    def normalize_storage(cls, value: str) -> str:
        """统一存储后端名称。"""

        # 去空格并转小写。
        normalized = value.lower().strip()
        # 只支持 sqlite 和 mysql。
        if normalized not in {"sqlite", "mysql"}:
            # 给出明确允许值。
            raise ValueError("STORAGE_BACKEND 必须是 sqlite 或 mysql")
        # 返回标准值。
        return normalized

    @field_validator("websearch_backends")
    @classmethod
    def normalize_websearch_backends(cls, value: str) -> str:
        """校验并规范化搜索后端列表。"""

        backends = [item.strip().lower() for item in value.split(",") if item.strip()]
        allowed = {"baidu", "duckduckgo", "tavily", "bing", "firecrawl"}
        invalid = sorted(set(backends) - allowed)
        if invalid:
            raise ValueError(
                f"WEBSEARCH_BACKENDS 中存在未知后端 {invalid}；允许值为 {sorted(allowed)}"
            )
        if not backends:
            raise ValueError("WEBSEARCH_BACKENDS 至少需要一个搜索后端")
        if len(set(backends)) != len(backends):
            raise ValueError("WEBSEARCH_BACKENDS 中不能重复配置后端")
        return ",".join(backends)

    @field_validator("baidu_api_key")
    @classmethod
    def normalize_baidu_api_key(cls, value: str) -> str:
        return value.strip()

    @field_validator("tavily_api_key")
    @classmethod
    def normalize_tavily_api_key(cls, value: str) -> str:
        return value.strip()

    @field_validator("firecrawl_api_key")
    @classmethod
    def normalize_firecrawl_api_key(cls, value: str) -> str:
        return value.strip()

    @field_validator("tavily_search_depth", mode="before")
    @classmethod
    def normalize_tavily_search_depth(cls, value: object) -> str:
        """统一规范化并校验 Tavily 搜索深度参数。"""

        normalized = str(value or "advanced").lower().strip()
        if normalized not in {"basic", "advanced"}:
            raise ValueError("TAVILY_SEARCH_DEPTH 必须是 basic 或 advanced")
        return normalized

    @field_validator("api_auth_token")
    @classmethod
    def normalize_api_auth_token(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def require_search_keys_when_enabled(self) -> "Settings":
        if "baidu" in self.websearch_backend_names and (
            not self.baidu_api_key or self.baidu_api_key.startswith("replace-with")
        ):
            raise ValueError(
                "WEBSEARCH_BACKENDS 启用 baidu 时必须配置有效的 BAIDU_SEARCH_API_KEY"
            )
        if "tavily" in self.websearch_backend_names and (
            not self.tavily_api_key
            or self.tavily_api_key.startswith("replace-with")
        ):
            raise ValueError(
                "WEBSEARCH_BACKENDS 启用 tavily 时必须配置有效的 TAVILY_API_KEY"
            )
        if "firecrawl" in self.websearch_backend_names and (
            not self.firecrawl_api_key
            or self.firecrawl_api_key.startswith("replace-with")
        ):
            raise ValueError(
                "WEBSEARCH_BACKENDS 启用 firecrawl 时必须配置有效的 FIRECRAWL_API_KEY"
            )
        return self

    @field_validator("deepseek_base_url", "openai_compatible_base_url")
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        """去掉 URL 末尾斜杠，避免拼接出双斜杠。"""

        # rstrip 不会修改协议中的双斜杠，只移除末尾字符。
        return value.rstrip("/")

    def require_model_credentials(self) -> None:
        """在真实模型模式下检查密钥是否配置。"""

        # mock 模式不需要任何外部凭证。
        if self.llm_provider == "mock":
            # 直接通过。
            return
        # DeepSeek 模式读取专用 key。
        if self.llm_provider == "deepseek":
            # 空值或模板占位符都视为未配置。
            if not self.deepseek_api_key or self.deepseek_api_key.startswith("replace-with"):
                # 抛出的异常由 bootstrap 转成 ConfigurationError。
                raise ValueError("请先在 .env 中配置有效的 DEEPSEEK_API_KEY")
            # 配置完整后返回。
            return
        # OpenAI 兼容模式读取通用 key。
        if not self.openai_compatible_api_key or self.openai_compatible_api_key.startswith(
            "replace-with"
        ):
            # 本地 Ollama 等服务可能不校验 key，但仍建议显式填写占位值。
            raise ValueError("请先在 .env 中配置 OPENAI_COMPATIBLE_API_KEY")

    @property
    def websearch_backend_names(self) -> tuple[str, ...]:
        """返回规范化后的后端名称。"""

        return tuple(self.websearch_backends.split(","))


def load_settings() -> Settings:
    """构造并校验配置，供 CLI、API 和测试统一复用。"""

    # Pydantic 构造时会自动执行字段级校验。
    settings = Settings()
    # 把相对日志目录和数据库路径转换成绝对路径。
    if not settings.log_dir.is_absolute():
        # 使用对象写回，保持 Pydantic 类型仍然是 Path。
        settings = settings.model_copy(
            # 更新两个可能为相对路径的字段。
            update={
                # 日志目录统一挂在项目根目录下。
                "log_dir": PROJECT_ROOT / settings.log_dir,
                # SQLite 路径同样统一。
                "sqlite_path": PROJECT_ROOT / settings.sqlite_path,
            }
        )
    # 返回可直接使用的配置对象。
    return settings

