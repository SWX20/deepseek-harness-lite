"""项目统一异常体系。

分层异常的价值在于调用方可以按错误类型决定是否重试、返回 4xx 还是 5xx。
所有异常都继承 HarnessError，CLI 和 FastAPI 只需要捕获这一棵异常树即可兜底。
"""

# dataclass 用于保存异常附带的上下文，不需要额外第三方库。
from dataclasses import dataclass, field
# Any 用于让 details 可以承载不同模块的结构化诊断信息。
from typing import Any


class HarnessError(Exception):
    """所有业务异常的根类。

    参数 message 是给用户看的中文摘要，details 是给日志和 tracing 用的结构。
    """

    # 类级别的默认错误码，子类通过覆盖它表达更具体的错误类别。
    error_code = "HARNESS_ERROR"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        """初始化异常并保存可序列化的上下文。

        message 会作为 Exception 的正文；details 默认使用新字典，避免多个实例共享状态。
        """

        # 调用父类构造器，保证 str(exc) 能直接得到可读信息。
        super().__init__(message)
        # 将原始消息单独保存，便于接口序列化时不依赖字符串解析。
        self.message = message
        # 复制一份 details，防止调用方在异常抛出后继续修改同一字典。
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        """把异常转换成稳定结构，供 API 和 JSONL tracing 直接使用。"""

        # 返回错误码、消息和上下文，字段名保持固定，方便前端消费。
        return {
            # 错误码供程序分支判断。
            "error_code": self.error_code,
            # 消息供人阅读。
            "message": self.message,
            # 上下文用于排查具体 URL、状态码或迭代轮次。
            "details": self.details,
            # 异常类名帮助快速定位抛出位置。
            "exception_type": self.__class__.__name__,
        }


class ConfigurationError(HarnessError):
    """配置缺失或配置值非法时使用。"""

    # 固定错误码便于部署阶段快速判断问题来源。
    error_code = "CONFIGURATION_ERROR"


class ModelError(HarnessError):
    """模型调用相关错误的基类。"""

    # 所有模型异常共享同一个大类错误码。
    error_code = "MODEL_ERROR"


class ModelRateLimitError(ModelError):
    """模型接口返回 429 时使用，调用方可据此做更长退避。"""

    # 具体错误码说明需要限流退避。
    error_code = "MODEL_RATE_LIMIT"


class ModelResponseError(ModelError):
    """模型返回结构不符合预期，例如 tool_calls JSON 无法解析。"""

    # 该错误通常不应盲目重试，因此单独标识。
    error_code = "MODEL_RESPONSE_ERROR"


class ToolError(HarnessError):
    """工具执行错误的基类。"""

    # 统一工具错误码便于 Agent 把失败结果回传给模型。
    error_code = "TOOL_ERROR"


class ToolNotFoundError(ToolError):
    """模型请求了未注册的工具。"""

    # 未知工具通常意味着提示词或工具列表不一致。
    error_code = "TOOL_NOT_FOUND"


class ToolValidationError(ToolError):
    """工具参数无法通过 Pydantic schema 校验。"""

    # 参数错误需要把字段级信息写进 details。
    error_code = "TOOL_VALIDATION_ERROR"


class ToolTimeoutError(ToolError):
    """单个工具超过执行时限。"""

    # 超时错误可以被 Agent 作为可恢复失败回传给模型。
    error_code = "TOOL_TIMEOUT"


class WebSearchError(ToolError):
    """网页搜索请求或响应处理失败。"""

    error_code = "WEB_SEARCH_ERROR"


class WebSearchRateLimitError(WebSearchError):
    """搜索后端返回 429，且需要等待过久时使用。"""

    error_code = "WEB_SEARCH_RATE_LIMIT"


class WebFetchError(ToolError):
    """网页抓取工具未能读取目标页面。"""

    error_code = "WEB_FETCH_ERROR"


class CrawlError(ToolError):
    """网页抓取失败的基类。"""

    # 所有爬虫错误都携带 url 等上下文。
    error_code = "CRAWL_ERROR"


class CrawlHTTPError(CrawlError):
    """服务器返回非成功 HTTP 状态码。"""

    # 该错误通常包含 status_code。
    error_code = "CRAWL_HTTP_ERROR"


class CrawlForbiddenError(CrawlHTTPError):
    """目标站点返回 403，常见于反爬策略。"""

    # 403 单独建模，便于监控反爬命中率。
    error_code = "CRAWL_FORBIDDEN"


class CrawlNotFoundError(CrawlHTTPError):
    """目标页面返回 404。"""

    # 404 不应重试，单独标识可减少无效请求。
    error_code = "CRAWL_NOT_FOUND"


class CrawlAntiBotError(CrawlError):
    """页面内容看起来是验证码、JavaScript 挑战或访问拦截页。"""

    # 反爬识别是爬虫工程质量的重要指标。
    error_code = "CRAWL_ANTI_BOT"


class CrawlUnsupportedContentError(CrawlError):
    """URL 返回了 HTML 之外的二进制或暂不支持的内容类型。"""

    # 明确内容类型错误，方便后续扩展 PDF 解析工具。
    error_code = "CRAWL_UNSUPPORTED_CONTENT"


class CrawlBlockedURLError(CrawlError):
    """URL 指向内网、回环地址或非法协议，被安全策略拒绝。"""

    # SSRF 防护命中时返回此错误。
    error_code = "CRAWL_BLOCKED_URL"


class StorageError(HarnessError):
    """数据库连接或写入失败。"""

    # 存储错误与爬虫错误分离，便于决定是否重试整个任务。
    error_code = "STORAGE_ERROR"


class AgentError(HarnessError):
    """Agent 循环层面的错误。"""

    # Agent 错误包含步数超限、整体超时等。
    error_code = "AGENT_ERROR"


class AgentTimeoutError(AgentError):
    """整个 Agent 任务超过配置的硬超时。"""

    # 与单个工具超时区分，便于定位是哪一个层级超时。
    error_code = "AGENT_TIMEOUT"


class AgentMaxStepsError(AgentError):
    """模型在允许的轮数内仍未给出最终答案。"""

    # 最大步数保护防止模型无限循环调用工具。
    error_code = "AGENT_MAX_STEPS"


@dataclass(slots=True)
class ErrorContext:
    """异常上下文的轻量容器。

    该类用于在循环内部累积 URL、轮次和工具名等信息，再一次性放入异常。
    """

    # 字段默认使用空字符串，避免调用方到处判断 None。
    session_id: str = ""
    # 当前处理到的工具名称。
    tool_name: str = ""
    # 当前处理到的 URL。
    url: str = ""
    # 额外诊断字段使用独立字典。
    extra: dict[str, Any] = field(default_factory=dict)

