"""应用装配入口。

bootstrap 把配置、模型适配器、工具、爬虫、存储、tracing 和 Agent 组装为一个
Runtime。CLI 与 FastAPI 共用这套装配逻辑，避免两边行为不一致。
"""

# dataclass 保存运行时组件。
from dataclasses import dataclass
# Any 用于灵活返回。
from typing import Any

# loguru 记录装配信息。
from loguru import logger

# 模型适配器实现。
from harness_agent.adapters.deepseek import DeepSeekAdapter
from harness_agent.adapters.mock import MockModelAdapter
from harness_agent.adapters.openai_compatible import OpenAICompatibleAdapter
# 配置加载。
from harness_agent.config import Settings
# 模型抽象配置。
from harness_agent.core.adapter import ModelAdapter, ModelAdapterConfig
# Agent 与配置。
from harness_agent.core.agent import Agent, AgentConfig
# preset 配置查询。
from harness_agent.core.presets import get_tool_preset
# 工具注册中心。
from harness_agent.core.registry import ToolRegistry
# 会话管理。
from harness_agent.core.session import SessionManager
# tracing。
from harness_agent.core.tracing import TraceRecorder, configure_logging
# 存储接口与工厂。
from harness_agent.storage.base import PageStore
from harness_agent.storage.factory import create_page_store
# 爬虫服务与配置。
from harness_agent.tools.crawler import CrawlService, CrawlerConfig
from harness_agent.tools.inspect_image import ImageInspectService
from harness_agent.tools.websearch import (
    BaiduSearch,
    BingSearch,
    ChainedExtractor,
    DuckDuckGoSearch,
    FirecrawlExtractor,
    FirecrawlSearch,
    MultiBackendSearch,
    SearchBackend,
    TavilyExtractor,
    TavilySearch,
)
from harness_agent.utils.link_check import LinkChecker


@dataclass(slots=True)
class Runtime:
    """一次进程内可复用的运行环境。"""

    # 已校验配置。
    settings: Settings
    # 模型适配器。
    adapter: ModelAdapter
    # 工具注册中心。
    registry: ToolRegistry
    # 会话管理。
    sessions: SessionManager
    # Agent。
    agent: Agent
    # 爬虫服务。
    crawler: CrawlService
    # 最终回答链接检查器。
    link_checker: LinkChecker
    # 存储可能因数据库不可用而降级为 None。
    storage: PageStore | None

    async def close(self) -> None:
        """按依赖顺序释放网络和数据库资源。"""

        # 先关闭 Agent 服务中的搜索后端和正文提取回退服务。
        websearch = self.agent.services.get("websearch")
        url_extractor = self.agent.services.get("url_extractor")
        image_inspector = self.agent.services.get("image_inspector")
        closed_ids: set[int] = set()
        for component in (websearch, url_extractor, image_inspector):
            close = getattr(component, "close", None)
            if close is not None and id(component) not in closed_ids:
                closed_ids.add(id(component))
                await close()
        # 先关闭爬虫 Session。
        await self.crawler.close()
        # 再关闭链接检查 Session。
        await self.link_checker.close()
        # 再关闭模型 Session。
        await self.adapter.close()
        # 最后关闭数据库。
        if self.storage is not None:
            # 等待数据库资源释放。
            await self.storage.close()
        # 记录关闭日志。
        logger.info("Harness Runtime 已关闭")
        # 释放滚动文件 handler，避免 Windows 上临时日志目录无法删除。
        logger.remove()


def _build_adapter(settings: Settings) -> ModelAdapter:
    """根据 LLM_PROVIDER 创建模型适配器。"""

    # mock 仅用于离线演示。
    if settings.llm_provider == "mock":
        # mock 适配器不访问网络。
        return MockModelAdapter()
    # 真实模型必须先校验密钥。
    settings.require_model_credentials()
    # DeepSeek 分支。
    if settings.llm_provider == "deepseek":
        # 使用 DeepSeek 默认地址和模型。
        return DeepSeekAdapter.from_settings(settings)
    # 构造任意 OpenAI 兼容适配器配置。
    config = ModelAdapterConfig(
        # 兼容服务 API Key。
        api_key=settings.openai_compatible_api_key,
        # 兼容服务基础地址。
        base_url=settings.openai_compatible_base_url,
        # 兼容服务模型名。
        model=settings.openai_compatible_model,
        # 超时。
        timeout_seconds=settings.llm_timeout_seconds,
        # 重试。
        max_retries=settings.llm_max_retries,
        # 默认温度。
        default_temperature=settings.llm_temperature,
        # 默认最大输出。
        default_max_tokens=settings.llm_max_tokens,
    )
    # 返回兼容适配器。
    return OpenAICompatibleAdapter(config)


def build_runtime(
    settings: Settings,
    *,
    initialize_storage: bool = True,
    console_level: str = "INFO",
    log_redact_values: tuple[str, ...] = (),
) -> Runtime:
    """装配完整 Runtime。

    initialize_storage=False 适合只验证模型和 Agent 的单元测试。
    该函数是同步接口，不能在已经运行的事件循环中初始化存储；异步入口请使用
    build_runtime_async，避免创建出“对象存在但连接池未初始化”的半成品状态。
    """

    # 配置日志系统。
    configure_logging(
        settings.log_dir,
        console_level=console_level,
        redact_values=log_redact_values,
    )
    # 创建模型适配器。
    adapter = _build_adapter(settings)
    # 先解析工具白名单，再自动发现插件。
    preset = get_tool_preset(settings.tool_preset)
    # 工具注册中心。
    registry = ToolRegistry()
    # 自动发现 tools 包中的装饰器工具。
    discovered = registry.discover("harness_agent.tools")
    # 只将 preset 中的工具暴露给模型和 Agent。
    registry.activate_preset(preset)
    active_tools = [spec.name for spec in registry.list_specs()]
    # 构造爬虫配置。
    crawler_config = CrawlerConfig(
        # 请求超时。
        timeout_seconds=settings.crawler_timeout_seconds,
        # 网络重试。
        max_retries=settings.crawler_max_retries,
        # 并发上限。
        max_concurrency=settings.crawler_max_concurrency,
        # 同域名间隔。
        host_interval_seconds=settings.crawler_host_interval_seconds,
        # 重定向上限。
        max_redirects=settings.crawler_max_redirects,
        # 响应体上限。
        max_bytes=settings.crawler_max_bytes,
        # 正文字符上限。
        max_chars=settings.crawler_max_chars,
        # 内网访问开关。
        allow_private_network=settings.crawler_allow_private_network,
        # robots 开关。
        respect_robots=settings.crawler_respect_robots,
    )
    # 创建爬虫服务。
    crawler = CrawlService(
        crawler_config,
        cache_ttl_seconds=settings.crawler_cache_ttl_seconds,
        cache_size=settings.crawler_cache_size,
    )
    image_inspector = ImageInspectService(
        validate_url=crawler.validate_url,
        timeout_seconds=min(15.0, settings.crawler_timeout_seconds),
    )
    link_checker = LinkChecker(
        timeout_seconds=settings.agent_link_check_timeout_seconds,
        concurrency=settings.agent_link_check_concurrency,
        cache_ttl_seconds=settings.agent_link_check_cache_ttl_seconds,
        cache_size=settings.agent_link_check_cache_size,
    )
    # 默认不初始化存储。
    storage: PageStore | None = None
    # 按需初始化存储。
    if initialize_storage:
        # 同步函数内部要调用 asyncio.run，因此必须先确认当前没有运行中的事件循环。
        import asyncio

        try:
            # 有运行中的 loop 时不允许继续，否则只能跳过异步初始化。
            asyncio.get_running_loop()
        except RuntimeError:
            # 没有运行中的事件循环，可以安全地用 asyncio.run 完成初始化。
            candidate = create_page_store(settings)
            try:
                # 建表并创建连接池。
                asyncio.run(candidate.initialize())
            except Exception as exc:
                # 根据强一致配置决定是否让装配失败。
                if settings.storage_required:
                    # 强一致模式下直接暴露真实异常。
                    raise
                # 允许降级时记录告警，Runtime 继续以无存储模式运行。
                logger.warning("存储初始化失败，Runtime 将不持久化网页: {}", exc)
                storage = None
            else:
                # 初始化成功后才暴露存储对象。
                storage = candidate
        else:
            # 在异步上下文中明确报错，提示调用方改用异步装配函数。
            raise RuntimeError(
                "检测到运行中的事件循环，请使用 build_runtime_async(...) "
                "初始化存储"
            )
    # 构造 Agent 配置。
    agent_config = AgentConfig(
        # 最大轮数。
        max_steps=settings.agent_max_steps,
        # 总超时。
        timeout_seconds=settings.agent_timeout_seconds,
        # 温度。
        temperature=settings.llm_temperature,
        # 最大输出。
        max_tokens=settings.llm_max_tokens,
        # 上下文预算。
        max_context_chars=settings.agent_max_context_chars,
        # 工具调用预算。
        max_search_calls=settings.agent_max_search_calls,
        max_fetch_calls=settings.agent_max_fetch_calls,
        # 回答后的事实核验。
        verify_answers=settings.agent_verify_answers,
        verify_min_tool_calls=settings.agent_verify_min_tool_calls,
        verify_min_chars=settings.agent_verify_min_chars,
        # 输出前检查链接可用性。
        verify_links=settings.agent_verify_links,
    )
    # 按配置创建搜索后端；MultiBackendSearch 负责并发调用和结果融合。
    search_backends: list[SearchBackend] = []
    url_extractors: list[FirecrawlExtractor | TavilyExtractor] = []
    firecrawl_extractor_added = False
    tavily_extractor_added = False
    for backend_name in settings.websearch_backend_names:
        if backend_name == "baidu":
            search_backends.append(
                BaiduSearch(
                    api_key=settings.baidu_api_key,
                    timeout_seconds=settings.websearch_timeout_seconds,
                    max_retries=settings.websearch_max_retries,
                    retry_base_delay_seconds=settings.websearch_retry_base_delay_seconds,
                )
            )
        elif backend_name == "bing":
            search_backends.append(
                BingSearch(
                    timeout_seconds=settings.websearch_timeout_seconds,
                    max_retries=settings.websearch_max_retries,
                    retry_base_delay_seconds=settings.websearch_retry_base_delay_seconds,
                )
            )
        elif backend_name == "duckduckgo":
            search_backends.append(
                DuckDuckGoSearch(
                    timeout_seconds=settings.websearch_timeout_seconds,
                    max_retries=settings.websearch_max_retries,
                    retry_base_delay_seconds=settings.websearch_retry_base_delay_seconds,
                )
            )
        elif backend_name == "firecrawl":
            search_backends.append(
                FirecrawlSearch(
                    api_key=settings.firecrawl_api_key,
                    timeout_seconds=settings.websearch_timeout_seconds,
                    max_retries=settings.websearch_max_retries,
                    retry_base_delay_seconds=settings.websearch_retry_base_delay_seconds,
                )
            )
            if not firecrawl_extractor_added:
                url_extractors.append(
                    FirecrawlExtractor(
                        api_key=settings.firecrawl_api_key,
                        timeout_seconds=max(settings.websearch_timeout_seconds, 25.0),
                        max_retries=1,
                        retry_base_delay_seconds=settings.websearch_retry_base_delay_seconds,
                    )
                )
                firecrawl_extractor_added = True
        elif backend_name == "tavily":
            search_backends.append(
                TavilySearch(
                    api_key=settings.tavily_api_key,
                    search_depth=settings.tavily_search_depth,
                    timeout_seconds=settings.websearch_timeout_seconds,
                    max_retries=settings.websearch_max_retries,
                    retry_base_delay_seconds=settings.websearch_retry_base_delay_seconds,
                )
            )
            if settings.tavily_api_key and not tavily_extractor_added:
                url_extractors.append(
                    TavilyExtractor(
                        api_key=settings.tavily_api_key,
                        timeout_seconds=max(settings.websearch_timeout_seconds, 25.0),
                        max_retries=1,
                        retry_base_delay_seconds=settings.websearch_retry_base_delay_seconds,
                    )
                )
                tavily_extractor_added = True

    url_extractor: ChainedExtractor | None = (
        ChainedExtractor(url_extractors) if url_extractors else None
    )

    # 工具服务依赖。
    services: dict[str, Any] = {
        # 多后端搜索服务。
        "websearch": MultiBackendSearch(
            search_backends,
            cache_ttl_seconds=settings.websearch_cache_ttl_seconds,
            cache_size=settings.websearch_cache_size,
            max_per_domain=settings.websearch_max_per_domain,
        ),
        # 爬虫服务。
        "crawler": crawler,
        # 网页正文提取回退服务。
        "url_extractor": url_extractor,
        # 网页图片视觉检查服务。
        "image_inspector": image_inspector,
        # 存储服务。
        "storage": storage,
        # 存储失败是否必须让任务失败。
        "storage_required": settings.storage_required,
        # 搜索后自动预读的正文配置。
        "websearch_prefetch_results": settings.websearch_prefetch_results,
        "websearch_prefetch_timeout_seconds": settings.websearch_prefetch_timeout_seconds,
        "websearch_prefetch_max_chars": settings.websearch_prefetch_max_chars,
        # 最终回答的链接可用性检查器。
        "link_checker": link_checker,
    }
    # 会话管理。
    sessions = SessionManager(
        max_sessions=settings.session_max_count,
        ttl_seconds=settings.session_ttl_seconds,
    )
    # tracing 工厂。
    def trace_factory(session_id: str) -> TraceRecorder:
        """为每个会话创建独立 JSONL 记录器。"""

        # log_dir 已在配置中转为绝对路径。
        return TraceRecorder(settings.log_dir, session_id)

    # 构造 Agent。
    agent = Agent(
        # 模型适配器。
        adapter=adapter,
        # 工具注册中心。
        registry=registry,
        # 会话管理。
        sessions=sessions,
        # tracing 工厂。
        trace_factory=trace_factory,
        # Agent 配置。
        config=agent_config,
        # 工具服务。
        services=services,
    )
    # 记录装配结果。
    logger.info(
        "Runtime 装配完成 provider={} model={} preset={} tools={} discovered={} storage={}",
        settings.llm_provider,
        adapter.model_name,
        preset.name,
        active_tools,
        discovered,
        settings.storage_backend if storage else "none",
    )
    # 返回运行时。
    return Runtime(
        settings=settings,
        adapter=adapter,
        registry=registry,
        sessions=sessions,
        agent=agent,
        crawler=crawler,
        link_checker=link_checker,
        storage=storage,
    )


async def build_runtime_async(
    settings: Settings,
    *,
    initialize_storage: bool = True,
    console_level: str = "INFO",
    log_redact_values: tuple[str, ...] = (),
) -> Runtime:
    """异步装配版本，FastAPI 和 asyncio CLI 应优先使用。"""

    # 先复用同步装配中的非存储组件，再单独完成异步存储初始化。
    runtime = build_runtime(
        settings,
        initialize_storage=False,
        console_level=console_level,
        log_redact_values=log_redact_values,
    )
    # 按需初始化存储。
    if initialize_storage:
        # 创建具体存储。
        candidate = create_page_store(settings)
        try:
            # 执行异步初始化。
            await candidate.initialize()
            # 更新 Runtime 和 Agent 服务引用。
            runtime.storage = candidate
            # services 字典是可变对象，直接更新即可被工具看到。
            runtime.agent.services["storage"] = candidate
        except Exception as exc:
            # 根据强一致配置决定是否继续。
            if settings.storage_required:
                # 必须失败。
                raise
            # 降级运行并记录明确告警。
            logger.warning("存储初始化失败，任务将继续但不会持久化: {}", exc)
            # 确保工具看到 None。
            runtime.storage = None
            # 同步 services。
            runtime.agent.services["storage"] = None
    # 返回运行时。
    return runtime

