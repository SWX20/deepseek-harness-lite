"""命令行启动入口。

示例：
    python -m harness_agent.entry.cli "帮我抓取 shturl.cc/ogLMN 并总结内容"
    python -m harness_agent.entry.cli "总结 https://example.com" --provider mock
"""

# argparse 是标准库命令行解析器。
import argparse
# asyncio 运行异步主流程。
import asyncio
# json 输出机器可读结果。
import json
# sys 控制退出码和标准输出。
import sys

# loguru 在入口兜底记录装配错误。
from loguru import logger

# 配置和异步 Runtime 装配。
from harness_agent.bootstrap import Runtime, build_runtime_async
from harness_agent.config import Settings, load_settings


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""

    # 描述会显示在 --help 顶部。
    parser = argparse.ArgumentParser(
        description="简化版 DeepSeek Harness Core + 爬虫 Agent",
    )
    # task 支持多个片段，便于 PowerShell 引号处理。
    parser.add_argument(
        "task",
        nargs="+",
        help="要执行的调研任务，例如：帮我抓取 example.com 并总结",
    )
    # 允许临时覆盖 .env 中的模型供应商。
    parser.add_argument(
        "--provider",
        choices=["deepseek", "openai_compatible", "mock"],
        default=None,
        help="临时覆盖 LLM_PROVIDER；mock 不需要 API Key",
    )
    # 临时覆盖最大步数。
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="临时覆盖 Agent 最大模型轮数",
    )
    # 临时覆盖温度。
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="临时覆盖模型温度",
    )
    # 只验证 Agent 和模型，不初始化数据库。
    parser.add_argument(
        "--no-storage",
        action="store_true",
        help="禁用网页持久化，仅用于调试",
    )
    # 输出紧凑 JSON 而非缩进格式。
    parser.add_argument(
        "--compact-json",
        action="store_true",
        help="输出单行 JSON，便于脚本消费",
    )
    # 返回解析器。
    return parser


def _apply_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    """把命令行参数写回 Settings。"""

    # 需要更新的字段。
    updates: dict[str, object] = {}
    # provider 显式传入时覆盖。
    if args.provider is not None:
        # 取值已经由 argparse choices 校验。
        updates["llm_provider"] = args.provider
    # 最大步数显式传入时校验范围。
    if args.max_steps is not None:
        # 与 AgentConfig 的范围保持一致。
        if not 1 <= args.max_steps <= 20:
            # 给出可读错误。
            raise ValueError("--max-steps 必须在 1 到 20 之间")
        # 写入更新字典。
        updates["agent_max_steps"] = args.max_steps
    # 温度显式传入时校验范围。
    if args.temperature is not None:
        # OpenAI 兼容范围是 0 到 2。
        if not 0 <= args.temperature <= 2:
            # 拒绝越界值。
            raise ValueError("--temperature 必须在 0 到 2 之间")
        # 写入更新字典。
        updates["llm_temperature"] = args.temperature
    # 没有更新时直接返回原对象。
    if not updates:
        # 避免不必要的复制。
        return settings
    # model_copy 更新配置；参数已在入口校验。
    return settings.model_copy(update=updates)


async def _run_agent(args: argparse.Namespace) -> int:
    """异步执行命令行任务。"""

    # 加载 .env 配置。
    settings = load_settings()
    # 应用命令行覆盖。
    settings = _apply_overrides(settings, args)
    # 运行时可空，finally 中判断。
    runtime: Runtime | None = None
    try:
        # 异步装配存储和 Agent。
        runtime = await build_runtime_async(
            settings,
            initialize_storage=not args.no_storage,
        )
        # 合并任务片段。
        task = " ".join(args.task).strip()
        # 执行 Agent。
        result = runtime.agent.run(task)
        # Agent.run 是协程，需要 await。
        final_result = await result
        # 转换 Pydantic 对象为 JSON 可序列化字典。
        payload = final_result.model_dump(mode="json")
        # 缩进或紧凑输出。
        print(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=None if args.compact_json else 2,
            )
        )
        # 成功返回 0，失败返回 2，便于 shell 判断。
        return 0 if final_result.success else 2
    except Exception as exc:
        # 装配或入口错误统一记录日志。
        logger.exception("CLI 执行失败: {}", exc)
        # 输出简洁错误，不把 traceback 混进 JSON。
        print(
            json.dumps(
                {
                    "success": False,
                    "error": str(exc),
                    "exception_type": exc.__class__.__name__,
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        # 退出码 1 表示程序级错误。
        return 1
    finally:
        # Runtime 存在时必须释放连接。
        if runtime is not None:
            # 等待关闭。
            await runtime.close()


def main() -> int:
    """命令行同步入口。"""

    # 构造解析器。
    parser = build_parser()
    # 解析参数。
    args = parser.parse_args()
    # asyncio.run 负责创建和关闭事件循环。
    return asyncio.run(_run_agent(args))


# 允许 python -m harness_agent.entry.cli 直接运行。
if __name__ == "__main__":
    # SystemExit 把返回码传给 shell。
    raise SystemExit(main())

