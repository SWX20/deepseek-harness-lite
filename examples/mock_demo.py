"""无 API Key 的完整离线演示。

运行：
    python examples/mock_demo.py

该脚本会启动一个临时本地网页，使用 Mock 模型触发 crawl_webpage，完成
“任务 -> 工具调用 -> 网页清洗 -> SQLite 持久化 -> 最终摘要 -> tracing”全链路。
"""

# asyncio 运行异步服务和 Agent。
import asyncio
# Path 定位项目根目录。
from pathlib import Path
# sys 让脚本可以直接从任意工作目录运行。
import sys

# aiohttp.web 启动临时网页服务。
from aiohttp import web

# 当前文件位于 examples 目录，parent.parent 是项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 把项目根目录加入导入路径。
sys.path.insert(0, str(PROJECT_ROOT))

# Runtime 异步装配。
from harness_agent.bootstrap import build_runtime_async
# 配置加载。
from harness_agent.config import load_settings


# 演示页面包含导航、广告、正文和页脚，用来验证清洗效果。
DEMO_HTML = """
<!doctype html>
<html lang="zh-CN">
<head>
    <meta charset="utf-8">
    <title>Agent 工程实践演示</title>
    <meta name="description" content="一个用于离线演示的本地页面">
</head>
<body>
    <nav class="top-nav">首页 | 产品 | 关于我们</nav>
    <div class="ad-banner">广告：立即购买</div>
    <main>
        <article>
            <h1>Agent 工程实践演示</h1>
            <p>这个页面由本地 aiohttp 服务返回，不依赖外网。</p>
            <p>Agent 会自动调用爬虫工具，清洗导航和广告，再把正文回填给模型。</p>
            <p>抓取结果会写入 SQLite，并生成一份可回放的 JSONL tracing。</p>
        </article>
    </main>
    <footer>版权所有，不应进入正文</footer>
</body>
</html>
"""


async def article(request: web.Request) -> web.Response:
    """返回演示文章页。"""

    # 明确 UTF-8，验证爬虫编码识别。
    return web.Response(
        text=DEMO_HTML,
        content_type="text/html",
        charset="utf-8",
    )


async def main() -> int:
    """启动本地网页并执行一次完整 Agent 任务。"""

    # 创建临时 Web 应用。
    app = web.Application()
    # 注册演示页面。
    app.router.add_get("/article", article)
    # 创建 runner。
    runner = web.AppRunner(app)
    # 初始化应用。
    await runner.setup()
    # 监听本机随机端口，避免端口冲突。
    site = web.TCPSite(runner, "127.0.0.1", 0)
    # 启动监听。
    await site.start()
    # 从 socket 读取实际端口。
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    # 构造本地页面 URL。
    demo_url = f"http://127.0.0.1:{port}/article"

    # 加载基础配置，并覆盖为离线演示参数。
    settings = load_settings().model_copy(
        update={
            # 使用 Mock 模型，不需要 API Key。
            "llm_provider": "mock",
            # 演示服务在本机，必须显式允许内网地址。
            "crawler_allow_private_network": True,
            # 本地单页面无需限速等待。
            "crawler_host_interval_seconds": 0.0,
            # 缩短演示超时。
            "crawler_timeout_seconds": 5.0,
            # 演示只重试一次。
            "crawler_max_retries": 1,
            # Agent 总超时保持较短。
            "agent_timeout_seconds": 30.0,
            # 使用独立数据库文件，避免污染正常实验数据。
            "sqlite_path": PROJECT_ROOT / "data" / "mock_demo.db",
            # 日志仍然写入项目 logs 目录。
            "log_dir": PROJECT_ROOT / "logs",
        }
    )

    # 异步装配模型、工具、爬虫、存储和 Agent。
    runtime = await build_runtime_async(settings)
    try:
        # 构造与需求文档一致的调研任务。
        task = f"帮我抓取 {demo_url} 并总结内容"
        # 执行 Agent 主循环。
        result = await runtime.agent.run(task)
        # 输出结构化结果。
        print("=" * 60)
        print("Agent 结果")
        print("=" * 60)
        print(result.model_dump_json(indent=2))
        # tracing 文件由 session_id 唯一确定。
        trace_path = PROJECT_ROOT / "logs" / "runs" / f"{result.session_id}.jsonl"
        # 输出可回放文件位置。
        print(f"\nTracing 文件: {trace_path}")
        # 输出数据库位置。
        print(f"SQLite 文件:  {settings.sqlite_path}")
        # 成功返回 0。
        return 0 if result.success else 2
    finally:
        # 释放 HTTP 连接和数据库资源。
        await runtime.close()
        # 关闭临时网页服务。
        await runner.cleanup()


if __name__ == "__main__":
    # asyncio.run 创建和关闭事件循环。
    raise SystemExit(asyncio.run(main()))
