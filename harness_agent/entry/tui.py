"""网页调研 Agent 的交互式终端入口。"""

import asyncio

from harness_agent.bootstrap import Runtime, build_runtime_async
from harness_agent.config import load_settings


async def run_tui() -> int:
    """使用已配置的 Agent Runtime 启动交互循环。"""

    runtime: Runtime | None = None
    try:
        runtime = await build_runtime_async(load_settings())
        session = await runtime.sessions.create("交互式终端聊天")
        print(
            "DeepSeek Harness Lite — 多轮聊天。直接输入问题，"
            "/search <关键词> 搜索，/reset 清空上下文，/help 帮助，/quit 退出。"
        )

        while True:
            try:
                line = await asyncio.to_thread(input, "\n你> ")
            except EOFError:
                break

            message = line.strip()
            if not message:
                continue
            if message.lower() in {"/quit", "/exit"}:
                break
            if message.lower() == "/help":
                print("直接输入问题继续当前对话。")
                print("/search <关键词> 强制搜索；/reset 开始新对话；/quit 退出。")
                continue
            if message.lower() == "/reset":
                session = await runtime.sessions.create("交互式终端聊天")
                print("已开始新对话。")
                continue
            if message.startswith("/fetch"):
                url = message[len("/fetch") :].strip()
                if not url:
                    print("用法：/fetch <网页 URL>")
                    continue
                message = f"请调用 web_fetch 读取并总结这个网页：{url}"
            if message.startswith("/search"):
                query = message[len("/search") :].strip()
                if not query:
                    print("用法：/search <关键词>")
                    continue
                message = (
                    "请调用 websearch 搜索以下内容，并直接依据搜索结果的标题、摘要和来源链接用中文回答。"
                    "除非我明确要求读取或核验某个网页，否则不要调用 web_fetch 或 crawl_webpage；"
                    f"如果搜索失败，请说明失败原因，不要猜测网址或反复抓取页面。查询：{query}"
                )

            result = await runtime.agent.run_turn(session, message)
            print(f"\n助手> {result.answer}")
            print(f"[session={result.session_id}，工具调用={result.tool_call_count}]")

    finally:
        if runtime is not None:
            await runtime.close()

    return 0


def main() -> int:
    try:
        return asyncio.run(run_tui())
    except KeyboardInterrupt:
        print("\n已退出。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
