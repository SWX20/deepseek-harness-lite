"""Harness 内核包。

core 只定义抽象协议、数据结构和 Agent 调度逻辑，不直接依赖 DeepSeek、
aiohttp 或 MySQL，保证内核可以被单独测试和替换基础设施。
"""

