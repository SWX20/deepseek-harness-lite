"""工具返回值的兼容导出。

ToolResult 定义在 core.schemas 中，确保 core 不反向依赖 tools；本模块保留导出，
让工具代码可以使用语义更直观的 harness_agent.tools.base import。
"""

# 只做重新导出，不重复定义模型，避免同一个概念出现两个类型。
from harness_agent.core.schemas import ToolResult

# __all__ 明确模块公开名称。
__all__ = ["ToolResult"]

