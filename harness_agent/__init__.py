"""简化版 DeepSeek Harness Core 的顶层包。

本包只负责导出最常用的对象，具体实现分散在 core、adapters、tools、
storage、utils 和 entry 子包中，避免所有逻辑堆在一个文件里。
"""

# 版本号便于日志和接口返回中标识当前实现。
__version__ = "0.1.0"

# __all__ 明确公开 API，IDE 和 from harness_agent import * 都只暴露这些名称。
__all__ = ["__version__"]

