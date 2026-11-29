"""可自动发现的工具包。

新增工具时，在本目录添加模块并使用 @tool 装饰器即可；ToolRegistry.discover
会自动 import 本包下的模块并收集工具定义。
"""

