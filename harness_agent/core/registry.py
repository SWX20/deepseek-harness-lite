"""插件式工具注册中心。

工具通过装饰器声明名称、描述和 Pydantic 参数模型。注册中心自动生成 JSON Schema，
并在执行前完成参数校验；Agent 只拿工具名字符串，不需要 import 具体工具实现。
"""

# asyncio 提供超时控制。
import asyncio
# importlib 用于按包名自动导入工具模块。
import importlib
# inspect 用于读取函数签名和类型注解。
import inspect
# pkgutil 用于遍历包内模块，实现插件自动发现。
import pkgutil
# dataclass 保存工具定义，避免为简单结构引入 ORM。
from dataclasses import dataclass, field
# get_type_hints 解析字符串形式的前向注解。
# Any/Awaitable/Callable 描述工具函数与任意结构化结果。
from typing import Any, Awaitable, Callable, get_type_hints

# Pydantic 的 ValidationError 能提供字段级错误。
from pydantic import BaseModel, ValidationError

# 项目异常用于统一错误处理。
from harness_agent.core.exceptions import (
    ToolError,
    ToolNotFoundError,
    ToolTimeoutError,
    ToolValidationError,
)
# preset 限制自动发现后实际暴露给模型的工具。
from harness_agent.core.presets import ToolPreset
# ToolSpec 是发送给模型的工具描述。
from harness_agent.core.schemas import ToolSpec


@dataclass(slots=True)
class ToolContext:
    """工具执行时由 Agent 注入的运行时上下文。"""

    # 当前会话 ID。
    session_id: str
    # 本次任务的 tracing 记录器。
    tracer: Any
    # services 保存 crawler、storage 等依赖，避免工具模块使用全局单例。
    services: dict[str, Any] = field(default_factory=dict)


# 工具函数类型：第一个参数是 Pydantic 参数模型，第二个参数是上下文。
ToolFunction = Callable[[BaseModel, ToolContext], Awaitable[Any]]


@dataclass(slots=True)
class ToolDefinition:
    """注册中心内部保存的完整工具定义。"""

    # 模型可见的工具名。
    name: str
    # 模型可见的工具描述。
    description: str
    # Pydantic 参数模型类。
    args_model: type[BaseModel]
    # 实际执行函数。
    function: ToolFunction
    # 单次工具执行超时。
    timeout_seconds: float = 60.0

    def to_spec(self) -> ToolSpec:
        """生成发送给模型的 ToolSpec。"""

        # model_json_schema 会自动包含字段类型、约束和 required 列表。
        schema = self.args_model.model_json_schema()
        # 顶层必须是 object，Pydantic 对 BaseModel 默认满足。
        return ToolSpec(
            # 工具名。
            name=self.name,
            # 工具说明。
            description=self.description,
            # 参数 schema。
            parameters=schema,
        )


class ToolRegistry:
    """工具定义与执行入口。"""

    def __init__(self) -> None:
        """创建空注册表。"""

        # 使用普通字典保持插入顺序，工具列表在 prompt 中更稳定。
        self._tools: dict[str, ToolDefinition] = {}

    def register_definition(self, definition: ToolDefinition) -> None:
        """注册一个完整 ToolDefinition。"""

        # 同名覆盖属于主动扩展行为，但需要让开发者看见。
        if definition.name in self._tools:
            # 覆盖旧实现，常用于测试注入假工具。
            pass
        # 写入注册表。
        self._tools[definition.name] = definition

    def register(
        self,
        *,
        function: ToolFunction,
        name: str | None = None,
        description: str | None = None,
        args_model: type[BaseModel] | None = None,
        timeout_seconds: float = 60.0,
    ) -> ToolDefinition:
        """手动注册工具，供装饰器和测试复用。"""

        # 未指定参数模型时从函数签名自动推断。
        inferred_model = args_model or self._infer_args_model(function)
        # 工具名默认使用函数名。
        tool_name = name or function.__name__
        # 描述默认使用参数模型 docstring，再退回到函数 docstring。
        tool_description = (
            description
            or inspect.getdoc(inferred_model)
            or inspect.getdoc(function)
            or f"调用工具 {tool_name}"
        )
        # 构造不可变语义的定义对象。
        definition = ToolDefinition(
            # 名称必须非空。
            name=tool_name,
            # 描述确保模型知道何时调用。
            description=tool_description,
            # 参数模型类型。
            args_model=inferred_model,
            # 原始执行函数。
            function=function,
            # 超时必须为正数。
            timeout_seconds=max(0.1, float(timeout_seconds)),
        )
        # 写入注册中心。
        self.register_definition(definition)
        # 返回定义，便于装饰器附加到函数对象。
        return definition

    def tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> Callable[[ToolFunction], ToolFunction]:
        """返回装饰器，把带类型注解的异步函数注册为工具。"""

        def decorator(function: ToolFunction) -> ToolFunction:
            """实际装饰逻辑。"""

            # 注册函数并生成定义。
            definition = self.register(
                # 被装饰函数。
                function=function,
                # 可覆盖工具名。
                name=name,
                # 可覆盖描述。
                description=description,
                # 工具超时。
                timeout_seconds=timeout_seconds,
            )
            # 把定义挂到函数属性上，便于其他 Registry 自动发现。
            setattr(function, "__harness_tool__", definition)
            # 原样返回函数，不改变调用方式。
            return function

        # 返回装饰器。
        return decorator

    @staticmethod
    def _infer_args_model(function: Callable[..., Any]) -> type[BaseModel]:
        """从函数第一个参数的类型注解推断 Pydantic 模型。"""

        # get_type_hints 能解析 from __future__ import annotations 产生的字符串注解。
        hints = get_type_hints(function)
        # 获取函数参数列表。
        parameters = list(inspect.signature(function).parameters.values())
        # 工具函数至少需要一个参数。
        if not parameters:
            # 给出明确修复建议。
            raise TypeError(f"工具函数 {function.__name__} 必须接收一个 Pydantic 参数模型")
        # 取第一个参数的类型注解。
        annotation = hints.get(parameters[0].name)
        # 注解必须是 BaseModel 子类。
        if not isinstance(annotation, type) or not issubclass(annotation, BaseModel):
            # 在导入阶段立即失败，避免把错误拖到运行时。
            raise TypeError(
                f"工具函数 {function.__name__} 的第一个参数必须标注为 Pydantic BaseModel 子类"
            )
        # 返回参数模型类。
        return annotation

    def discover(self, package_name: str = "harness_agent.tools") -> list[str]:
        """自动导入包内全部模块并收集带装饰器的工具。"""

        # 导入工具包本身，确保 package.__path__ 可用。
        package = importlib.import_module(package_name)
        # 收集本次发现的工具名。
        discovered: list[str] = []
        # 遍历包内模块；base 或私有模块由命名约定排除。
        for module_info in pkgutil.iter_modules(package.__path__, prefix=f"{package_name}."):
            # 跳过以下划线开头的内部模块。
            if module_info.name.rsplit(".", 1)[-1].startswith("_"):
                # 继续下一个模块。
                continue
            # 导入模块会执行模块级装饰器。
            module = importlib.import_module(module_info.name)
            # 检查模块中的所有对象，找到当前或之前装饰过的函数。
            for value in vars(module).values():
                # 只处理带内部定义属性的可调用对象。
                definition = getattr(value, "__harness_tool__", None)
                # 没有定义属性说明不是工具函数。
                if not isinstance(definition, ToolDefinition):
                    # 跳过普通函数和类。
                    continue
                # 把定义复制到当前注册中心，支持测试创建多个独立 Registry。
                self.register_definition(definition)
                # 记录工具名。
                discovered.append(definition.name)
        # 返回发现结果，bootstrap 可以打印或断言。
        return discovered

    def list_specs(self) -> list[ToolSpec]:
        """返回全部工具的模型描述。"""

        # 按注册顺序生成，保持接口调用稳定性。
        return [definition.to_spec() for definition in self._tools.values()]

    def activate_preset(self, preset: ToolPreset) -> None:
        """只保留 preset 声明的工具。"""

        missing = sorted(set(preset.tool_names) - self._tools.keys())
        if missing:
            raise ToolNotFoundError(
                f"preset {preset.name!r} 引用了未注册的工具",
                details={
                    "preset": preset.name,
                    "missing": missing,
                    "available": sorted(self._tools),
                },
            )
        self._tools = {name: self._tools[name] for name in preset.tool_names}

    def get(self, name: str) -> ToolDefinition:
        """按名称获取工具定义。"""

        # 缺工具时抛出专用异常。
        definition = self._tools.get(name)
        # 不存在则进入错误分支。
        if definition is None:
            # details 列出可用工具，便于调试模型幻觉。
            raise ToolNotFoundError(
                f"工具 {name!r} 不存在",
                details={"requested": name, "available": sorted(self._tools)},
            )
        # 返回定义。
        return definition

    async def execute(
        self,
        name: str,
        raw_arguments: dict[str, Any],
        context: ToolContext,
    ) -> Any:
        """校验参数并执行工具。

        返回值为工具自定义对象，通常由工具包装成 ToolResult。
        """

        # 先查找工具定义。
        definition = self.get(name)
        # 使用 Pydantic 进行严格参数校验，额外字段是否拒绝由参数模型自身决定。
        try:
            # model_validate 接收模型生成的字典。
            arguments = definition.args_model.model_validate(raw_arguments)
        except ValidationError as exc:
            # errors() 包含字段路径、错误类型和输入值。
            raise ToolValidationError(
                f"工具 {name} 参数校验失败",
                details={"errors": exc.errors(include_url=False)},
            ) from exc
        # 执行函数可能返回协程，统一用 inspect 判断是否需要 await。
        try:
            # 给每个工具单独设置超时，防止某个网页请求拖死整个 Agent。
            result = definition.function(arguments, context)
            # 异步函数结果需要等待。
            if inspect.isawaitable(result):
                # wait_for 在超时后取消内部任务。
                result = await asyncio.wait_for(result, timeout=definition.timeout_seconds)
            # 返回结果。
            return result
        except asyncio.TimeoutError as exc:
            # 转换成项目统一异常。
            raise ToolTimeoutError(
                f"工具 {name} 执行超时",
                details={"timeout_seconds": definition.timeout_seconds},
            ) from exc
        except ToolError:
            # 工具自己抛出的业务异常直接向上传递。
            raise
        except Exception as exc:
            # 未预期异常包装为 ToolError，同时保留原始异常链。
            raise ToolError(
                f"工具 {name} 执行失败: {exc}",
                details={"exception_type": exc.__class__.__name__},
            ) from exc


# 默认注册中心只负责收集插件定义；每个 Runtime 会复制定义到自己的 Registry。
DEFAULT_TOOL_REGISTRY = ToolRegistry()


def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    timeout_seconds: float = 60.0,
) -> Callable[[ToolFunction], ToolFunction]:
    """项目级工具装饰器，注册到默认中心并留下自动发现标记。"""

    # 直接复用 Registry 的装饰器实现。
    return DEFAULT_TOOL_REGISTRY.tool(
        name=name,
        description=description,
        timeout_seconds=timeout_seconds,
    )

