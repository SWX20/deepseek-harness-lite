"""工具 preset 定义与查询。"""

from dataclasses import dataclass

from harness_agent.core.exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class ToolPreset:
    """按名称分组、允许 Agent 使用的工具白名单。"""

    name: str
    tool_names: tuple[str, ...]
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("preset name 不能为空")
        if len(set(self.tool_names)) != len(self.tool_names):
            raise ValueError(f"preset {self.name!r} 中存在重复工具")


TOOL_PRESETS = {
    "research": ToolPreset(
        name="research",
        tool_names=("websearch", "web_fetch", "crawl_webpage", "inspect_image"),
        description="网页调研：允许搜索公开网页、读取指定网页并保存抓取结果。",
    ),
    "runner": ToolPreset(
        name="runner",
        tool_names=("websearch", "web_fetch", "write_file", "inspect_image"),
        description="非交互单题运行：允许网页调研并在本题工作目录生成文件。",
    ),
}


def get_tool_preset(name: str) -> ToolPreset:
    """返回指定 preset；名称无效时列出可用选项。"""

    preset = TOOL_PRESETS.get(name)
    if preset is None:
        raise ConfigurationError(
            f"未知工具 preset：{name!r}",
            details={"available": sorted(TOOL_PRESETS)},
        )
    return preset
