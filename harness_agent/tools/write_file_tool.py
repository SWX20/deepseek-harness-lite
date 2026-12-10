"""在当前 Runner 工作目录写入 UTF-8 文本产物文件。"""

from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

from harness_agent.core.exceptions import ToolError
from harness_agent.core.registry import ToolContext, tool
from harness_agent.core.schemas import ToolResult


class WriteFileArgs(BaseModel):
    """write_file 工具参数。"""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        min_length=1,
        max_length=1024,
        description="相对于本题工作目录的文件路径，使用 / 分隔，不能包含 ..",
    )
    text: str = Field(description="要写入文件的 UTF-8 文本内容")


@tool(
    name="write_file",
    description="按用户要求在本题工作目录创建或更新 UTF-8 文本文件，并返回其路径。",
    timeout_seconds=10.0,
)
async def write_file(args: WriteFileArgs, context: ToolContext) -> ToolResult:
    """安全校验相对路径和产物大小上限后写入 UTF-8 文件。"""

    working_dir = Path(context.services["runner_working_dir"]).resolve()
    relative_path = PurePosixPath(args.path)
    # 拒绝绝对路径、空段以及 . / .. 路径穿越。
    if relative_path.is_absolute() or any(part in {"", ".", ".."} for part in relative_path.parts):
        raise ToolError("文件路径必须是工作目录内不含 .. 的相对路径")
    if "\\" in args.path:
        raise ToolError("文件路径必须使用 / 分隔")

    destination = working_dir.joinpath(*relative_path.parts)
    resolved_destination = destination.resolve()
    # 结合符号链接解析后再次确认目标路径不离开工作目录。
    if not resolved_destination.is_relative_to(working_dir):
        raise ToolError("文件路径不能离开本题工作目录")
    if len(args.text.encode("utf-8")) > 12 * 1024 * 1024:
        raise ToolError("单个文件不能超过 12 MiB")

    outputs = context.services["runner_outputs"]
    output_path = relative_path.as_posix()
    if output_path not in {item["path"] for item in outputs} and len(outputs) >= 100:
        raise ToolError("单题最多生成 100 个文件")
    # 统计除当前覆盖目标外的已有产物总字节数，避免超出总限额。
    existing_size = sum(
        (working_dir / item["path"]).stat().st_size
        for item in outputs
        if item["path"] != output_path and (working_dir / item["path"]).is_file()
    )
    if existing_size + len(args.text.encode("utf-8")) > 12 * 1024 * 1024:
        raise ToolError("所有产物合计不能超过 12 MiB")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(args.text, encoding="utf-8")
    if not destination.is_file():
        raise ToolError("文件产物写入后无法读取")

    summary = "已生成用户要求的 UTF-8 文本文件"
    output = {"path": output_path, "content": summary}
    for index, item in enumerate(outputs):
        if item["path"] == output_path:
            outputs[index] = output
            break
    else:
        outputs.append(output)
    return ToolResult(
        content=f"文件已写入：{output_path}",
        structured_data={"path": output_path, "characters": len(args.text)},
    )
