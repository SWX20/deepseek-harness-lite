# PowerShell CLI 启动脚本。
param(
    # 任务文本必须由调用方传入。
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Task,
    # 可选模型供应商覆盖。
    [string]$Provider = ""
)

# 切换到项目根目录，保证 .env 和相对路径稳定。
Set-Location (Split-Path -Parent $PSScriptRoot)

# 优先使用项目虚拟环境。
$Python = if (Test-Path ".\.venv\Scripts\python.exe") {
    ".\.venv\Scripts\python.exe"
} else {
    "python"
}

# 构造参数数组，避免任务文本被 PowerShell 错误拆分。
$Arguments = @("-m", "harness_agent.entry.cli", $Task)

# provider 非空时追加覆盖参数。
if ($Provider -ne "") {
    $Arguments += @("--provider", $Provider)
}

# 执行 CLI。
& $Python @Arguments

# 把 Python 退出码原样传给调用方。
exit $LASTEXITCODE

