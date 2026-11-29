# PowerShell FastAPI 启动脚本。
param(
    # 可选模型供应商覆盖。
    [string]$Provider = ""
)

# 切换到项目根目录。
Set-Location (Split-Path -Parent $PSScriptRoot)

# 优先使用项目虚拟环境。
$Python = if (Test-Path ".\.venv\Scripts\python.exe") {
    ".\.venv\Scripts\python.exe"
} else {
    "python"
}

# 构造启动参数。
$Arguments = @("-m", "harness_agent.entry.api")

# 设置临时环境变量覆盖 provider。
if ($Provider -ne "") {
    $env:LLM_PROVIDER = $Provider
}

# 启动服务。
& $Python @Arguments

# 传递退出码。
exit $LASTEXITCODE

