# PowerShell 测试启动脚本，使用标准库 unittest，不依赖 pytest 插件。
Set-Location (Split-Path -Parent $PSScriptRoot)

# 优先使用项目虚拟环境。
$Python = if (Test-Path ".\.venv\Scripts\python.exe") {
    ".\.venv\Scripts\python.exe"
} else {
    "python"
}

# -v 显示每个用例名称，-s tests 指定测试目录。
& $Python -m unittest discover -s tests -v

# 传递退出码。
exit $LASTEXITCODE

