#!/usr/bin/env bash
# Bash 测试启动脚本。
set -euo pipefail

# 切到项目根目录。
cd "$(dirname "$0")/.."

# 优先使用虚拟环境。
PYTHON="./.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

# 运行标准库 unittest。
exec "$PYTHON" -m unittest discover -s tests -v

