#!/usr/bin/env bash
# Bash FastAPI 启动脚本。
set -euo pipefail

# 切到项目根目录。
cd "$(dirname "$0")/.."

# 优先使用虚拟环境。
PYTHON="./.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

# 启动 ASGI 服务。
exec "$PYTHON" -m harness_agent.entry.api

