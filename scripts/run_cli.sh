#!/usr/bin/env bash
# Bash CLI 启动脚本，适用于 Linux 或 macOS。
set -euo pipefail

# 切到项目根目录。
cd "$(dirname "$0")/.."

# 优先使用虚拟环境。
PYTHON="./.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

# 第一个参数是任务，其余参数原样传给 CLI。
exec "$PYTHON" -m harness_agent.entry.cli "$@"

