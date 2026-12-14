#!/usr/bin/env sh
set -eu

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export LLM_PROVIDER="${LLM_PROVIDER:-mock}"
export API_HOST="${API_HOST:-127.0.0.1}"
export CRAWLER_ALLOW_PRIVATE_NETWORK="${CRAWLER_ALLOW_PRIVATE_NETWORK:-true}"

cd "$PROJECT_ROOT"
if [ -x ".venv/bin/python" ]; then
    exec .venv/bin/python -m harness_agent.entry.api
fi
exec python -m harness_agent.entry.api
