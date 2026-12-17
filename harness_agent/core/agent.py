"""Agent 兼容入口。

具体实现暂时保留在 _agent_legacy 中，便于在拆分核心循环时保持既有 import 稳定。
无状态上下文与答案核验策略入口位于 context_compactor.py 和 answer_verifier.py。
"""

from datetime import datetime

from ._agent_legacy import DEFAULT_SYSTEM_PROMPT, Agent, AgentConfig

__all__ = ["DEFAULT_SYSTEM_PROMPT", "Agent", "AgentConfig", "datetime"]
