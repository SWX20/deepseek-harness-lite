"""答案复核与链接验活策略。"""

from typing import Any

from harness_agent.core.schemas import ChatMessage
from harness_agent.core.session import AgentSession


async def ensure_working_links(agent: Any, *, session: AgentSession, answer: str, tracer: Any) -> str:
    """验证最终回答中的链接并补充可用来源。"""

    return await agent._ensure_working_links(
        session=session,
        answer=answer,
        tracer=tracer,
    )


def verification_context(agent: Any, session: AgentSession) -> list[ChatMessage]:
    """为答案核验构造紧凑上下文。"""

    return agent._verification_context(session)


async def verify_answer(
    agent: Any,
    *,
    session: AgentSession,
    draft: str,
    tracer: Any,
    deadline: float | None = None,
) -> str:
    """对工具型回答做一次事实核验，失败时保留原文。"""

    return await agent._verify_answer(
        session=session,
        draft=draft,
        tracer=tracer,
        deadline=deadline,
    )
