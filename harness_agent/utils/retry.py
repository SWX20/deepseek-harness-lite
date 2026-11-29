"""通用重试与退避计算。"""

# random 用于给指数退避加入抖动，避免大量请求同时重试。
import random

# Pydantic 让重试策略也具备字段范围校验。
from pydantic import BaseModel, Field


class RetryPolicy(BaseModel):
    """一次重试策略的参数。"""

    # 最大重试次数，不包含第一次请求。
    max_retries: int = Field(default=3, ge=0, le=10)
    # 第一次退避的秒数。
    base_delay_seconds: float = Field(default=0.5, gt=0, le=30)
    # 单次退避上限，防止第 8 次重试睡太久。
    max_delay_seconds: float = Field(default=8.0, gt=0, le=120)
    # 抖动比例，0.2 表示最终延迟上下浮动约 20%。
    jitter_ratio: float = Field(default=0.2, ge=0, le=1)

    def delay_for_attempt(self, attempt: int) -> float:
        """计算第 attempt 次重试前的等待时间。

        attempt 从 1 开始，使用指数退避：base * 2^(attempt-1)。
        """

        # 指数增长并封顶。
        exponential = min(
            self.max_delay_seconds,
            self.base_delay_seconds * (2 ** max(0, attempt - 1)),
        )
        # 抖动范围是 exponential 的正负 jitter_ratio。
        jitter = exponential * self.jitter_ratio
        # uniform 返回随机浮点数，让并发客户端错峰。
        jittered = exponential + random.uniform(-jitter, jitter)
        # 延迟不能为负。
        return max(0.0, jittered)

