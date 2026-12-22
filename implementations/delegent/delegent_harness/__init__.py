"""delegent_harness — 接入官方 Delegent（arXiv:2611.33098）的薄封装。

官方实现：https://github.com/castorini/delegent （Apache-2.0）。
Delegent 是端-云多智能体 harness（本地 SLM + 云端 frontier，subtask 级委派），**不是**经典
per-query cost-latency 路由器——主循环每次调用到云 frontier、子任务每次调用到本地 SLM，
SLM 永不自行作答，无任何被学得的 router。本包**不重写算法**：harness 逻辑全部委托给官方
``delegent`` 包，只提供契约（``contract``）、接入层（``adapter``）与离线 demo（``offline``）。

    # 先安装官方实现（pip 依赖仅 requests + numpy）
    pip install "delegent @ git+https://github.com/castorini/delegent"

    from delegent_harness.contract import cost, role, normalize_usage   # 契约（离线可跑）
    cost(rows, {"gpt-x": (2.0, 0.10, 10.0)})                            # frontier $ (纯货币)

    from delegent_harness.adapter import answer, to_bench_result
    to_bench_result(raw, {"gpt-x": (2.0, 0.10, 10.0)}, frontier_model="gpt-x")
    # → {answer, quality_label, frontier_cost_usd, wall_clock_seconds, ...}

    # 离线 demo（无 GPU / 无网络）：python -m delegent_harness.offline
"""

from . import contract
from .adapter import (
    answer,
    assign_calls,
    get_delegent,
    is_available,
    summarize_ledger,
    to_bench_result,
)

__version__ = "0.1.0"


def __getattr__(name):
    # 惰性加载 offline：避免包导入时把 demo 模块提前拉进 sys.modules（否则
    # ``python -m delegent_harness.offline`` 会触发 runpy 的重复模块告警）。
    if name == "run_demo":
        from .offline import run_demo

        return run_demo
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "contract",
    "get_delegent",
    "is_available",
    "answer",
    "to_bench_result",
    "assign_calls",
    "summarize_ledger",
    "run_demo",
    "__version__",
]