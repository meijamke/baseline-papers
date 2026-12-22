"""官方 `delegent` 包的薄封装（接入层）。

本模块是「接入官方实现」的入口：把 100% 的 harness 逻辑（search 循环、relay、Delegate 子代理、
evidence check、BM25、frontier/SLM 后端）委托给官方 ``delegent`` 包
（https://github.com/castorini/delegent，Apache-2.0），本仓库不重写算法。这里只补两件事：

1. 惰性 import + 清晰的安装指引（离线环境下官方包可能未安装）；
2. 把官方 ``agent.answer`` 的结果与 usage ledger 映射成 DeviceRouterBench 的统一口径
   （质量/成本/延迟三轴，见 README §五）。
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from . import contract

# 官方包：``pip install "delegent @ git+https://github.com/castorini/delegent"``
# （pip 依赖仅 requests + numpy；无 GPU、无 API key 也可跑离线单测与 demo）。
try:  # pragma: no cover - 取决于部署是否安装官方包
    import delegent as _official
    # 官方包的顶层 __init__ 只暴露 __version__，子模块需显式 import 才会成为包属性。
    import delegent.agent  # noqa: F401
    import delegent.bm25  # noqa: F401
    import delegent.corpus  # noqa: F401
    import delegent.delegate  # noqa: F401
    import delegent.frontier  # noqa: F401
    import delegent.ledger  # noqa: F401
    import delegent.relay  # noqa: F401
    import delegent.slm  # noqa: F401
    import delegent.sse  # noqa: F401
except Exception as _exc:  # noqa: BLE001
    _official = None
    _IMPORT_ERROR = _exc


def is_available() -> bool:
    """官方 ``delegent`` 包是否已安装。"""
    return _official is not None


def get_delegent():
    """返回官方 ``delegent`` 模块；未安装时给出安装指引的 ``ImportError``。"""
    if _official is None:
        raise ImportError(
            "官方 Delegent 实现未安装。请执行：\n"
            '    pip install "delegent @ git+https://github.com/castorini/delegent"\n'
            "（pip 依赖仅 requests + numpy；离线单测与 demo 无需 GPU / API key。）"
        ) from _IMPORT_ERROR
    return _official


def answer(question: str, frontier: Any, corpus: Any, delegate: Any = None, *,
           max_steps: int = 100, ledger: Any = None, frontier_model: str | None = None) -> dict:
    """用官方 search 循环回答一题（等价于 ``delegent.agent.answer``）。

    ``frontier`` 需实现 ``stream(payload, usage_sink, ...)``（Anthropic SSE），``corpus`` 需
    ``search(query)`` / ``doc(docid)``，``delegate`` 为官方 ``delegate.Delegate``。离线 demo 的
    scripted 替身见 ``offline.py``。
    """
    d = get_delegent()
    return d.agent.answer(question, frontier, corpus, delegate, max_steps=max_steps,
                          ledger=ledger, frontier_model=frontier_model)


def to_bench_result(result: Mapping[str, Any],
                    prices: Optional[Mapping[str, tuple[float, float, float]]] = None,
                    frontier_model: str | None = None) -> dict:
    """把官方 ``agent.answer`` 的结果映射成 DeviceRouterBench 统一口径。

    官方结果字段（见官方 ``delegent/agent.py::answer``）：``answer / frontier_calls /
    frontier_input_tokens / frontier_cached_tokens / frontier_output_tokens / seconds /
    delegations / slm_calls / actions``。本函数**只读透传**，不改变语义；质量标签（solved）
    离线不可判，由 bench 侧用隐藏测试（编码）或 LLM-as-judge（搜索）回填（见 README §五）。

    ``frontier_model`` 是官方结果里**不带**的 frontier 模型名（``answer()`` 不返回它，ledger
    里才有）；提供它才能用 ``prices`` 算 frontier $。缺价时抛 ``KeyError``（不静默错价）。
    """
    rows = _usage_rows(result, frontier_model or "frontier")
    frontier_usd = contract.frontier_cost(rows, prices) if prices else None
    return {
        "answer": result.get("answer"),
        # 质量轴：二值「任务是否解决」，离线无 hidden tests / judge → 留 None 待 bench 回填
        "quality_label": None,
        # 成本轴：纯货币 $/token（frontier API，含 prompt caching）；延迟不进成本
        "frontier_cost_usd": frontier_usd,
        "frontier_calls": result.get("frontier_calls"),
        "frontier_input_tokens": result.get("frontier_input_tokens"),
        "frontier_cached_tokens": result.get("frontier_cached_tokens"),
        "frontier_output_tokens": result.get("frontier_output_tokens"),
        # 延迟轴：wall-clock 任务秒，**独立报告**，非成本成分、非优化目标
        "wall_clock_seconds": result.get("seconds"),
        # 委派（subtask 级，区别于整任务路由）：delegation 次数 + SLM 调用步数
        "n_delegations": len(result.get("delegations") or []),
        "slm_calls": result.get("slm_calls"),
        "delegations": _slim_delegations(result.get("delegations")),
    }


def assign_calls(rows: Sequence[Mapping[str, Any]]) -> dict:
    """把 usage ledger 行按角色聚合成端/云端点调用计数（每 call 一次确定性指派）。"""
    counts = {contract.TIER_CLOUD: 0, contract.TIER_EDGE: 0}
    for r in rows:
        tier = contract.tier_for_role(r.get("role"))
        counts[tier] += 1
    return counts


def summarize_ledger(rows: Sequence[Mapping[str, Any]],
                     prices: Optional[Mapping[str, tuple[float, float, float]]] = None) -> dict:
    """把 usage ledger 聚合成 DeviceRouterBench 的 cost/latency 报告口径。

    ``rows`` 的每行含 ``role / model / seconds / input_tokens / cached_input_tokens /
    output_tokens``（官方 ``delegent-usage.jsonl`` 的一行）。
    """
    frontier = [r for r in rows if r.get("role") == contract.ROLE_FRONTIER]
    slm = [r for r in rows if r.get("role") == contract.ROLE_SLM]
    return {
        "n_frontier_calls": len(frontier),
        "n_slm_calls": len(slm),
        "frontier_cost_usd": contract.frontier_cost(rows, prices) if prices else None,
        # 延迟独立报告：每 call 的 wall-clock 秒，frontier 与 SLM 分列（不进成本）
        "frontier_seconds": round(sum(r.get("seconds") or 0.0 for r in frontier), 3),
        "slm_seconds": round(sum(r.get("seconds") or 0.0 for r in slm), 3),
        "calls_by_tier": assign_calls(rows),
    }


def _usage_rows(result: Mapping[str, Any], model: str) -> list[dict]:
    """从 answer 结果的聚合 token 字段构造一条 frontier 用量行，供 cost 复用公式。

    成本公式对 token 数线性，故用聚合字段（``frontier_input_tokens`` 等）等价于按 step
    逐行求和。``model`` 来自调用方（官方结果不返回模型名，ledger 里才有）。
    """
    return [{
        "role": contract.ROLE_FRONTIER,
        "model": model,
        "input_tokens": result.get("frontier_input_tokens"),
        "cached_input_tokens": result.get("frontier_cached_tokens"),
        "output_tokens": result.get("frontier_output_tokens"),
    }]


def _slim_delegations(delegations: Any) -> list:
    """委派条目的紧凑视图（task / deliverable / SLM 步数 / 是否完成 / 秒 / SLM token）。"""
    out = []
    for d in delegations or []:
        out.append({
            "task": (d or {}).get("task"),
            "deliverable": (d or {}).get("deliverable"),
            "slm_steps": (d or {}).get("slm_steps"),
            "finished": (d or {}).get("finished"),
            "seconds": (d or {}).get("seconds"),
            "slm_input_tokens": (d or {}).get("slm_input_tokens"),
            "slm_output_tokens": (d or {}).get("slm_output_tokens"),
        })
    return out


__all__ = [
    "is_available",
    "get_delegent",
    "answer",
    "to_bench_result",
    "assign_calls",
    "summarize_ledger",
]