"""官方 `prorouter` 包的薄封装（接入层）。

本模块是「接入官方实现」的入口：把 100% 的学得 verifier 与路由决策委托给官方
``prorouter`` 包（https://github.com/xinyuangui2/pro-router，Apache-2.0），本仓库
不重写算法。这里只补两件事：

1. 惰性 import + 清晰的安装指引（离线环境下官方包可能未安装）；
2. 把官方 ``RouteResult`` 映射成 DeviceRouterBench 的统一口径。
"""

from __future__ import annotations

from typing import Any, Optional

# 官方包：``pip install "prorouter @ git+https://github.com/xinyuangui2/pro-router"``
# （pip 安装仅需 NumPy）。train 需 ``prorouter[train]``，prescorer 需
# ``prorouter[prescorer]``，serving 需 ``prorouter[serving]``（Ray + vllm==0.19.1 + GPU）。
try:  # pragma: no cover - 取决于部署是否安装官方包
    import prorouter as _official
except Exception as _exc:  # noqa: BLE001
    _official = None
    _IMPORT_ERROR = _exc


def is_available() -> bool:
    """官方 ``prorouter`` 包是否已安装。"""
    return _official is not None


def get_prorouter():
    """返回官方 ``prorouter`` 模块；未安装时给出安装指引的 ``ImportError``。"""
    if _official is None:
        raise ImportError(
            "官方 Pro-Router 实现未安装。请执行：\n"
            '    pip install "prorouter @ git+https://github.com/xinyuangui2/pro-router"\n'
            "（pip 安装仅需 NumPy；demo 无 GPU 可跑。train 需 prorouter[train]，"
            "serving 需 prorouter[serving]。）"
        ) from _IMPORT_ERROR
    return _official


def route(
    messages: list,
    small: Any,
    large: Any,
    *,
    verifier: Any = None,
    threshold: Optional[float] = None,
    source: Optional[str] = None,
    **params: Any,
):
    """用官方 ``Router`` 路由一条多模态 chat 请求（输入输出契约见 README §三）。

    ``small`` / ``large`` 是官方 ``Endpoint`` 或任意 ``f(messages, **params)``
    返回 OpenAI 风格响应；小模型后端必须返回 log-probs（``logprobs=True,
    top_logprobs=20``）。
    """
    pr = get_prorouter()
    router = pr.Router(
        small=small,
        large=large,
        verifier=verifier if verifier is not None else pr.Verifier.from_pretrained(),
        threshold=threshold,
    )
    return router.chat(messages, source=source, **params)


def to_bench_result(r: Any) -> dict:
    """把官方 ``RouteResult`` 映射成 DeviceRouterBench 的统一输出口径。

    官方 ``RouteResult`` 字段（见官方 ``prorouter/router.py``）：
    ``text / tier / score / threshold / small_response / large_response /
    small_latency_s / large_latency_s / prescore``，``tier ∈ {"small","large"}``。
    本函数**只读透传**，不改变语义；成本/延迟轴由 bench 侧用 token / 每步秒补
    （本路由器本身不计算成本/延迟——见 README §五）。
    """
    return {
        "selected_endpoint": getattr(r, "tier", None),
        "tier": getattr(r, "tier", None),
        "text": getattr(r, "text", None),
        "score": getattr(r, "score", None),          # 小模型答案正确的估计概率 ∈ [0,1]
        "threshold": getattr(r, "threshold", None),
        "escalated": bool(getattr(r, "escalated", False)),
        "prescore": getattr(r, "prescore", None),
        "small_latency_s": getattr(r, "small_latency_s", None),
        "large_latency_s": getattr(r, "large_latency_s", None),
    }


__all__ = ["is_available", "get_prorouter", "route", "to_bench_result"]