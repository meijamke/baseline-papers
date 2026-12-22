"""Delegent 输入/输出契约（逐行移植自官方 `castorini/delegent`，Apache-2.0）。

Delegent 不是「每查询选模型」的经典路由器，而是**端-云多智能体 harness**：云端 frontier
模型主导每个任务，把「易 legwork 子任务」委派给本地 GPU 上的 SLM 子代理；主循环的每次调用
都到 frontier（云）、每个子任务调用都到 SLM（端），SLM 永不自行作答。因此本模块只移植
「契约」所需的三块**非算法**逻辑，让口径在离线、无 GPU、无官方依赖时也可被 pytest 确定性验证：

1. ``ledger.py::cost`` —— 论文式 (3)/§3 的**纯货币** frontier 成本 $/token（含 prompt caching）；
2. ``relay.py::normalize_usage`` —— Anthropic / OpenAI 两种 usage 记账 → 统一的
   ``{input_tokens, cached_input_tokens, output_tokens}`` 口径；
3. ``relay.py::Relay.role`` —— **按角色**的端/云指派（主循环→frontier/云，子任务→SLM/端）。

这三点是「口径 + 确定性角色指派」的管线件，不包含任何被学得的模型或推理后端。完整 harness
（search 循环、relay、BM25、frontier/SLM 后端）通过 ``adapter.py`` 委托给官方 ``delegent`` 包。

官方源（供逐行核对）：
- https://github.com/castorini/delegent/blob/main/src/delegent/ledger.py
- https://github.com/castorini/delegent/blob/main/src/delegent/relay.py
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

# ---- 口径常量 -----------------------------------------------------------------

# 论文 §3 Cost 式：cost = $2·T_in^uncached + $0.10·T_in^cached + $10·T_out，
# T 单位为百万 token，output 含 reasoning tokens（GPT-6.1-Sol OpenAI API 定价）。
# 官方约化为 (uncached, cached, output) 美元/百万 token 三元组。
DEFAULT_PRICES: Mapping[str, tuple[float, float, float]] = {"gpt-6.1-sol": (2.0, 0.10, 10.0)}

ROLE_FRONTIER = "frontier"  # 云端 frontier 模型（主循环）
ROLE_SLM = "slm"            # 本地 SLM（子任务 / subagent）
ROLES = (ROLE_FRONTIER, ROLE_SLM)

TIER_CLOUD = "cloud"        # 端/云映射：frontier → 云
TIER_EDGE = "edge"          # 端/云映射：SLM → 端（本地 GPU，非训练式模型已可替换）


# ---- 1. frontier 成本（纯货币 $/token，含 prompt caching） ----------------------


def cost(rows: Sequence[Mapping[str, Any]], prices: Mapping[str, tuple[float, float, float]] | None = None,
         role: str = ROLE_FRONTIER) -> float:
    """指定角色的美元成本：未缓存输入、缓存输入、输出（含 reasoning）逐 token 计费。

    ``rows`` 是 usage ledger 行（官方 ``delegent-usage.jsonl`` 的一行），字段含
    ``role`` / ``model`` / ``input_tokens`` / ``cached_input_tokens`` / ``output_tokens``；
    未命中 ``prices`` 的模型抛 ``KeyError``（官方行为，避免静默错价）。纯货币口径，
    **不包含任何 latency/delay/time 成分**（延迟是独立报告轴，见 README）。
    """
    merged: dict[str, tuple[float, float, float]] = {**DEFAULT_PRICES, **(prices or {})}
    total = 0.0
    for r in rows:
        if r.get("role") != role:
            continue
        p = merged.get(str(r.get("model")))
        if p is None:
            raise KeyError(f"no price for model {r.get('model')!r}; pass prices")
        cached = r.get("cached_input_tokens") or 0
        uncached = (r.get("input_tokens") or 0) - cached
        total += (uncached * p[0] + cached * p[1] + (r.get("output_tokens") or 0) * p[2]) / 1e6
    return total


def frontier_cost(rows: Sequence[Mapping[str, Any]],
                  prices: Mapping[str, tuple[float, float, float]] | None = None) -> float:
    """frontier 角色（云）的美元成本，等价于 ``cost(rows, prices, role='frontier')``。"""
    return cost(rows, prices, role=ROLE_FRONTIER)


def slm_cost(rows: Sequence[Mapping[str, Any]],
             prices: Mapping[str, tuple[float, float, float]] | None = None) -> float:
    """SLM 角色（端）的美元成本，等价于 ``cost(rows, prices, role='slm')``。

    **口径边界如实标注**：论文只对编码任务按 Chutes API 定价 SLM（$0.039/M 输入、
    $1.25/M 输出，见 notes §③），搜索日志无 per-call token 计数故**未量化** SLM 成本；
    官方 ``DEFAULT_PRICES`` 亦只含 frontier 模型。此函数只是把堆到 SLM 角色上的 ledger
    行交给同一公式，价格须由调用方提供，缺价抛 ``KeyError``。
    """
    return cost(rows, prices, role=ROLE_SLM)


# ---- 2. usage 记账归一化（Anthropic / OpenAI 两种口径 → 统一字段） ---------------


def normalize_usage(usage: Mapping[str, Any]) -> dict[str, Any]:
    """Anthropic 或 OpenAI usage 对象 → 统一记账字段（与官方 ``relay.normalize_usage`` 一致）。

    input_tokens 总是**含**缓存 token（cached 是 input 的子集）；Anthropic 的
    cache_creation 额外记入 ``cache_write_tokens``。
    """
    if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:  # Anthropic
        read = usage.get("cache_read_input_tokens") or 0
        write = usage.get("cache_creation_input_tokens") or 0
        return {
            "input_tokens": (usage.get("input_tokens") or 0) + read + write,
            "cached_input_tokens": read,
            "cache_write_tokens": write,
            "output_tokens": usage.get("output_tokens"),
        }
    details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    return {
        "input_tokens": usage.get("input_tokens", usage.get("prompt_tokens")),
        "cached_input_tokens": details.get("cached_tokens"),
        "output_tokens": usage.get("output_tokens", usage.get("completion_tokens")),
    }


# ---- 3. 按角色的端/云指派（非经典「每查询」路由器） ------------------------------


def role(model: str, *, frontier_model: str | None = None, slm_model: str | None = None,
         attached: bool = False) -> str:
    """一次模型调用的端/云角色判定（官方 ``Relay.role`` 的逐行移植）。

    - **launcher（默认）**：主循环命名 frontier 模型的调用 → 云（``frontier``），其余一切
      调用（subagent / 小辅助模型）→ 端（``slm``）。
    - **attached**：代理自选它的 frontier 模型，只有命名 SLM 模型的调用归端，其余透传为云。

    关键点（fidelity 边界）：指派**只看角色/模型名**，无任何 learned router、无阈值、无
    logprob 信号。委派「什么」由 frontier 模型自主决定（subtask 粒度），属委托决策，不是
    本函数能表达的经典成本-延迟权衡。
    """
    if attached:
        return ROLE_SLM if model == slm_model else ROLE_FRONTIER
    return ROLE_FRONTIER if model == frontier_model else ROLE_SLM


def tier_for_role(r: str) -> str:
    """角色 → DeviceRouterBench 端/云端点（cloud 前沿 / edge 本地 SLM）。"""
    return {"frontier": TIER_CLOUD, "slm": TIER_EDGE}[r]


__all__ = [
    "DEFAULT_PRICES",
    "ROLE_FRONTIER",
    "ROLE_SLM",
    "ROLES",
    "TIER_CLOUD",
    "TIER_EDGE",
    "cost",
    "frontier_cost",
    "slm_cost",
    "normalize_usage",
    "role",
    "tier_for_role",
]