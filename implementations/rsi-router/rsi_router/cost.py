"""成本模型（USD，口径逐字引 notes/2609.34712-RSI-Router.md）。

论文成本定义（§3.1 原文）：

    "Costs are reported in USD using the official DeepSeek-V4.1-Flash input and output
    prices. We estimate the corresponding small-model prices using a fixed 1:30
    reference ratio informed by GPU-hour measurements on H200 … Costs include all
    test-time LLM calls and tokens, including subtask routing and skill context."

笔记未给出 DeepSeek-V4.1-Flash 的**具体美元单价**，因此默认单价是**文档化占位价**（可
注入官方价覆盖）；「小模型 = 大模型 × 1:30 固定参考比」这一结构性关系**逐字保留**，
且「路由调用与 skill 上下文 token 计入成本」也逐字保留（``route_cost_usd``）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from . import models
from .models import MODEL_LARGE, MODEL_SMALL, TraceStep

# 默认占位单价（USD / 每百万 token）。笔记只给了「官方价 + 小模型 1:30」口径、未给具体
# 美元数字；此处为文档化占位参考价，仅用于结构复现与帕累托维度，可注入真实官方价覆盖。
DEFAULT_LARGE_INPUT_USD_PER_1M = 1.00
DEFAULT_LARGE_OUTPUT_USD_PER_1M = 2.00

# 论文固定的小模型 1:30 参考比（附录 C 估算，非官方价）。
SMALL_RATIO = 1.0 / 30.0

# 推理时路由调用：小模型当路由器预测子任务，输出 token 数取固定小值（子任务名）。
ROUTING_OUTPUT_TOKENS = 4


@dataclass(frozen=True)
class Pricing:
    """美元单价：大模型官方价（注入）+ 小模型 = 大模型 × SMALL_RATIO。"""

    large_input_usd_per_1m: float = DEFAULT_LARGE_INPUT_USD_PER_1M
    large_output_usd_per_1m: float = DEFAULT_LARGE_OUTPUT_USD_PER_1M
    small_ratio: float = SMALL_RATIO

    def input_usd(self, model: str) -> float:
        base = self.large_input_usd_per_1m
        return base if model == MODEL_LARGE else base * self.small_ratio

    def output_usd(self, model: str) -> float:
        base = self.large_output_usd_per_1m
        return base if model == MODEL_LARGE else base * self.small_ratio

    def cost_of_call(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """一次 LLM 调用的美元成本（输入 + 输出 token）。"""
        return (
            input_tokens * self.input_usd(model) + output_tokens * self.output_usd(model)
        ) / 1_000_000.0


def default_pricing() -> Pricing:
    return Pricing()


def route_cost_usd(
    pricing: Pricing,
    model: str,
    step: TraceStep,
    skill: Optional[models.Skill],
    routing_input_tokens: int,
    routing_output_tokens: int = ROUTING_OUTPUT_TOKENS,
) -> float:
    """一次路由决策的美元成本 = 执行调用（含 skill 上下文 token）+ 路由调用（小模型）。

    逐字保留论文口径「Costs include all test-time LLM calls and tokens, including
    subtask routing and skill context」：路由调用由小模型承担、按小模型单价计；skill
    上下文 token 计入被选模型的输入。
    """
    skill_tokens = models.count_tokens(skill.text) if skill is not None else 0
    exec_cost = pricing.cost_of_call(model, step.input_tokens + skill_tokens, step.output_tokens)
    routing_cost = pricing.cost_of_call(
        MODEL_SMALL, routing_input_tokens, routing_output_tokens
    )
    return exec_cost + routing_cost