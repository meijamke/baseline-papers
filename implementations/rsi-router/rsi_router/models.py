"""数据模型 / 契约（RSI-Router，arXiv 2609.34712）。

RSI-Router 是「大-小模型任务内协同」的子任务级路由：大模型 L=DeepSeek-V4.1-Flash、
小模型 S=Qwen3.5-9B。本模块定义**可注入接口契约**：子任务定义、识别规则、路由策略
（子任务 → 模型指派）、模型专属 skill、候选 endpoint，以及离线演化与推理所需的数据结构。

除本契约外，所有算法阶段（Subtask Mining / Routing Strategy Evolution /
Model-Specific Skill Evolution / Pareto-Optimal Router Selection）都是**离线、可注入、
确定性**的替代实现，对应论文由 Codex proposal agent 驱动的部分。详见 README §fidelity。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence, Tuple

# 论文固定的模型对（notes/2609.34712-RSI-Router.md）：
LARGE_MODEL_ID = "DeepSeek-V4.1-Flash"  # 大模型 L（≈云/边）
SMALL_MODEL_ID = "Qwen3.5-9B"           # 小模型 S（≈端）

# 模型档位标识（路由策略与 endpoint 使用）：
MODEL_LARGE = "large"
MODEL_SMALL = "small"
MODELS = (MODEL_LARGE, MODEL_SMALL)

# 推理时依「前 K 步历史」预测子任务；论文取 K=3。
HISTORY_STEPS = 3

# 无任何识别规则命中时的兜底子任务名（策略对未知子任务默认回落到大模型）。
DEFAULT_SUBTASK = "general"

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> Tuple[str, ...]:
    """把文本切成小写 token（字母/数字/下划线，其余作分隔符）。"""
    return tuple(t.lower() for t in _TOKEN_RE.findall(text))


def count_tokens(text: str) -> int:
    """离线 token 计数（仅用于成本结构的相对量，非真实分词器）。"""
    return len(tokenize(text))


@dataclass(frozen=True)
class Endpoint:
    """候选 endpoint：名称 + 模型 id + 档位。"""

    name: str
    model: str
    tier: str  # MODEL_LARGE | MODEL_SMALL


@dataclass(frozen=True)
class SubtaskDefinition:
    """子任务定义（Stage ① Subtask Mining 的产物之一）。"""

    name: str
    description: str


@dataclass(frozen=True)
class IdentificationRule:
    """识别规则：给定最近 K 步历史文本，为某子任务打一个非负分。"""

    subtask: str
    keywords: Tuple[str, ...] = ()
    weight: float = 1.0

    def score(self, history_text: str) -> float:
        """按关键词 token 命中次数打非负分（无正则化，供跨子任务 argmax 比较）。"""
        tokens = tokenize(history_text)
        hits = sum(1 for kw in self.keywords for tok in tokens if tok == kw)
        return self.weight * float(hits)


@dataclass(frozen=True)
class Skill:
    """模型专属 skill：注入到 (子任务, 模型) 的提示文本 + 合成收益。

    ``boost`` 是离线替代真实质量提升的显式合成参数（论文的 skill 由 Codex 生成并带来
    经验性质量收益；离线用确定性的小幅收益模拟，见 README §fidelity）。
    """

    subtask: str
    model: str  # MODEL_LARGE | MODEL_SMALL
    text: str
    boost: float = 0.0


@dataclass(frozen=True)
class RoutingStrategy:
    """路由策略：子任务 → 模型指派（Stage ② 的候选、Stage ④ 的种群个体）。"""

    name: str
    assignment: Mapping[str, str]  # subtask name -> MODEL_LARGE | MODEL_SMALL

    def model_for(self, subtask: str) -> str:
        """未知子任务默认回落到大模型（安全默认）。"""
        return self.assignment.get(subtask, MODEL_LARGE)


@dataclass(frozen=True)
class RouterKnowledge:
    """可注入接口的完整知识包：子任务定义 + 识别规则 + 路由策略 + 模型专属 skill。"""

    subtasks: Tuple[SubtaskDefinition, ...] = ()
    rules: Tuple[IdentificationRule, ...] = ()
    strategy: RoutingStrategy = field(
        default_factory=lambda: RoutingStrategy("all-large", {})
    )
    skills: Tuple[Skill, ...] = ()

    def skill_for(self, subtask: str, model: str) -> Optional[Skill]:
        for s in self.skills:
            if s.subtask == subtask and s.model == model:
                return s
        return None


@dataclass(frozen=True)
class TraceStep:
    """一步（子任务级）轨迹：文本 + 子任务标签 + 各模型（带/不带 skill）成功与否 + token 量。"""

    text: str
    subtask: str
    large_succeeds: bool
    small_succeeds: bool
    large_with_skill: bool
    small_with_skill: bool
    input_tokens: int
    output_tokens: int

    def succeeds(self, model: str, skill: Optional[Skill]) -> bool:
        """路由到 ``model``；若附上 (subtask, model) skill 则用带 skill 的成功位。"""
        if model == MODEL_LARGE:
            return self.large_with_skill if skill is not None else self.large_succeeds
        return self.small_with_skill if skill is not None else self.small_succeeds


@dataclass(frozen=True)
class Trajectory:
    """一个多步任务轨迹（子任务级步骤序列）。"""

    steps: Tuple[TraceStep, ...]


@dataclass(frozen=True)
class RouterDecision:
    """推理时一次路由决策的输出。"""

    subtask: str
    model: str  # MODEL_LARGE | MODEL_SMALL
    endpoint: Endpoint
    skill_text: Optional[str]
    confidence: float  # 子任务预测置信度 ∈ [0,1]
