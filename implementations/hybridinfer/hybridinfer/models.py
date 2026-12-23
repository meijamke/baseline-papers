"""数据模型与契约：tier、可注入信号、观测、转移、Q 参数、路由决策。

本模块只定义数据形状，不含任何算法逻辑（算法见 qlearning / router / signals）。
所有字段均可由调用方注入，符合工单「可注入接口 + 合成数据」约定。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Tier(str, Enum):
    """端边云三层（论文 §动作=3 tier）。"""

    ON_DEVICE = "on-device"  # 设备 Llama 3.2 3B q4（走 MLC-LLM）
    EDGE = "edge"  # 边缘 Llama 3.1 8B + dense 检索（走 Ollama）
    CLOUD = "cloud"  # 云端 GPT-4o


# 动作顺序固定，用于 (state × action) 表格索引；ON_DEVICE 恒为 index 0。
TIER_ORDER: tuple[Tier, Tier, Tier] = (Tier.ON_DEVICE, Tier.EDGE, Tier.CLOUD)
N_ACTIONS: int = len(TIER_ORDER)


def tier_index(tier: Tier) -> int:
    """tier → 动作下标（0=on-device / 1=edge / 2=cloud）。"""
    return TIER_ORDER.index(tier)


def tier_from_index(idx: int) -> Tier:
    return TIER_ORDER[idx]


@dataclass(frozen=True)
class TierSignals:
    """一档 tier 在给定复杂度箱下的可注入信号。

    - `quality`：质量，论文口径为 **BERTScore-F1 (roberta-large)**，取值 [0,1]，
      是「语义相似度而非准确率」。
    - `latency_ms`：每查询**总延迟 (ms)**（论文延迟口径「总延迟 + TTFT」两项中的第一项）。
    - `ttft_ms`：每查询 **TTFT (ms)**（论文延迟口径中的第二项）。论文仅在 notes 转述
      「总延迟(ms) + TTFT」两项，**未给 TTFT 数值、无法二次核实**；默认 0.0 是
      文档化占位值，**非论文数值**，真实值须由调用方通过注入接口提供。
    - `cost_usd`：每查询货币成本 **USD/query**（on-device / edge 为 0.0）。
    """

    quality: float
    latency_ms: float
    cost_usd: float
    ttft_ms: float = 0.0


@dataclass(frozen=True)
class Observation:
    """一次路由请求的可注入观测，决定状态的两个分量。

    - `word_count`：提示词词数。
    - `multi_step`：是否多步（布尔，折算为 `20 · multiStepFlag`）。
    - `thermal_headroom`：热裕量档位 0..4（4=最充裕/最凉，0=无裕量/最热）。
    """

    word_count: int
    multi_step: bool
    thermal_headroom: int


@dataclass(frozen=True)
class Transition:
    """离线训练的一条 (s, a, r, s') 转移；state 均为离散 0..14 下标。"""

    state: int
    action: int
    reward: float
    next_state: int


@dataclass(frozen=True)
class QLearningParams:
    """表格 Q-learning 超参（均可注入，默认见 README §四）。

    - `alpha`：学习率。
    - `gamma`：折扣因子。
    - `n_sweeps`：对固定转移集整体更新的整轮数（离线批量 Q-learning）。
    - `init_q`：Q 表初值。
    """

    alpha: float = 0.1
    gamma: float = 0.9
    n_sweeps: int = 200
    init_q: float = 0.0


@dataclass(frozen=True)
class RoutingDecision:
    """路由结果：状态、指派 tier、该 tier 的信号、全动作 Q 值（供诊断）。"""

    state: int
    tier: Tier
    signals: TierSignals
    q_values: tuple[float, float, float]