"""hybridinfer — HybridInfer（arXiv 2609.30270）的离线参考实现。

论文是「端边云三层热感知路由」：离线表格 Q-learning，状态=(热裕量 5 档 × 复杂度
3 箱)=15，动作=3 tier（on-device/edge/cloud），奖励
`r=w_q·q − w_l·ℓ − w_c·c − w_t·p + b_local·1[a=on-device]`，128 转移离线训练。

本包是**离线、纯 Python、仅标准库、可测试**的论文复现：官方仓库
`SimranKoul2026/HybridInfer` 404，据论文状态/奖励/过渡定义重实现，信号可注入、
转移合成，fidelity 边界见 README §fidelity。

    from hybridinfer import (
        HybridInferRouter, make_synthetic_transitions, learn_offline_q,
        Observation, Tier,
    )
    q = learn_offline_q(make_synthetic_transitions(seed=0))
    router = HybridInferRouter(q)
    d = router.route(Observation(word_count=12, multi_step=False, thermal_headroom=4))
    print(d.tier)  # on-device
"""

from __future__ import annotations

from . import models, state
from .models import (
    N_ACTIONS,
    TIER_ORDER,
    Observation,
    QLearningParams,
    RoutingDecision,
    Tier,
    TierSignals,
    Transition,
    tier_from_index,
    tier_index,
)
from .qlearning import greedy_policy, learn_offline_q, zero_q
from .router import HybridInferRouter
from .signals import (
    DefaultSignals,
    DefaultThermalPenalty,
    RewardConfig,
    compute_reward,
    default_reward,
    default_signals,
    default_thermal,
)
from .state import (
    COMPLEXITY_THRESHOLDS,
    MULTI_STEP_WEIGHT,
    N_HEADROOM_BINS,
    N_STATES,
    clamp_headroom,
    complexity_bin,
    complexity_score,
    state_components,
    state_index,
)
from .synthetic import N_TRANSITIONS, make_synthetic_transitions
from .offline import run_demo

__version__ = "0.1.0"

__all__ = [
    "models",
    "state",
    "N_ACTIONS",
    "TIER_ORDER",
    "Tier",
    "TierSignals",
    "Observation",
    "Transition",
    "QLearningParams",
    "RoutingDecision",
    "tier_index",
    "tier_from_index",
    "N_HEADROOM_BINS",
    "N_STATES",
    "COMPLEXITY_THRESHOLDS",
    "MULTI_STEP_WEIGHT",
    "clamp_headroom",
    "complexity_score",
    "complexity_bin",
    "state_index",
    "state_components",
    "DefaultSignals",
    "DefaultThermalPenalty",
    "RewardConfig",
    "compute_reward",
    "default_signals",
    "default_thermal",
    "default_reward",
    "zero_q",
    "learn_offline_q",
    "greedy_policy",
    "HybridInferRouter",
    "make_synthetic_transitions",
    "N_TRANSITIONS",
    "run_demo",
    "__version__",
]