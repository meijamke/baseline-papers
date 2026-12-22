"""合成转移：生成 128 条 (s, a, r, s')，种子可复现。

真实数据（论文）来自有 60 test prompt 的部署轨迹，代码 404 无法获取；本实现按工单
「合成转移」约定生成：行为策略=均匀随机，状态=热裕量×复杂度，奖励=注入信号算得，
下一状态按热漂移（on-device 产热→裕量 −1；edge/cloud 散热→裕量 +1，夹取 0..4），
复杂度在一次转移内保持不变（同一条待路由查询）。所有随机性来自显式种子。
"""

from __future__ import annotations

import random

from .models import (
    TIER_ORDER,
    Transition,
    tier_from_index,
)
from .signals import (
    DefaultSignals,
    DefaultThermalPenalty,
    RewardConfig,
    SignalsProvider,
    ThermalPenaltyModel,
    compute_reward,
)
from .state import (
    N_COMPLEXITY_BINS,
    N_HEADROOM_BINS,
    clamp_headroom,
    state_index,
)

N_TRANSITIONS: int = 128  # 论文：128 转移离线训练。


def make_synthetic_transitions(
    n: int = N_TRANSITIONS,
    seed: int = 0,
    signals: SignalsProvider | None = None,
    thermal: ThermalPenaltyModel | None = None,
    cfg: RewardConfig | None = None,
    behavior: str = "uniform",
) -> list[Transition]:
    """生成 n 条合成 (s,a,r,s')，固定种子完全可复现。

    - `behavior`：数据收集时的行为策略，仅支持 `"uniform"`（均匀随机，文档化默认）。
    - 奖励不含随机噪声：合成转移的随机性仅在状态采样；信号噪声需由调用方在注入的
      `signals` 里体现（保持「固定种子即完全可复现」）。
    """
    if behavior != "uniform":
        raise ValueError("behavior 仅支持 'uniform'（其他行为策略未实现）")

    rng = random.Random(seed)
    signals = signals if signals is not None else DefaultSignals()
    thermal = thermal if thermal is not None else DefaultThermalPenalty()
    cfg = cfg if cfg is not None else RewardConfig()

    transitions: list[Transition] = []
    for _ in range(n):
        headroom = rng.randrange(N_HEADROOM_BINS)
        complexity = rng.randrange(N_COMPLEXITY_BINS)
        s = state_index(headroom, complexity)

        a = rng.randrange(len(TIER_ORDER))
        tier = tier_from_index(a)
        sig = signals.signals(tier, complexity)
        r = compute_reward(sig, tier, headroom, thermal, cfg)

        # 热漂移：on-device 产热裕量 −1；edge/cloud 卸载散热 +1；复杂度不变。
        next_headroom = clamp_headroom(headroom - 1 if a == 0 else headroom + 1)
        next_s = state_index(next_headroom, complexity)

        transitions.append(Transition(state=s, action=a, reward=r, next_state=next_s))

    return transitions