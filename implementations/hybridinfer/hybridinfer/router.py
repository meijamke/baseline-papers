"""路由：观测 → 状态 → 贪心 Q → tier 指派（可注入信号/热惩罚/奖励配置）。"""

from __future__ import annotations

from typing import Sequence

from .models import Observation, RoutingDecision, Tier, tier_from_index
from .signals import (
    DefaultSignals,
    DefaultThermalPenalty,
    RewardConfig,
    SignalsProvider,
    ThermalPenaltyModel,
)
from .state import complexity_bin, state_index


class HybridInferRouter:
    """端边云三层热感知路由器。

    持有一张已学好的 Q 表（15×3），对每次观测：
    1. `word_count` + `multi_step` → 复杂度箱（阈值 30/70）；
    2. 与 `thermal_headroom` 合成状态下标；
    3. 取该状态 Q 值最大的一档 tier（tie 取最小下标）；
    4. 返回 tier、该 tier 的注入信号与三档 Q 值。
    """

    def __init__(
        self,
        q: Sequence[Sequence[float]],
        signals: SignalsProvider | None = None,
        thermal: ThermalPenaltyModel | None = None,
        cfg: RewardConfig | None = None,
    ):
        self.q = [list(row) for row in q]
        self.signals = signals if signals is not None else DefaultSignals()
        self.thermal = thermal if thermal is not None else DefaultThermalPenalty()
        self.cfg = cfg if cfg is not None else RewardConfig()

    def _state(self, obs: Observation) -> int:
        cbin = complexity_bin(obs.word_count, obs.multi_step)
        return state_index(obs.thermal_headroom, cbin)

    def route(self, obs: Observation) -> RoutingDecision:
        s = self._state(obs)
        row = self.q[s]
        best_a = max(range(len(row)), key=lambda a: row[a])
        tier: Tier = tier_from_index(best_a)
        cbin = complexity_bin(obs.word_count, obs.multi_step)
        sig = self.signals.signals(tier, cbin)
        return RoutingDecision(
            state=s,
            tier=tier,
            signals=sig,
            q_values=(row[0], row[1], row[2]),
        )

    def route_batch(self, obs_list: Sequence[Observation]) -> list[RoutingDecision]:
        return [self.route(obs) for obs in obs_list]

    def policy(self) -> list[Tier]:
        """返回 15 个状态各自选择的 tier（下标 0..14）。"""
        return [tier_from_index(max(range(len(row)), key=lambda a: row[a])) for row in self.q]
