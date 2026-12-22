"""端边云三层拓扑 + 阈值路由（§2.1 tier model / Fig 1 + §10.1 组合论证）。

论文 §2.1 把分层推理建模为一条能力/距离递增的链：``local`` / ``edge`` / ``regional``
前向层 + ``datacenter`` 后盾层；任何后盾以下的层都是「前向层」，查询在**能接受它的
最低层**被解决，否则升级（escalate）到上一级，最终到数据中台后盾。§10.1 明确：本
文只证明**两层级（单一 seam）**的命题 1，多层级链未证明，仅给「每一 seam 都满足
自己的命题 1 → 链可行区是各 seam 可行区之交集」的**组合论证**（conf. moderate）。

本模块据此把三层拓扑实现为**每个 seam 一个两层级命题 1 实例的合成**：
- 每层 forward tier `i` 与后盾构成一个 seam，`κ_i = c_L_i / c_D`，workload 为
  `(q_i, u, δ)`；
- seam `i` 可行 ⟺ `κ_i < 1 - e_q(q_i, u, δ, ROC_i)`（命题 1）；
- 链可行 ⟺ 所有 seam 可行（§10.1 组合论证，非论文证明）。

同时提供「阈值路由」的判定函数：`confidence >= threshold` 则本层接受、否则升级。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .condition import feasible, kappa_ceil, kappa_floor
from .models import Workload
from .roc import ROC, min_escalation_for_quality, signal_roc

# 论文的三层前向层顺序（§2.1 / Fig 1）。
FORWARD_TIER_NAMES = ("local", "edge", "regional")
BACKSTOP_NAME = "datacenter"


@dataclass(frozen=True)
class ForwardTier:
    """链上一个前向层。"""

    name: str
    accuracy: float  # q_i：该层（小）模型在该 workload 上的准确率
    local_cost: float  # c_L_i：该层一次 forward pass 的边际成本

    def __post_init__(self) -> None:
        if not (0.0 < self.accuracy < 1.0):
            raise ValueError(f"accuracy 必须在 (0,1)，得到 {self.accuracy!r}")
        if self.local_cost <= 0.0:
            raise ValueError(f"local_cost 必须 > 0，得到 {self.local_cost!r}")


@dataclass(frozen=True)
class TierTopology:
    """三层链拓扑（local/edge/regional + datacenter 后盾）。"""

    forward_tiers: Tuple[ForwardTier, ...]
    backstop_error: float  # u：后盾误差率
    escalation_cost: float  # c_D：升级到后盾的边际成本（所有 seam 共用）
    delta: float  # δ：可容忍超额误差

    def __post_init__(self) -> None:
        if len(self.forward_tiers) < 1:
            raise ValueError("至少需要一个 forward tier")
        names = [t.name for t in self.forward_tiers]
        if len(set(names)) != len(names):
            raise ValueError(f"forward tier 名字必须唯一，得到 {names}")
        if self.escalation_cost <= 0.0:
            raise ValueError(f"escalation_cost 必须 > 0，得到 {self.escalation_cost!r}")
        # 校验每个 seam 的 workload 处于非退化区（复用 Workload 的校验）。
        for t in self.forward_tiers:
            _ = self.workload(t)

    def workload(self, tier: ForwardTier) -> Workload:
        return Workload(q=tier.accuracy, u=self.backstop_error, delta=self.delta)

    def kappa(self, tier: ForwardTier) -> float:
        """该 seam 的架构成本比 ``κ_i = c_L_i / c_D``（式(2)）。"""
        return tier.local_cost / self.escalation_cost

    # ---- seam（两层级）分析 ----

    def seam_e_q(self, tier: ForwardTier, roc: ROC, n: int = 2000) -> float:
        """该 seam 在给定 ROC 下的 ``e_q``（命题 1）。"""
        return min_escalation_for_quality(self.workload(tier), roc, n)

    def seam_feasible(self, tier: ForwardTier, roc: ROC, n: int = 2000) -> bool:
        """该 seam 是否可行（命题 1：``κ_i < 1 - e_q``）。"""
        return feasible(self.kappa(tier), self.seam_e_q(tier, roc, n))

    def seam_thresholds(self, tier: ForwardTier) -> Tuple[float, float]:
        """该 seam 的两个阈值 ``(κ*_floor, κ*_ceil)``（推论 1/2）。"""
        w = self.workload(tier)
        return kappa_floor(w), kappa_ceil(w)

    # ---- 链（三层）分析 ----

    @dataclass(frozen=True)
    class SeamVerdict:
        tier: ForwardTier
        kappa: float
        e_q: float
        floor: float
        ceil: float
        feasible: bool

    def chain_feasibility(self, roc: ROC, n: int = 2000) -> List["TierTopology.SeamVerdict"]:
        """每个 seam 的判定列表；链整体可行 ⟺ 全部 `feasible`。"""
        verdicts: List["TierTopology.SeamVerdict"] = []
        for tier in self.forward_tiers:
            e_q = self.seam_e_q(tier, roc, n)
            floor, ceil = self.seam_thresholds(tier)
            verdicts.append(
                TierTopology.SeamVerdict(
                    tier=tier,
                    kappa=self.kappa(tier),
                    e_q=e_q,
                    floor=floor,
                    ceil=ceil,
                    feasible=feasible(self.kappa(tier), e_q),
                )
            )
        return verdicts

    def chain_feasible(self, roc: ROC, n: int = 2000) -> bool:
        return all(v.feasible for v in self.chain_feasibility(roc, n))

    # ---- 边界曲线 ----

    def chain_boundary(self, signal_qualities: Sequence[float], n: int = 2000):
        """给定一列判别强度 ``a``，返回链的可行上界曲线 ``κ*_chain(a) = min_i (1 - e_q_i(a))``。

        每个元素为 ``(a, κ*_chain, 绑定 seam 名)``：绑定 seam 是「最弱」的前向层
        （q 最低 → 可行区最小），即决定整条链能否跨过上限的那一层。
        """
        rows = []
        for a in signal_qualities:
            roc = signal_roc(a)
            best = None
            binding = None
            for tier in self.forward_tiers:
                e_q = self.seam_e_q(tier, roc, n)
                k_star = 1.0 - e_q  # 命题 1 反转：κ 能取到的最大值
                if best is None or k_star < best:
                    best = k_star
                    binding = tier.name
            rows.append((a, best, binding))
        return rows

    # ---- 阈值路由 ----

    @staticmethod
    def accepts(confidence: float, threshold: float) -> bool:
        """置信门控：``confidence >= threshold`` 则本层接受（本地解决），否则升级。"""
        return confidence >= threshold


def make_default_topology() -> TierTopology:
    """文档化的示例三层拓扑（数值为示例，非论文实测，见 README fidelity 边界）。

    后盾误差 ``u = 0.05``、容忍误差 ``δ = 0.02`` 沿用论文 §6.5 worked point；
    前向层准确率随层提高（q 0.60 → 0.70 → 0.80）、本地边际成本随层提高。取
    ``c_D = 1.0`` 使各 seam 的 κ 落在三段可行区的不同位置（local 无条件、edge 条件、
    regional 条件）。
    """
    return TierTopology(
        forward_tiers=(
            ForwardTier(name="local", accuracy=0.60, local_cost=0.05),
            ForwardTier(name="edge", accuracy=0.70, local_cost=0.20),
            ForwardTier(name="regional", accuracy=0.80, local_cost=0.55),
        ),
        backstop_error=0.05,
        escalation_cost=1.0,
        delta=0.02,
    )


__all__ = [
    "ForwardTier",
    "TierTopology",
    "make_default_topology",
    "FORWARD_TIER_NAMES",
    "BACKSTOP_NAME",
]