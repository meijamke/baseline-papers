"""信号注入接口 + 默认 tier 信号 + 热惩罚模型 + 奖励函数。

论文奖励（`notes/2609.30270-HybridInfer.md` 逐字）：

    r = w_q·q − w_l·ℓ − w_c·c − w_t·p + b_local·1[a=on-device]

其中 q=质量(BERTScore-F1)、ℓ=延迟(ms)、c=成本(USD/query)、p=热惩罚、b_local=locality
bonus。论文**未逐字给出**的归一化/权重，本实现做成显式可注入参数（默认值见下），
并在 README §fidelity 如实标注。ℓ 与 c 默认按参考值缩放（`latency_ref_ms` /
`cost_ref_usd`），使四项在同一量级；这是文档化的选择，非论文原文数值。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .models import Tier, TierSignals
from .state import N_HEADROOM_BINS


class SignalsProvider(Protocol):
    """可注入的信号源：给定 tier 与复杂度箱，返回该 tier 的质量/延迟/成本。"""

    def signals(self, tier: Tier, complexity_bin: int) -> TierSignals:
        ...


class ThermalPenaltyModel(Protocol):
    """可注入的热惩罚模型：给定 tier 与热裕量档，返回热惩罚 p ∈ [0,1]。"""

    def penalty(self, tier: Tier, headroom_bin: int) -> float:
        ...


@dataclass(frozen=True)
class DefaultSignals:
    """默认 tier 信号：延迟/成本引论文实测，质量与 TTFT 是**文档化占位**（笔记未给
    逐 tier 值）。

    论文实测（`notes/2609.30270` §延迟/成本）：
    - cloud 总延迟 6303ms、edge 17991ms、on-device 28522ms；
    - cloud 成本 0.0053 USD/query，on-device / edge 为 0.0000。
    质量（BERTScore-F1）笔记未给出逐 tier 数值，本实现按「cloud ≥ edge ≥ on-device，
    复杂度越高差距越大」的占位值填充，仅用于结构复现。
    TTFT 笔记仅转述「总延迟(ms) + TTFT」两项、**未给逐 tier 数值、无法二次核实**，
    本实现 `ttft_ms` 默认 0.0 是文档化占位、**非论文数值**。
    """

    cloud_quality: tuple[float, float, float] = (0.94, 0.96, 0.98)
    edge_quality: tuple[float, float, float] = (0.86, 0.83, 0.79)
    on_device_quality: tuple[float, float, float] = (0.82, 0.70, 0.55)

    cloud_latency_ms: float = 6303.0
    edge_latency_ms: float = 17991.0
    on_device_latency_ms: float = 28522.0

    cloud_cost_usd: float = 0.0053
    edge_cost_usd: float = 0.0
    on_device_cost_usd: float = 0.0

    # TTFT：论文延迟口径「总延迟 + TTFT」的第二项；notes 未给数值 → 占位默认 0.0。
    cloud_ttft_ms: float = 0.0
    edge_ttft_ms: float = 0.0
    on_device_ttft_ms: float = 0.0

    def signals(self, tier: Tier, complexity_bin: int) -> TierSignals:
        if tier is Tier.CLOUD:
            return TierSignals(
                quality=self.cloud_quality[complexity_bin],
                latency_ms=self.cloud_latency_ms,
                cost_usd=self.cloud_cost_usd,
                ttft_ms=self.cloud_ttft_ms,
            )
        if tier is Tier.EDGE:
            return TierSignals(
                quality=self.edge_quality[complexity_bin],
                latency_ms=self.edge_latency_ms,
                cost_usd=self.edge_cost_usd,
                ttft_ms=self.edge_ttft_ms,
            )
        return TierSignals(
            quality=self.on_device_quality[complexity_bin],
            latency_ms=self.on_device_latency_ms,
            cost_usd=self.on_device_cost_usd,
            ttft_ms=self.on_device_ttft_ms,
        )


@dataclass(frozen=True)
class DefaultThermalPenalty:
    """默认热惩罚：on-device 在本机执行会产热，裕量越低惩罚越大；edge/cloud 卸载到远端，
    本机不产热 → 0。这是文档化解释，论文未逐字给出 p 的表达式。"""

    def penalty(self, tier: Tier, headroom_bin: int) -> float:
        if tier is Tier.ON_DEVICE:
            return (N_HEADROOM_BINS - 1 - headroom_bin) / (N_HEADROOM_BINS - 1)
        return 0.0


@dataclass(frozen=True)
class RewardConfig:
    """奖励权重与归一化参考值（论文未逐字给出，本实现文档化默认）。"""

    w_q: float = 1.0
    w_l: float = 0.3
    w_c: float = 0.3
    w_t: float = 0.4
    b_local: float = 0.25

    # ℓ、c 的归一化参考值（文档化选择，非论文原文）。
    latency_ref_ms: float = 30000.0
    cost_ref_usd: float = 0.0053  # = 论文 cloud 成本，用于把 c 拉到 0..1 量级


def compute_reward(
    signals: TierSignals,
    tier: Tier,
    headroom_bin: int,
    thermal: ThermalPenaltyModel,
    cfg: RewardConfig,
) -> float:
    """按论文奖励式 `r = w_q·q − w_l·ℓ − w_c·c − w_t·p + b_local·1[a=on-device]` 计算。

    ℓ 与 c 先按参考值缩放（`ℓ/latency_ref_ms`、`c/cost_ref_usd`），再乘权重；p 由
    注入的热惩罚模型给出；仅 on-device 获得 locality bonus。

    延迟项 ℓ 取**总延迟** `latency_ms`（论文延迟口径「总延迟 + TTFT」中的第一项）。
    TTFT（`ttft_ms`）作为第二项单独建模、随 `TierSignals` 在路由/报告链路传递，
    但**不并入奖励**：论文奖励式的 ℓ 未明言是否含 TTFT，本实现不替论文补权重或
    组合方式（不伪造数值），仅在信号层如实承载该项。
    """
    l_norm = signals.latency_ms / cfg.latency_ref_ms
    c_norm = signals.cost_usd / cfg.cost_ref_usd
    p = thermal.penalty(tier, headroom_bin)
    r = (
        cfg.w_q * signals.quality
        - cfg.w_l * l_norm
        - cfg.w_c * c_norm
        - cfg.w_t * p
    )
    if tier is Tier.ON_DEVICE:
        r += cfg.b_local
    return r


# 常用默认实例。
default_signals = DefaultSignals()
default_thermal = DefaultThermalPenalty()
default_reward = RewardConfig()
