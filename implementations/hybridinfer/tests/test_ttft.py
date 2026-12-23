"""H17 回归测试：TTFT 单独建模（论文延迟口径「总延迟 + TTFT」两项）。

论文 `notes/2609.30270-HybridInfer.md:7` 转述延迟为「每查询总延迟(ms) + TTFT」，
但**未给 TTFT 数值、无法二次核实**。本组回归只验证：TTFT 作为独立字段存在、
默认值为文档化占位（非论文数值）、可注入、随路由决策传递、且不并入奖励（不替论文
伪造权重/组合方式）。
"""

import pytest

from hybridinfer import (
    DefaultSignals,
    HybridInferRouter,
    Observation,
    Tier,
    TierSignals,
    compute_reward,
    default_thermal,
    zero_q,
)
from hybridinfer.signals import RewardConfig


def test_tier_signals_models_ttft_field():
    s = TierSignals(quality=0.9, latency_ms=6303.0, cost_usd=0.0053, ttft_ms=500.0)
    assert s.ttft_ms == 500.0


def test_default_signals_ttft_is_documented_placeholder():
    # notes 未给 TTFT 数值 → 默认占位 0.0，且明确不冒充论文数值。
    ds = DefaultSignals()
    for tier in (Tier.CLOUD, Tier.EDGE, Tier.ON_DEVICE):
        sig = ds.signals(tier, 0)
        assert sig.ttft_ms == 0.0
        # 总延迟仍引论文实测数值，TTFT 与之分离。
        assert sig.latency_ms > 0.0


def test_ttft_injectable_and_carried_through_routing():
    class FixedSignals:
        def signals(self, tier, complexity_bin):
            return TierSignals(
                quality=0.5, latency_ms=1000.0, cost_usd=0.0, ttft_ms=250.0
            )

    q = zero_q()
    q[0][0] = 10.0  # 状态 0 偏爱 on-device
    router = HybridInferRouter(q, signals=FixedSignals())
    d = router.route(Observation(word_count=12, multi_step=False, thermal_headroom=0))
    assert d.signals.ttft_ms == 250.0  # TTFT 随 RoutingDecision.signals 传递


def test_reward_uses_total_latency_not_ttft():
    # 论文奖励式 ℓ 未明言是否含 TTFT；本实现 ℓ=总延迟，TTFT 不并入奖励。
    cfg = RewardConfig(w_q=0.0, w_l=1.0, w_c=0.0, w_t=0.0, b_local=0.0)
    sig = TierSignals(quality=0.0, latency_ms=3000.0, cost_usd=0.0, ttft_ms=9000.0)
    r = compute_reward(sig, Tier.EDGE, 4, default_thermal, cfg)
    # 只由 latency_ms=3000/30000 决定 → −0.1；ttft_ms 不参与。
    assert r == pytest.approx(-0.1)
