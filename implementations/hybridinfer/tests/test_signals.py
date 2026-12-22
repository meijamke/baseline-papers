"""信号与奖励单测：公式逐项核对、热惩罚、locality bonus、默认信号取值。"""

import pytest

from hybridinfer import (
    DefaultSignals,
    DefaultThermalPenalty,
    RewardConfig,
    Tier,
    TierSignals,
    compute_reward,
    default_reward,
    default_thermal,
)


def _cfg(**kw) -> RewardConfig:
    return RewardConfig(**kw)


def test_reward_formula_exact():
    # 用整数值权重/信号手算核对：q=0.5, l=2400(→0.1), c=0(→0), p=0.25
    sig = TierSignals(quality=0.5, latency_ms=3000.0, cost_usd=0.0)
    cfg = _cfg(w_q=2.0, w_l=1.0, w_c=10.0, w_t=4.0, b_local=0.0,
               latency_ref_ms=30000.0, cost_ref_usd=0.0053)

    class FixedThermal:
        def penalty(self, tier, headroom_bin):
            return 0.25

    r = compute_reward(sig, Tier.EDGE, 0, FixedThermal(), cfg)
    # 2*0.5 - 1*(3000/30000) - 10*(0/0.0053) - 4*0.25 = 1 - 0.1 - 0 - 1 = -0.1
    assert r == pytest.approx(-0.1)


def test_reward_cost_term():
    sig = TierSignals(quality=1.0, latency_ms=0.0, cost_usd=0.0053)
    cfg = _cfg(w_q=0.0, w_l=0.0, w_c=1.0, w_t=0.0, b_local=0.0)
    # cost_ref=0.0053 → c_norm=1.0，w_c=1 → −1.0
    assert compute_reward(sig, Tier.CLOUD, 4, default_thermal, cfg) == pytest.approx(-1.0)


def test_reward_locality_bonus_only_on_device():
    sig = TierSignals(quality=0.0, latency_ms=0.0, cost_usd=0.0)
    cfg = _cfg(w_q=0.0, w_l=0.0, w_c=0.0, w_t=0.0, b_local=0.25)
    for tier in (Tier.EDGE, Tier.CLOUD):
        assert compute_reward(sig, tier, 4, default_thermal, cfg) == pytest.approx(0.0)
    assert compute_reward(sig, Tier.ON_DEVICE, 4, default_thermal, cfg) == pytest.approx(0.25)


def test_thermal_penalty_on_device_only():
    th = DefaultThermalPenalty()
    # on-device：裕量 0 → 1.0，裕量 4 → 0.0，单调递减
    assert th.penalty(Tier.ON_DEVICE, 0) == pytest.approx(1.0)
    assert th.penalty(Tier.ON_DEVICE, 4) == pytest.approx(0.0)
    assert th.penalty(Tier.ON_DEVICE, 2) == pytest.approx(0.5)
    for tier in (Tier.EDGE, Tier.CLOUD):
        for h in range(5):
            assert th.penalty(tier, h) == 0.0


def test_default_signals_match_paper_latency_cost():
    ds = DefaultSignals()
    assert ds.signals(Tier.CLOUD, 0).latency_ms == 6303.0
    assert ds.signals(Tier.EDGE, 0).latency_ms == 17991.0
    assert ds.signals(Tier.ON_DEVICE, 0).latency_ms == 28522.0
    assert ds.signals(Tier.CLOUD, 0).cost_usd == pytest.approx(0.0053)
    assert ds.signals(Tier.EDGE, 0).cost_usd == 0.0
    assert ds.signals(Tier.ON_DEVICE, 0).cost_usd == 0.0


def test_default_signals_quality_in_01_and_monotone():
    ds = DefaultSignals()
    for tier in (Tier.CLOUD, Tier.EDGE, Tier.ON_DEVICE):
        qs = [ds.signals(tier, c).quality for c in range(3)]
        assert all(0.0 <= q <= 1.0 for q in qs)
    # 同复杂度下 cloud ≥ edge ≥ on-device
    for c in range(3):
        assert ds.signals(Tier.CLOUD, c).quality >= ds.signals(Tier.EDGE, c).quality
        assert ds.signals(Tier.EDGE, c).quality >= ds.signals(Tier.ON_DEVICE, c).quality


def test_default_reward_config_documented():
    assert default_reward.w_q == 1.0 and default_reward.b_local > 0.0
    assert default_reward.latency_ref_ms > 0 and default_reward.cost_ref_usd > 0