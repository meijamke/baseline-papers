"""路由单测：argmax 指派、可注入信号、批量路由、策略形状。"""

from hybridinfer import (
    HybridInferRouter,
    Observation,
    Tier,
    TierSignals,
    zero_q,
)


def _router_with_q() -> HybridInferRouter:
    q = zero_q()
    q[0] = [10.0, 5.0, 1.0]  # 状态 0 明显偏爱 on-device
    q[14] = [1.0, 3.0, 7.0]  # 状态 14 明显偏爱 cloud
    return HybridInferRouter(q)


def test_route_picks_argmax_tier():
    router = _router_with_q()
    # 简单(12 词) + 热裕量 0 → 状态 0
    d = router.route(Observation(word_count=12, multi_step=False, thermal_headroom=0))
    assert d.state == 0
    assert d.tier is Tier.ON_DEVICE


def test_route_complex_goes_to_cloud_state():
    router = _router_with_q()
    # 复杂多步(60+20=80 ≥ 70 → 箱 2) + 热裕量 4 → 状态 14
    d = router.route(Observation(word_count=60, multi_step=True, thermal_headroom=4))
    assert d.state == 14
    assert d.tier is Tier.CLOUD


def test_route_returns_signals_and_q():
    router = _router_with_q()
    d = router.route(Observation(word_count=12, multi_step=False, thermal_headroom=0))
    assert isinstance(d.signals, TierSignals)
    assert d.q_values == (10.0, 5.0, 1.0)


def test_state_mapping_from_observation():
    router = _router_with_q()
    # word_count + 20*multi = 45 无多步 → [30,70) 中等箱 1；热裕量 3 → state=3*3+1=10
    d = router.route(Observation(word_count=45, multi_step=False, thermal_headroom=3))
    assert d.state == 3 * 3 + 1


def test_route_batch():
    router = _router_with_q()
    obs = [
        Observation(word_count=12, multi_step=False, thermal_headroom=0),
        Observation(word_count=60, multi_step=True, thermal_headroom=4),
    ]
    ds = router.route_batch(obs)
    assert [d.tier for d in ds] == [Tier.ON_DEVICE, Tier.CLOUD]


def test_policy_length_and_types():
    router = _router_with_q()
    policy = router.policy()
    assert len(policy) == 15
    assert all(isinstance(t, Tier) for t in policy)


def test_injectable_signals_used():
    class FixedSignals:
        def signals(self, tier, complexity_bin):
            return TierSignals(quality=0.5, latency_ms=1000.0, cost_usd=0.0)

    router = _router_with_q()
    router.signals = FixedSignals()
    d = router.route(Observation(word_count=12, multi_step=False, thermal_headroom=0))
    assert d.signals.quality == 0.5
    assert d.signals.latency_ms == 1000.0