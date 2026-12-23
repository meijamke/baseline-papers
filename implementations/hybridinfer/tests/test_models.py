"""契约单测：tier、动作下标映射、数据类形状。"""

from hybridinfer import (
    N_ACTIONS,
    TIER_ORDER,
    Observation,
    QLearningParams,
    Tier,
    TierSignals,
    Transition,
    tier_from_index,
    tier_index,
)


def test_three_tiers():
    assert TIER_ORDER == (Tier.ON_DEVICE, Tier.EDGE, Tier.CLOUD)
    assert N_ACTIONS == 3
    assert [t.value for t in TIER_ORDER] == ["on-device", "edge", "cloud"]


def test_tier_index_roundtrip():
    for i, t in enumerate(TIER_ORDER):
        assert tier_index(t) == i
        assert tier_from_index(i) is t


def test_tier_index_on_device_is_zero():
    # locality bonus 只作用于 on-device，动作下标必须固定为 0。
    assert tier_index(Tier.ON_DEVICE) == 0


def test_observation_fields():
    obs = Observation(word_count=12, multi_step=False, thermal_headroom=4)
    assert (obs.word_count, obs.multi_step, obs.thermal_headroom) == (12, False, 4)


def test_tier_signals_fields():
    s = TierSignals(quality=0.8, latency_ms=28522.0, cost_usd=0.0, ttft_ms=1200.0)
    assert (s.quality, s.latency_ms, s.cost_usd, s.ttft_ms) == (0.8, 28522.0, 0.0, 1200.0)


def test_tier_signals_ttft_defaults_to_placeholder():
    # H17：TTFT 字段单独建模；默认 0.0 是文档化占位（notes 未给数值，非论文数值）。
    s = TierSignals(quality=0.8, latency_ms=28522.0, cost_usd=0.0)
    assert s.ttft_ms == 0.0


def test_transition_fields():
    tr = Transition(state=0, action=1, reward=0.5, next_state=3)
    assert (tr.state, tr.action, tr.reward, tr.next_state) == (0, 1, 0.5, 3)


def test_qlearning_params_defaults():
    p = QLearningParams()
    assert p.alpha > 0 and p.gamma >= 0 and p.n_sweeps > 0