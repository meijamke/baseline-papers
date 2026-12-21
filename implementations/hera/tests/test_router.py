"""HeraRouter「观测 + 候选端点 → 选中端点」验收接口测试。"""

from __future__ import annotations

import numpy as np
import pytest

from hera.types import CLOUD, DEVICE, Endpoint, Observation


def _endpoints():
    return [
        Endpoint("dev-a", "device", cost_per_call=0.0, latency_s=0.05),
        Endpoint("dev-b", "device", cost_per_call=0.0, latency_s=0.08),
        Endpoint("cloud-a", "cloud", cost_per_call=1.0, latency_s=0.5),
        Endpoint("cloud-b", "cloud", cost_per_call=0.6, latency_s=0.4),
    ]


def test_select_returns_endpoint_of_decided_tier(router):
    obs = Observation(features=np.array([0.2, 0.5, 0.0, 0.1]))
    chosen = router.select(obs, _endpoints())
    assert chosen.tier in ("device", "cloud")
    # 选中的 tier 必须与确定性决策一致
    assert chosen.decision == router.decide(obs)


def test_select_deterministic_tie_break(router):
    obs = Observation(features=np.array([0.9, 0.5, 1.0, 0.1]))  # 偏难 → 大概率云
    if router.decide(obs) == 1:
        # 云 tier 下 cost 更低者 cloud-b 优先
        chosen = router.select(obs, _endpoints())
        assert chosen.id == "cloud-b"


def test_rank_puts_decided_tier_first(router):
    obs = Observation(features=np.array([0.1, 0.5, 0.0, 0.1]))
    ranked = router.rank(obs, _endpoints())
    assert ranked[0].tier == ("cloud" if router.decide(obs) == 1 else "device")


def test_select_empty_endpoints_raises(router):
    with pytest.raises(ValueError):
        router.select(Observation(features=np.zeros(4)), [])


def test_select_missing_tier_raises(router):
    only_device = [Endpoint("dev", "device")]
    obs = Observation(features=np.array([0.95, 0.5, 1.0, 0.1]))
    if router.decide(obs) == 1:  # 决策为云但候选无云端点
        with pytest.raises(ValueError):
            router.select(obs, only_device)


def test_history_into_input(router):
    """带历史观测的输入可正常前向与决策。"""
    h0 = Observation(text="s0", features=np.array([0.1, 0.2, 0.0, 0.0]), step_index=0)
    obs = Observation(text="s1", features=np.array([0.8, 0.6, 1.0, 0.0]),
                      step_index=1, history=(h0,))
    assert router.decide(obs) in (DEVICE, CLOUD)