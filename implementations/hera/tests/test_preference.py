"""ε 偏好标签（Eq.10）与 R̂/Ĉ 估计（Eq.8/9）的单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from hera.rl import (
    StateGroup,
    derive_labels,
    group_states,
    preference_label,
    state_key,
)
from hera.types import CLOUD, DEVICE, Observation, StepRecord, Trajectory


def test_preference_return_wins_cloud():
    assert preference_label(r_cloud=0.9, r_device=0.5, c_cloud=5.0, c_device=1.0,
                            epsilon=0.05) == CLOUD


def test_preference_return_wins_device():
    assert preference_label(r_cloud=0.2, r_device=0.8, c_cloud=1.0, c_device=3.0,
                            epsilon=0.05) == DEVICE


def test_preference_tie_breaks_by_lower_cloud():
    # 回报差在 ε 内（平局），选未来云调用更少者
    assert preference_label(0.5, 0.49, 5.0, 2.0, epsilon=0.05) == DEVICE
    assert preference_label(0.5, 0.49, 2.0, 5.0, epsilon=0.05) == CLOUD


def test_preference_epsilon_controls_tradeoff():
    # 回报差 0.2：小 ε 选高回报（云），大 ε 视为平局 → 选省云（设备）
    assert preference_label(0.7, 0.5, 5.0, 1.0, epsilon=0.05) == CLOUD
    assert preference_label(0.7, 0.5, 5.0, 1.0, epsilon=0.3) == DEVICE


def test_preference_exact_tie_defaults_device():
    assert preference_label(0.5, 0.5, 3.0, 3.0, epsilon=0.05) == DEVICE


def test_preference_negative_epsilon_raises():
    with pytest.raises(ValueError):
        preference_label(0.5, 0.5, 1.0, 1.0, epsilon=-0.1)


def _make_traj(decisions, returns, clouds):
    steps = []
    for t, d in enumerate(decisions):
        obs = Observation(text=f"step {t}", features=np.array([t / 10.0]), step_index=t)
        steps.append(StepRecord(obs=obs, decision=d, remaining_cloud=clouds[t]))
    return Trajectory(task_id="x", steps=steps, return_=returns)


def test_estimate_rc_conditional_average():
    g = StateGroup({
        CLOUD: [(1.0, 3.0), (1.0, 2.0)],
        DEVICE: [(0.0, 1.0), (0.0, 1.0), (1.0, 0.0)],
    })
    est = g.estimate()
    r1, c1, n1 = est[CLOUD]
    r0, c0, n0 = est[DEVICE]
    assert r1 == pytest.approx(1.0)
    assert c1 == pytest.approx(2.5)
    assert n1 == 2
    assert r0 == pytest.approx(1.0 / 3.0)
    assert c0 == pytest.approx(2.0 / 3.0)
    assert n0 == 3


def test_estimate_missing_decision_defaults_zero():
    g = StateGroup({DEVICE: [(0.5, 2.0)]})
    est = g.estimate()
    assert est[CLOUD] == (0.0, 0.0, 0)


def test_group_states_and_derive_labels():
    # 两条轨迹：每个状态都同时出现 cloud 与 device 决策 → 都能派生标签
    trajs = [
        _make_traj([CLOUD, CLOUD], 1.0, [2.0, 1.0]),
        _make_traj([DEVICE, DEVICE], 0.0, [0.0, 0.0]),
    ]
    groups = group_states(trajs)
    assert len(groups) == 2  # 两个不同 step_index
    for grp in groups.values():
        assert grp.estimate()[CLOUD][2] + grp.estimate()[DEVICE][2] == 2
    labels = derive_labels(groups, epsilon=0.05)
    assert len(labels) == 2
    assert set(labels.values()) <= {CLOUD, DEVICE}


def test_derive_labels_skips_missing_decision():
    # 某状态下某决策 0 次访问 → 不派生标签（避免 0.0 填充偏差）
    trajs = [_make_traj([CLOUD], 1.0, [1.0])]
    groups = group_states(trajs)
    assert derive_labels(groups, epsilon=0.05) == {}


def test_state_key_rounds_features():
    obs = Observation(features=np.array([0.123456, 0.987654]))
    assert state_key(StepRecord(obs=obs, decision=DEVICE)) == (0.1235, 0.9877)