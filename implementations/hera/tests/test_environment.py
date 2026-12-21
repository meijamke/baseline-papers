"""合成环境（oracle 轨迹 / 成功语义 / 成本计数）测试。"""

from __future__ import annotations

import numpy as np
import pytest

from hera.environment import SyntheticEnvironment, SyntheticTask
from hera.types import CLOUD, DEVICE


def test_cloud_always_succeeds(env):
    task = SyntheticTask("x", (0.9, 0.9))
    tau = env.oracle_cloud_trajectory(task)
    assert tau.return_ == 1.0


def test_device_fails_on_hard_step(env):
    task = SyntheticTask("x", (0.9, 0.9))
    tau = env.oracle_device_trajectory(task)
    assert tau.return_ == 0.0


def test_device_succeeds_on_easy(env):
    task = SyntheticTask("x", (0.2, 0.3))
    tau = env.oracle_device_trajectory(task)
    assert tau.return_ == 1.0


def test_remaining_cloud_accounting(env):
    task = SyntheticTask("x", (0.2, 0.9, 0.9))
    tau = env.run_trajectory(task, [DEVICE, CLOUD, CLOUD])
    assert tau.steps[0].remaining_cloud == 2
    assert tau.steps[1].remaining_cloud == 2
    assert tau.steps[2].remaining_cloud == 1


def test_run_trajectory_length_mismatch_raises(env):
    task = SyntheticTask("x", (0.2, 0.9))
    try:
        env.run_trajectory(task, [DEVICE])
        assert False, "应抛 ValueError"
    except ValueError:
        pass


def test_features_carry_difficulty_and_need_cloud(env):
    task = SyntheticTask("x", (0.8, 0.2))
    f_hard = env.observe(task, 0).features
    f_easy = env.observe(task, 1).features
    assert f_hard[0] == pytest.approx(0.8)
    assert f_hard[2] == 1.0  # 需要云
    assert f_easy[0] == pytest.approx(0.2)
    assert f_easy[2] == 0.0  # 不需要云