"""cost-aware RL（Eq.7/11）的 rollout 与训练冒烟测试。"""

from __future__ import annotations

import numpy as np

from hera.rl import build_rl_dataset, rollout_decisions, rollout_trajectories
from hera.types import CLOUD, DEVICE


def test_rollout_decisions_length_and_range(env, tasks, router, rng):
    task = tasks[0]
    decisions = rollout_decisions(env, task, router, temperature=1.3, rng=rng)
    assert len(decisions) == task.horizon
    assert all(d in (DEVICE, CLOUD) for d in decisions)


def test_rollout_trajectories_record_cost(env, tasks, router, rng):
    task = tasks[0]
    trajs = rollout_trajectories(env, task, router, n_rollouts=5, temperature=2.0, rng=rng)
    assert len(trajs) == 5
    for tau in trajs:
        # C_{i,t} 与逐步决策一致：remaining_cloud 应等于从该步起的云决策数
        for t, step in enumerate(tau.steps):
            expected = sum(1 for s in tau.steps[t:] if s.decision == CLOUD)
            assert step.remaining_cloud == expected


def test_build_rl_dataset_returns_labels(env, tasks, router, rng):
    task = tasks[0]
    trajs = rollout_trajectories(env, task, router, n_rollouts=6, temperature=2.0, rng=rng)
    ds = build_rl_dataset(trajs, epsilon=0.05)
    assert len(ds) >= 1
    assert all(y in (DEVICE, CLOUD) for _, y in ds)


def test_temperature_sampling_deterministic_given_rng(env, tasks, router):
    """同一 RNG 状态 → 同一决策序列（探索采样可复现）。"""
    task = tasks[0]
    d1 = rollout_decisions(env, task, router, temperature=1.3, rng=np.random.default_rng(7))
    d2 = rollout_decisions(env, task, router, temperature=1.3, rng=np.random.default_rng(7))
    assert d1 == d2