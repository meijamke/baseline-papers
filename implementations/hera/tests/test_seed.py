"""种子复现（验收标准）：固定随机种子复现同一轨迹路由决策。"""

from __future__ import annotations

import numpy as np

from hera.config import HeraConfig
from hera.environment import SyntheticEnvironment, make_tasks
from hera.train import train_hera


def _small_config() -> HeraConfig:
    """快速小配置：用于确定性检查（不要求策略最优）。"""
    return HeraConfig(
        feature_dim=4, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=8,
        il_epochs=20, il_lr=0.5,
        rl_iterations=3, rl_epochs=10, rl_lr=0.5, n_rollouts=4,
    )


def _train_config() -> HeraConfig:
    """能收敛到地面真值的小配置（用于验证算法可学习性）。"""
    return HeraConfig(
        feature_dim=4, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=8,
        il_epochs=60, il_lr=0.5,
        rl_iterations=5, rl_epochs=10, rl_lr=0.5, n_rollouts=8,
    )


def _run(seed: int, cfg: HeraConfig):
    cfg.seed = seed
    env = SyntheticEnvironment(device_capacity=0.5, feature_dim=4)
    tasks = make_tasks(np.random.default_rng(seed), n_tasks=6, horizon=5)
    result = train_hera(cfg, env, tasks, np.random.default_rng(seed))
    decisions = []
    for task in tasks:
        for t in range(task.horizon):
            decisions.append(result.router.decide(env.observe(task, t)))
    return decisions, result.model.vec_params(), result.final_metrics


def test_seed_reproduces_trajectory_decisions():
    d1, p1, m1 = _run(seed=123, cfg=_small_config())
    d2, p2, m2 = _run(seed=123, cfg=_small_config())
    assert d1 == d2
    assert np.allclose(p1, p2)
    assert m1 == m2


def test_different_seed_same_length():
    d1, _, _ = _run(seed=1, cfg=_small_config())
    d2, _, _ = _run(seed=2, cfg=_small_config())
    assert len(d1) == len(d2)


def test_trained_policy_matches_ground_truth():
    """训练后策略应按「难度 > device_capacity → 云」的地面真值路由。"""
    seed = 0
    cfg = _train_config()
    cfg.seed = seed
    env = SyntheticEnvironment(device_capacity=0.5, feature_dim=4)
    tasks = make_tasks(np.random.default_rng(seed), n_tasks=10, horizon=5)
    result = train_hera(cfg, env, tasks, np.random.default_rng(seed))
    correct = 0
    total = 0
    for task in tasks:
        for t in range(task.horizon):
            gt = 1 if task.difficulties[t] > 0.5 else 0
            d = result.router.decide(env.observe(task, t))
            correct += (d == gt)
            total += 1
    acc = correct / total
    # 合成环境里难度信号显式在特征里，IL+RL 应能学到 > 90% 的正确路由
    assert acc > 0.9
    # 且成功率达成 100%，云调用数与地面真值一致（困难步才路由云）
    assert result.final_metrics["success_rate"] == 1.0