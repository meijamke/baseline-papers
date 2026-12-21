"""阶段一：IL 冷启动（论文 §5.1，Eq.4/5/6）。

步骤：
1. 对每个任务分别 rollout 设备/云策略，得到 τ_d(x)、τ_c(x)；
2. 选出设备-云回报差距超过 δ 的任务 X_diff = {x | R(τ_c(x)) - R(τ_d(x)) > δ}（Eq.4）；
3. 对每个 x ∈ X_diff，把云轨迹的状态 s^c_t 喂给设备策略得到动作 a^e_t，
   一致性标签 y_t = 1 - 𝕀[a^e_t = a^c_t]（Eq.5）：不一致（设备做不对而云做对）→ 路由云；
4. 用 D_IL 训练二分类器（BCE，Eq.6）。

离线合成环境用「动作正确性」代理「动作一致性」：云动作恒为正确动作，
设备动作正确 ⟺ 设备与云一致（y_t=0），设备动作错误 ⟺ 不一致（y_t=1）。
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .environment import SyntheticEnvironment, SyntheticTask
from .types import CLOUD, DEVICE, Observation


def select_x_diff(
    tasks: Sequence[SyntheticTask],
    env: SyntheticEnvironment,
    delta: float,
) -> Tuple[List[SyntheticTask], List[float]]:
    """Eq.4：选出设备-云回报差距 > δ 的任务，返回 (任务, 差距) 列表。"""
    kept: List[SyntheticTask] = []
    gaps: List[float] = []
    for task in tasks:
        rc = env.oracle_cloud_trajectory(task).return_
        rd = env.oracle_device_trajectory(task).return_
        gap = rc - rd
        if gap > delta:
            kept.append(task)
            gaps.append(gap)
    return kept, gaps


def consistency_label(env: SyntheticEnvironment, task: SyntheticTask, step_index: int) -> int:
    """Eq.5：y_t = 1 - 𝕀[设备动作 == 云动作]。返回 0（设备）/ 1（云）。"""
    a_device = env.device_action_correct(task, step_index)
    a_cloud = env.cloud_action_correct(task, step_index)
    return 1 - int(a_device == a_cloud)


def build_il_dataset(
    tasks: Sequence[SyntheticTask],
    env: SyntheticEnvironment,
    delta: float,
) -> List[Tuple[Observation, int]]:
    """Eq.5 构造 D_IL = {(s_t, y_t)}，只取 X_diff 任务所有步的状态与一致性标签。"""
    x_diff, _ = select_x_diff(tasks, env, delta)
    dataset: List[Tuple[Observation, int]] = []
    for task in x_diff:
        for t in range(task.horizon):
            dataset.append((env.observe(task, t), consistency_label(env, task, t)))
    return dataset


def bce_loss_grad(logit: float, y: int) -> Tuple[float, float]:
    """单个样本的 BCE 损失与对 logit 的梯度（未除 batch 大小）。"""
    p = 1.0 / (1.0 + np.exp(-np.clip(logit, -50.0, 50.0)))
    eps = 1e-12
    loss = -(y * np.log(p + eps) + (1 - y) * np.log(1.0 - p + eps))
    return float(loss), float(p - y)