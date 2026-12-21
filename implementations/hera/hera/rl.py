"""阶段二：cost-aware RL + state grouping（论文 §5.2，Eq.7-11）。

流程（每轮）：对每个任务用温度缩放 Bernoulli（Eq.7）rollout N 条轨迹 →
按「同一状态」分组 → 用决策条件平均估计 R̂(d;s) 与 Ĉ(d;s)（Eq.8/9）→
生成 ε 偏好标签 y(s)（Eq.10）→ 用 BCE + β||φ-φ_IL||² 更新（Eq.11）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .encode import StateEncoder
from .environment import SyntheticEnvironment, SyntheticTask
from .model import HeraModel
from .router import HeraRouter
from .types import CLOUD, DEVICE, Observation, Trajectory


# ---------------------------------------------------------------------------
# rollout（Eq.7）
# ---------------------------------------------------------------------------
def rollout_decisions(
    env: SyntheticEnvironment,
    task: SyntheticTask,
    router: HeraRouter,
    temperature: float,
    rng: np.random.Generator,
) -> List[int]:
    """逐步温度缩放 Bernoulli 采样决策（Eq.7），返回每步决策列表。

    合成环境的状态是马尔可夫的（难度序列外生），故每步只用当前观测采样；
    ``Observation.history`` 仍作为可注入输入保留给真实部署（见 README）。
    """
    decisions: List[int] = []
    for t in range(task.horizon):
        obs = env.observe(task, t)
        decisions.append(router.sample(obs, temperature, rng))
    return decisions


def rollout_trajectories(
    env: SyntheticEnvironment,
    task: SyntheticTask,
    router: HeraRouter,
    n_rollouts: int,
    temperature: float,
    rng: np.random.Generator,
) -> List[Trajectory]:
    """对单个任务从同一初始状态 rollout N 条轨迹（含各自采样决策）。"""
    return [
        env.run_trajectory(task, rollout_decisions(env, task, router, temperature, rng))
        for _ in range(n_rollouts)
    ]


# ---------------------------------------------------------------------------
# state grouping + Eq.8/9 估计
# ---------------------------------------------------------------------------
def state_key(step) -> tuple:
    """同一任务内「同一状态」的恒等判据：用观测特征分桶后的元组做键。"""
    f = np.asarray(step.obs.features, dtype=np.float64)
    return tuple(np.round(f, 4).tolist())


@dataclass
class StateGroup:
    """一个分组状态的所有访问：决策 - (return, remaining_cloud) 成对样本。"""

    visits_by_decision: Dict[int, List[Tuple[float, float]]]

    def estimate(self) -> Dict[int, Tuple[float, float, int]]:
        """Eq.8/9 的决策条件平均。

        返回 {d: (R̂(d;s), Ĉ(d;s), count)}。缺失决策（0 次访问）记 R̂=0、Ĉ=0、count=0。
        """
        out = {}
        for d in (DEVICE, CLOUD):
            visits = self.visits_by_decision.get(d, [])
            if not visits:
                out[d] = (0.0, 0.0, 0)
                continue
            returns = [r for r, _ in visits]
            clouds = [c for _, c in visits]
            out[d] = (float(np.mean(returns)), float(np.mean(clouds)), len(visits))
        return out


def group_states(trajectories: Sequence[Trajectory]) -> Dict[tuple, StateGroup]:
    """把 N 条 rollout 里「相同状态」的访问合并（Eq.9 前的分组）。"""
    groups: Dict[tuple, StateGroup] = {}
    for tau in trajectories:
        for step in tau.steps:
            key = state_key(step)
            grp = groups.setdefault(key, StateGroup({}))
            grp.visits_by_decision.setdefault(step.decision, []).append(
                (tau.return_, step.remaining_cloud)
            )
    return groups


# ---------------------------------------------------------------------------
# Eq.10 偏好标签（纯函数，验收单测核心）
# ---------------------------------------------------------------------------
def preference_label(
    r_cloud: float,
    r_device: float,
    c_cloud: float,
    c_device: float,
    epsilon: float,
) -> int:
    """Eq.10：回报更高者胜；|差| ≤ ε 视为平局，选期望未来云调用更少者。

    返回偏好决策 d ∈ {0(device), 1(cloud)}（即 y(s) 本身）。
    三者全平局（回报差在 ε 内且成本相等）论文未定义，此处保守选设备以省云。
    """
    if epsilon < 0:
        raise ValueError("epsilon 必须 >= 0")
    if r_cloud - r_device > epsilon:
        return CLOUD
    if r_device - r_cloud > epsilon:
        return DEVICE
    if c_cloud < c_device:
        return CLOUD
    if c_device < c_cloud:
        return DEVICE
    return DEVICE  # 完全平局：保守省云


def derive_labels(groups: Dict[tuple, StateGroup], epsilon: float) -> Dict[tuple, int]:
    """对每个分组状态按 Eq.10 派生偏好标签 y(s)。

    只对「设备与云决策都有至少一次访问」的状态派生标签：Eq.8/9 需要两个
    决策条件平均，缺失任一决策时无法形成偏好（不做 0.0 填充，以免引入
    「缺数据即视为零回报」的系统性偏差）。
    """
    labels: Dict[tuple, int] = {}
    for key, grp in groups.items():
        est = grp.estimate()
        r1, c1, n1 = est[CLOUD]
        r0, c0, n0 = est[DEVICE]
        if n1 == 0 or n0 == 0:
            continue
        labels[key] = preference_label(r1, r0, c1, c0, epsilon)
    return labels


def build_rl_dataset(
    trajectories: Sequence[Trajectory],
    epsilon: float,
) -> List[Tuple[Observation, int]]:
    """构造 D_RL = {(s, y(s))}（Eq.11 前）。一个分组状态取一份代表观测。"""
    groups = group_states(trajectories)
    labels = derive_labels(groups, epsilon)
    reps: Dict[tuple, Observation] = {}
    for tau in trajectories:
        for step in tau.steps:
            key = state_key(step)
            reps.setdefault(key, step.obs)
    return [(reps[key], labels[key]) for key in labels]