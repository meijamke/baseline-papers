"""合成长程 agent 环境（离线合成数据，可注入）。

离线拿不到 ALFWorld/WebShop/AppWorld 真机轨迹，故用确定性合成环境：
每个任务是一条固定难度序列，每步难度 d_t ∈ [0,1]；设备小模型只能正确完成
简单步（d_t ≤ device_capacity），云端大模型始终正确。任务成功
R(τ) = 所有步动作都正确（outcome-level 0/1，忠实于论文），云成本 = 云路由步数。
难度序列是外生的（状态转移不依赖路由决策）——这是相对真实 agent 环境的简化，
README 的 fidelity 边界一节记录。

注意：本合成环境在「观测特征」里显式放入了难度信号（feature[0]）与
「是否需要云」的因果信号（feature[2]），仅用于离线演示算法可学习性；
真实部署时这些信号需由可注入的 :class:`~hera.encode.StateEncoder` 从真实状态获得。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from .types import CLOUD, DEVICE, Observation, StepRecord, Trajectory


@dataclass(frozen=True)
class SyntheticTask:
    """一条合成任务：固定难度序列。"""

    task_id: str
    difficulties: Tuple[float, ...]

    @property
    def horizon(self) -> int:
        return len(self.difficulties)


class SyntheticEnvironment:
    """确定性合成环境，提供设备/云 oracle 轨迹与按决策执行的轨迹。"""

    def __init__(self, device_capacity: float = 0.5, feature_dim: int = 4):
        if not (0.0 <= device_capacity <= 1.0):
            raise ValueError("device_capacity 必须在 [0,1]")
        self.device_capacity = device_capacity
        self.feature_dim = feature_dim

    # ---- 观测 ----
    def _features(self, task: SyntheticTask, step_index: int) -> np.ndarray:
        d = task.difficulties[step_index]
        f = np.zeros(self.feature_dim, dtype=np.float64)
        f[0] = d
        f[1] = (step_index + 1) / max(1, task.horizon)          # 进度
        f[2] = 1.0 if d > self.device_capacity else 0.0          # 是否"需要云"（合成环境已知）
        return f

    def observe(self, task: SyntheticTask, step_index: int) -> Observation:
        return Observation(
            text=f"task={task.task_id} step={step_index}",
            features=self._features(task, step_index),
            step_index=step_index,
            task_id=task.task_id,
            history=tuple(),
        )

    # ---- 动作正确性 ----
    def device_action_correct(self, task: SyntheticTask, step_index: int) -> bool:
        return task.difficulties[step_index] <= self.device_capacity

    def cloud_action_correct(self, task: SyntheticTask, step_index: int) -> bool:  # noqa: ARG002
        return True

    def action_correct(self, task: SyntheticTask, step_index: int, decision: int) -> bool:
        if decision == CLOUD:
            return self.cloud_action_correct(task, step_index)
        return self.device_action_correct(task, step_index)

    # ---- 轨迹执行 ----
    def run_trajectory(self, task: SyntheticTask, decisions: Sequence[int]) -> Trajectory:
        """给定每步决策，执行并返回轨迹（含 outcome-level 回报与每步 C_{i,t}）。"""
        horizon = task.horizon
        if len(decisions) != horizon:
            raise ValueError(f"决策数 {len(decisions)} != horizon {horizon}")
        corrects = [self.action_correct(task, t, int(decisions[t])) for t in range(horizon)]
        success = float(all(corrects))
        steps: List[StepRecord] = []
        for t in range(horizon):
            remaining_cloud = float(sum(1 for tt in range(t, horizon) if int(decisions[tt]) == CLOUD))
            steps.append(StepRecord(
                obs=self.observe(task, t),
                decision=int(decisions[t]),
                reward=0.0,
                remaining_cloud=remaining_cloud,
            ))
        return Trajectory(task_id=task.task_id, steps=steps, return_=success)

    def oracle_device_trajectory(self, task: SyntheticTask) -> Trajectory:
        return self.run_trajectory(task, [DEVICE] * task.horizon)

    def oracle_cloud_trajectory(self, task: SyntheticTask) -> Trajectory:
        return self.run_trajectory(task, [CLOUD] * task.horizon)


def make_tasks(rng: np.random.Generator, n_tasks: int, horizon: int,
               easy_ratio: float = 0.5, capacity: float = 0.5) -> List[SyntheticTask]:
    """生成一批确定性任务，保证每步难度均分在 [0,1]（含易/难混合，可选出 X_diff）。"""
    tasks: List[SyntheticTask] = []
    for i in range(n_tasks):
        diffs = tuple(float(v) for v in rng.uniform(0.0, 1.0, size=horizon))
        tasks.append(SyntheticTask(task_id=f"t{i}", difficulties=diffs))
    return tasks