"""数据结构：端点、观测、日志集、轨迹与决策常量。

决策空间是二值的：
    d=0 表示路由到设备小模型（``DEVICE``），d=1 表示路由到云端大模型（``CLOUD``）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

DEVICE = 0
CLOUD = 1


@dataclass(frozen=True)
class Endpoint:
    """一个可路由端点。

    ``tier`` 决定它的设备/云归类：``"device"`` 或 ``"cloud"``。
    ``cost_per_call`` 与 ``latency_s`` 是评测口径（货币成本 / 端到端延迟），
    均**只被报告、不进入路由优化目标**（忠实于论文：成本=云费用，延迟仅报告不进目标）。
    """

    id: str
    tier: str
    cost_per_call: float = 0.0
    latency_s: float = 0.0

    @property
    def decision(self) -> int:
        if self.tier == "cloud":
            return CLOUD
        if self.tier == "device":
            return DEVICE
        raise ValueError(f"未知 tier: {self.tier!r}（只接受 'device' 或 'cloud'）")


@dataclass
class Observation:
    """一步的观测（Decision/状态输入信号）。

    ``features`` 是可选注入的数值信号；离线无真机 hidden states 时，
    默认编码器直接用 ``features``（缺省时用 ``text`` 的确定性哈希特征）。
    ``history`` 是该步之前的观测序列（轨迹历史进 router 输入）。
    """

    text: str = ""
    features: Optional[np.ndarray] = None
    step_index: int = 0
    task_id: str = ""
    history: Tuple["Observation", ...] = ()


@dataclass
class StepRecord:
    """轨迹中一步的记录（用于 Eq.8/9 的决策条件平均）。"""

    obs: Observation
    decision: int                # 该步实际路由决策 d ∈ {0,1}
    reward: float = 0.0          # 即时奖励（Hera 用 outcome-level 回报，中间步常为 0）
    remaining_cloud: float = 0.0  # C_{i,t}：含当前步的未来云调用次数（Eq.9）


@dataclass
class Trajectory:
    """一条 rollout 轨迹 τ_i = {(s, â, r), ...}。"""

    task_id: str
    steps: List[StepRecord] = field(default_factory=list)
    return_: float = 0.0         # R(τ_i)：outcome-level 任务回报（0/1）

    def __len__(self) -> int:  # pragma: no cover - convenience
        return len(self.steps)