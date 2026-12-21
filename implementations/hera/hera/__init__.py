"""Hera（arXiv 2605.24598）：step 级设备-云路由参考实现（离线、纯 Python + numpy）。

两阶段算法复现：
    1) IL 冷启动（§5.1，Eq.4-6）
    2) cost-aware RL + state grouping（§5.2，Eq.7-11）
"""

from .config import HeraConfig
from .environment import SyntheticEnvironment, SyntheticTask, make_tasks
from .model import HeraModel
from .rl import preference_label
from .router import HeraRouter
from .train import TrainResult, train_hera
from .types import CLOUD, DEVICE, Endpoint, Observation

__all__ = [
    "HeraConfig",
    "HeraModel",
    "HeraRouter",
    "SyntheticEnvironment",
    "SyntheticTask",
    "make_tasks",
    "preference_label",
    "train_hera",
    "TrainResult",
    "CLOUD",
    "DEVICE",
    "Endpoint",
    "Observation",
]

__version__ = "0.1.0"