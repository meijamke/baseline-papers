"""Hera 配置与超参数。

超参数默认值取自论文 §5 / 附录 C.4：
    N=8（每任务 RL rollout 数）、δ=0.5（IL 设备-云性能差距阈）、
    γ=1.3（RL 探索温度）、ε=0.05（偏好标签 margin）、β=0.1（RL 阶段 IL 正则强度）。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HeraConfig:
    # ---- 论文超参数 ----
    n_rollouts: int = 8       # N：每任务 RL rollout 数（Eq.7）
    delta: float = 0.5        # δ：IL 阶段设备-云回报差距阈（Eq.4）
    temperature: float = 1.3  # γ：RL 探索温度（Eq.7），越大越随机
    epsilon: float = 0.05     # ε：偏好标签 margin（Eq.10）
    beta: float = 0.1         # β：RL 损失中的 IL 正则强度（Eq.11）

    # ---- 模型规模（缩小版 decoder-only Transformer，见 README fidelity 边界）----
    feature_dim: int = 4      # 观测编码后特征维数
    d_model: int = 24         # 隐层维数
    n_layers: int = 2         # Transformer block 数
    n_heads: int = 2          # 注意力头数
    d_ff: int = 48            # FFN 中间维数
    max_seq_len: int = 16     # 轨迹历史上限（位置编码长度）

    # ---- 优化 ----
    il_epochs: int = 60
    il_lr: float = 0.5
    rl_iterations: int = 5      # 每轮 rollout→标签→BCE 更新的次数
    rl_epochs: int = 10         # 每轮在聚合到 D_RL 上做几个 epoch
    rl_lr: float = 0.5

    seed: int = 0             # 复现用随机种子

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")
        if self.epsilon < 0:
            raise ValueError("epsilon 必须 >= 0")
        if self.temperature <= 0:
            raise ValueError("temperature 必须 > 0")
        if self.beta < 0:
            raise ValueError("beta 必须 >= 0")
        if self.delta < 0:
            raise ValueError("delta 必须 >= 0")
        if self.d_ff <= 0 or self.d_model <= 0:
            raise ValueError("模型维数必须为正")