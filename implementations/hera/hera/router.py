"""HeraRouter：把「观测 + 候选端点」组合成「选中端点」的对外接口。

论文决策单元是每步二值路由（设备 0 / 云 1）。工单要求的对外接口是
「输入观测 + 候选 endpoint 列表，输出选中的 endpoint（或排序）」。
本实现：
    - 用 :class:`~hera.model.HeraModel` 算出云概率，二值决策 d ∈ {device, cloud}；
    - 在候选端点里选中与决策同 tier 的端点（同 tier 多端时按确定性规则取一）。
"""

from __future__ import annotations

from typing import List

import numpy as np

from .encode import StateEncoder
from .model import HeraModel
from .nn import sigmoid
from .types import CLOUD, DEVICE, Endpoint, Observation


class HeraRouter:
    def __init__(self, model: HeraModel, encoder: StateEncoder):
        self.model = model
        self.encoder = encoder

    # ---- 特征序列：历史观测 + 当前观测（当前步排最后）----
    def _features_seq(self, obs: Observation) -> np.ndarray:
        rows = [np.asarray(self.encoder.encode(h), dtype=np.float64) for h in obs.history]
        rows.append(np.asarray(self.encoder.encode(obs), dtype=np.float64))
        return np.stack(rows, axis=0)

    def logit(self, obs: Observation) -> float:
        return self.model.forward(self._features_seq(obs))

    def proba_cloud(self, obs: Observation) -> float:
        return float(sigmoid(np.asarray(self.logit(obs))))

    def decide(self, obs: Observation) -> int:
        """确定性决策：p_cloud >= 0.5 路由到云，否则设备。"""
        return CLOUD if self.proba_cloud(obs) >= 0.5 else DEVICE

    def sample(self, obs: Observation, temperature: float, rng: np.random.Generator) -> int:
        """温度缩放 Bernoulli 采样（Eq.7）：p = σ(ℓ/γ)，r_φ ~ Bernoulli(p)。"""
        if temperature <= 0:
            raise ValueError("temperature 必须 > 0")
        p = float(sigmoid(np.asarray(self.logit(obs)) / temperature))
        return CLOUD if rng.random() < p else DEVICE

    def select(self, obs: Observation, endpoints: List[Endpoint]) -> Endpoint:
        """工单验收接口：按二值决策在候选端点里选中一个端点（确定性）。"""
        if not endpoints:
            raise ValueError("候选端点列表为空")
        d = self.decide(obs)
        tier = "cloud" if d == CLOUD else "device"
        candidates = [e for e in endpoints if e.tier == tier]
        if not candidates:
            raise ValueError(f"候选端点里没有 tier={tier!r} 的端点（决策 d={d}）")
        # 确定性选择：成本更低优先，其次延迟更低，其次 id 字典序
        return sorted(candidates, key=lambda e: (e.cost_per_call, e.latency_s, e.id))[0]

    def rank(self, obs: Observation, endpoints: List[Endpoint]) -> List[Endpoint]:
        """可选接口：对候选端点排序（命中 tier 的端点排前，其余按确定性键序）。"""
        d = self.decide(obs)
        tier = "cloud" if d == CLOUD else "device"
        return sorted(
            endpoints,
            key=lambda e: (0 if e.tier == tier else 1, e.cost_per_call, e.latency_s, e.id),
        )