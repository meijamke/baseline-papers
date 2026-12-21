"""状态编码器（可注入接口）。

论文里 Hera 的输入表示 ``(s_t, x)`` 来自 500M decoder-only 模型对轨迹历史的编码；
离线无真机/GPU 拿不到真正的 hidden states / logprobs，故暴露 :class:`StateEncoder`
接口，默认实现用观测自带的数值特征，缺省时退化为对文本的确定性哈希特征。
此降级在 README 的 fidelity 边界一节明确记录，不伪造。
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .types import Observation


class StateEncoder(Protocol):
    """把一步观测编码为定长特征向量。"""

    def encode(self, obs: Observation) -> np.ndarray:
        """返回 shape=(feature_dim,) 的 float 向量。"""
        ...


def hashing_features(text: str, dim: int, seed: int = 0) -> np.ndarray:
    """对文本做确定性 feature hashing，保证跨进程离线可复现。

    不使用 Python 内建 ``hash(str)``（其带随机盐，不可复现）。
    """
    out = np.zeros(dim, dtype=np.float64)
    for tok in text.split():
        h = int.from_bytes(tok.encode("utf-8"), "big") & 0xFFFFFFFFFFFFFFFF
        idx = (h + seed) % dim
        sign = 1.0 if (h >> (dim.bit_length() % 64)) & 1 else -1.0
        out[idx] += sign
    norm = np.linalg.norm(out)
    if norm > 0:
        out = out / norm
    return out


class DefaultStateEncoder:
    """确定性编码器：优先 ``obs.features``，否则对 ``obs.text`` 做哈希特征。"""

    def __init__(self, feature_dim: int):
        self.feature_dim = feature_dim

    def encode(self, obs: Observation) -> np.ndarray:
        if obs.features is not None:
            x = np.asarray(obs.features, dtype=np.float64).reshape(-1)
            out = np.zeros(self.feature_dim, dtype=np.float64)
            n = min(x.shape[0], self.feature_dim)
            out[:n] = x[:n]
            return out
        return hashing_features(obs.text, self.feature_dim)