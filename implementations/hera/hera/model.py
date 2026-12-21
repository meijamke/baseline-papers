"""Hera 路由模型：缩小版 decoder-only Transformer + 二分类头。

论文原文（§5）："Hera consists of a 500M-parameter decoder-only Transformer with a
binary classification head to route between device agent and cloud agent."
此处保持同一架构族：特征嵌入 → 因果 Transformer block 堆叠 → 二分类头输出单个 logit
``ℓ_φ(s, x)``，云概率 ``p_cloud = σ(ℓ_φ)``（Bernoulli 参数）。规模缩小为可离线运行的
配置（默认 ``d_model=24``），并支持任意长度（≤ ``max_seq_len``）的历史序列：
当前步的观测排在序列最后一位，前面的位置是轨迹历史。
"""

from __future__ import annotations

from typing import List

import numpy as np

from .nn import LayerNorm, Linear, TransformerBlock, sigmoid
from .types import CLOUD, DEVICE


class HeraModel:
    """decoder-only Transformer 本体 + 二分类头。

    前向输入 ``x``：shape=(T, feature_dim) 的观测特征序列（当前步在最后）。
    输出标量 logit；``p_cloud = σ(logit)``。
    """

    def __init__(self, feature_dim: int, d_model: int, n_layers: int, n_heads: int,
                 d_ff: int, max_seq_len: int, rng: np.random.Generator):
        self.feature_dim = feature_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len

        self.embed = Linear(feature_dim, d_model, rng, init_scale=0.1)
        self.pos_emb = rng.normal(0.0, 0.02, size=(max_seq_len, d_model))
        self.blocks = [TransformerBlock(d_model, n_heads, d_ff, rng) for _ in range(n_layers)]
        self.head_ln = LayerNorm(d_model)
        self.head = Linear(d_model, 1, rng, init_scale=0.1)

    # ---- 推理用前向（不记录缓存）----
    def forward(self, x: np.ndarray) -> float:
        return self._forward(x, store_cache=False)

    def _forward(self, x: np.ndarray, store_cache: bool) -> float:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        T = x.shape[0]
        if T > self.max_seq_len:
            raise ValueError(f"序列长 {T} 超过 max_seq_len={self.max_seq_len}")

        h = self.embed.forward(x)          # (T, d_model)
        h = h + self.pos_emb[:T]
        for blk in self.blocks:
            h = blk.forward(h)
        h = self.head_ln.forward(h)        # (T, d_model)
        h_last = h[-1].reshape(1, -1)      # 当前步
        logit = float(self.head.forward(h_last).reshape(()))
        if store_cache:
            self._cache = (T, h, h_last)
        return logit

    # ---- 训练用：前向（记录缓存）→ 反向（累积梯度）----
    def training_forward(self, x: np.ndarray) -> float:
        return self._forward(x, store_cache=True)

    def backward(self, g_logit: float) -> None:
        """对最近一次 ``training_forward`` 的标量 logit 做反向，累积各层梯度。"""
        T, h, h_last = self._cache
        # head: logit = head(h_last)
        g_last = self.head.backward(np.full((1, 1), g_logit, dtype=np.float64))
        # h_last 取自 h 的最后一行；head_ln 的输入梯度只在最后一行非零
        g_h = np.zeros_like(h)
        g_h[-1] = g_last[0]
        g_h = self.head_ln.backward(g_h)
        # 位置编码/嵌入：pos_emb 无参数梯度（只是相加），输入梯度经 blocks 反传
        for blk in reversed(self.blocks):
            g_h = blk.backward(g_h)
        _ = self.embed.backward(g_h)  # 反传到嵌入输入（忽略），同时累积 embed 参数梯度
        # pos_emb 的梯度：h = embed + pos_emb[:T]，对 pos_emb 的梯度即 g_h
        dpos = np.zeros_like(self.pos_emb)
        dpos[:T] = g_h
        if self._dpos_emb is None:
            self._dpos_emb = dpos
        else:
            self._dpos_emb = self._dpos_emb + dpos

    def zero_grad(self) -> None:
        self.embed.zero_grad()
        for blk in self.blocks:
            blk.zero_grad()
        self.head_ln.zero_grad()
        self.head.zero_grad()
        self._dpos_emb = None

    def parameters(self) -> List[np.ndarray]:
        params: List[np.ndarray] = [self.pos_emb]
        params += self.embed.params()
        for blk in self.blocks:
            params += blk.params()
        params += self.head_ln.params()
        params += self.head.params()
        return params

    def grads(self) -> List[np.ndarray]:
        grads: List[np.ndarray] = [self._dpos_emb]
        grads += self.embed.grads()
        for blk in self.blocks:
            grads += blk.grads()
        grads += self.head_ln.grads()
        grads += self.head.grads()
        return grads

    # ---- 参数向量化（梯度检查 / L2 正则 ||φ - φ_IL||² 使用）----
    def vec_params(self) -> np.ndarray:
        return np.concatenate([p.reshape(-1) for p in self.parameters()])

    def vec_grads(self) -> np.ndarray:
        return np.concatenate([g.reshape(-1) for g in self.grads()])

    def set_params(self, vec: np.ndarray) -> None:
        offset = 0
        for p in self.parameters():
            n = p.size
            p[...] = vec[offset:offset + n].reshape(p.shape)
            offset += n

    # ---- 路由决策 ----
    def proba_cloud(self, x: np.ndarray) -> float:
        return float(sigmoid(np.asarray(self.forward(x))))

    def decision(self, x: np.ndarray) -> int:
        return CLOUD if self.proba_cloud(x) >= 0.5 else DEVICE