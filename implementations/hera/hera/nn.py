"""极简 numpy 神经网络原语（前向 + 反向），供缩小版 Transformer 离线训练。

不依赖任何深度学习框架；所有运算确定（随机数由调用方传入的
``numpy.random.Generator`` 控制）。序列输入统一为二维 ``(T, D)``（T=序列长，
D=特征维），不引入 batch 维：训练在样本级累积梯度。
"""

from __future__ import annotations

from typing import List

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def relu(x: np.ndarray):
    return x * (x > 0.0)


class Linear:
    """线性层 y = x @ W + b。输入 ``(..., in_dim)``，输出 ``(..., out_dim)``。"""

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator, init_scale: float = 0.1):
        self.W = rng.normal(0.0, init_scale, size=(in_dim, out_dim))
        self.b = np.zeros(out_dim, dtype=np.float64)
        self._dW: np.ndarray | None = None
        self._db: np.ndarray | None = None
        self._cache: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        self._cache = x
        return x @ self.W + self.b

    def backward(self, g: np.ndarray) -> np.ndarray:
        x = self._cache
        dx = g @ self.W.T
        dW = x.T @ g
        db = g.sum(axis=0)
        self._accumulate(dW, db)
        return dx

    def _accumulate(self, dW: np.ndarray, db: np.ndarray) -> None:
        if self._dW is None:
            self._dW = dW
            self._db = db
        else:
            self._dW = self._dW + dW
            self._db = self._db + db

    def params(self) -> List[np.ndarray]:
        return [self.W, self.b]

    def grads(self) -> List[np.ndarray]:
        return [self._dW, self._db]

    def zero_grad(self) -> None:
        self._dW = None
        self._db = None
        self._cache = None


class LayerNorm:
    """对最后一维做 LayerNorm（无 affine 之外的参数）。输入 ``(..., D)``。"""

    def __init__(self, dim: int, eps: float = 1e-5):
        self.gamma = np.ones(dim, dtype=np.float64)
        self.beta = np.zeros(dim, dtype=np.float64)
        self.eps = eps
        self._dgamma: np.ndarray | None = None
        self._dbeta: np.ndarray | None = None
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        xhat = (x - mu) / np.sqrt(var + self.eps)
        y = self.gamma * xhat + self.beta
        self._cache = (x, xhat, mu, var)
        return y

    def backward(self, dy: np.ndarray) -> np.ndarray:
        _, xhat, _, var = self._cache
        std = np.sqrt(var + self.eps)
        dgamma = np.sum(dy * xhat, axis=tuple(range(dy.ndim - 1)))
        dbeta = np.sum(dy, axis=tuple(range(dy.ndim - 1)))
        if self._dgamma is None:
            self._dgamma = dgamma
            self._dbeta = dbeta
        else:
            self._dgamma = self._dgamma + dgamma
            self._dbeta = self._dbeta + dbeta
        dxhat = dy * self.gamma
        # 标准 LayerNorm 反向（对最后一维取均值）
        dx = (dxhat - dxhat.mean(axis=-1, keepdims=True)
              - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)) / std
        return dx

    def params(self) -> List[np.ndarray]:
        return [self.gamma, self.beta]

    def grads(self) -> List[np.ndarray]:
        return [self._dgamma, self._dbeta]

    def zero_grad(self) -> None:
        self._dgamma = None
        self._dbeta = None
        self._cache = None


class CausalSelfAttention:
    """多头因果自注意力（仅处理 ``(T, D)`` 序列，无 batch 维）。"""

    def __init__(self, d_model: int, n_heads: int, rng: np.random.Generator, init_scale: float = 1.0):
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        scale = init_scale / (d_model ** 0.5)
        self.Wq = rng.normal(0.0, scale, size=(d_model, d_model))
        self.Wk = rng.normal(0.0, scale, size=(d_model, d_model))
        self.Wv = rng.normal(0.0, scale, size=(d_model, d_model))
        self.Wo = rng.normal(0.0, scale, size=(d_model, d_model))
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        T, C = x.shape
        nh, hs = self.n_heads, self.head_dim
        q = (x @ self.Wq).reshape(T, nh, hs).transpose(1, 0, 2)  # (nh,T,hs)
        k = (x @ self.Wk).reshape(T, nh, hs).transpose(1, 0, 2)
        v = (x @ self.Wv).reshape(T, nh, hs).transpose(1, 0, 2)
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(hs)          # (nh,T,T)
        mask = np.triu(np.full((T, T), -1e9), k=1)
        scores = scores + mask
        att = softmax(scores, axis=-1)
        out = (att @ v).transpose(1, 0, 2).reshape(T, C)         # (T,C)
        out = out @ self.Wo
        self._cache = (x, q, k, v, att)
        return out

    def backward(self, g: np.ndarray) -> np.ndarray:
        x, q, k, v, att = self._cache
        T, C = x.shape
        nh, hs = self.n_heads, self.head_dim

        # out = out_attn @ Wo
        d_out_attn = g @ self.Wo.T                      # (T,C)
        dWo = (att @ v).transpose(1, 0, 2).reshape(T, C).T @ g

        # out_attn = (att @ v).transpose(1,0,2).reshape(T,C)
        dA = d_out_attn.reshape(T, nh, hs).transpose(1, 0, 2)  # (nh,T,hs)
        d_att = dA @ v.transpose(0, 2, 1)              # (nh,T,T)
        d_v = att.transpose(0, 2, 1) @ dA              # (nh,T,hs)

        # scores = q @ k^T / sqrt(hs) + mask，att = softmax(scores)
        d_scores = att * (d_att - np.sum(d_att * att, axis=-1, keepdims=True))
        d_div = d_scores / np.sqrt(hs)
        d_q = d_div @ k                                  # (nh,T,hs)
        d_k = d_div.transpose(0, 2, 1) @ q               # (nh,T,hs)

        d_q = d_q.transpose(1, 0, 2).reshape(T, C)
        d_k = d_k.transpose(1, 0, 2).reshape(T, C)
        d_v = d_v.transpose(1, 0, 2).reshape(T, C)

        dWq = x.T @ d_q
        dWk = x.T @ d_k
        dWv = x.T @ d_v
        if self._dWq is None:
            self._dWq, self._dWk, self._dWv, self._dWo = dWq, dWk, dWv, dWo
        else:
            self._dWq = self._dWq + dWq
            self._dWk = self._dWk + dWk
            self._dWv = self._dWv + dWv
            self._dWo = self._dWo + dWo
        dx = d_q @ self.Wq.T + d_k @ self.Wk.T + d_v @ self.Wv.T
        return dx

    def params(self) -> List[np.ndarray]:
        return [self.Wq, self.Wk, self.Wv, self.Wo]

    def grads(self) -> List[np.ndarray]:
        return [self._dWq, self._dWk, self._dWv, self._dWo]

    def zero_grad(self) -> None:
        self._dWq = self._dWk = self._dWv = self._dWo = None
        self._cache = None


class FFN:
    """两层前馈网络 FFN(x) = Linear2(relu(Linear1(x)))。"""

    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator, init_scale: float = 0.1):
        self.lin1 = Linear(d_model, d_ff, rng, init_scale)
        self.lin2 = Linear(d_ff, d_model, rng, init_scale)
        self._relu_mask = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = self.lin1.forward(x)
        self._relu_mask = h > 0.0
        return self.lin2.forward(relu(h))

    def backward(self, g: np.ndarray) -> np.ndarray:
        dh = self.lin2.backward(g)
        dh = dh * self._relu_mask
        return self.lin1.backward(dh)

    def params(self) -> List[np.ndarray]:
        return self.lin1.params() + self.lin2.params()

    def grads(self) -> List[np.ndarray]:
        return self.lin1.grads() + self.lin2.grads()

    def zero_grad(self) -> None:
        self.lin1.zero_grad()
        self.lin2.zero_grad()
        self._relu_mask = None


class TransformerBlock:
    """Pre-LN 的 decoder-only Transformer block：x + Attn(LN(x))，再 x + FFN(LN(x))。"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, rng: np.random.Generator):
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, rng)
        self.ln2 = LayerNorm(d_model)
        self.ffn = FFN(d_model, d_ff, rng)

    def forward(self, x: np.ndarray) -> np.ndarray:
        a = self.attn.forward(self.ln1.forward(x))
        xm = x + a
        f = self.ffn.forward(self.ln2.forward(xm))
        return xm + f

    def backward(self, g: np.ndarray) -> np.ndarray:
        dxm = g
        df = g
        dxm_n = self.ffn.backward(df)
        dxm = dxm + self.ln2.backward(dxm_n)
        dx = dxm
        da = dxm
        dxn = self.attn.backward(da)
        dx = dx + self.ln1.backward(dxn)
        return dx

    def params(self) -> List[np.ndarray]:
        return (
            self.ln1.params()
            + self.attn.params()
            + self.ln2.params()
            + self.ffn.params()
        )

    def grads(self) -> List[np.ndarray]:
        return (
            self.ln1.grads()
            + self.attn.grads()
            + self.ln2.grads()
            + self.ffn.grads()
        )

    def zero_grad(self) -> None:
        self.ln1.zero_grad()
        self.attn.zero_grad()
        self.ln2.zero_grad()
        self.ffn.zero_grad()