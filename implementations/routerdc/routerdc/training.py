"""Training loop for RouterDC (Algorithm 1, offline and seed-reproducible).

The full dataset is fitted with mini-batch Adam using analytic gradients from
:func:`routerdc.model.loss_and_gradients`.  No autograd library, GPU or
network is required.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .model import RouterDC, loss_and_gradients


@dataclass
class Adam:
    """Dense Adam for the two parameter matrices (``W`` and ``K``)."""

    lr: float = 1e-2
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    _m: Dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    _v: Dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    _t: int = field(default=0, init=False, repr=False)

    def step(self, name: str, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self._t += 1
        m = self._m.get(name)
        v = self._v.get(name)
        if m is None:
            m = np.zeros_like(param)
            v = np.zeros_like(param)
            self._m[name] = m
            self._v[name] = v
        beta1, beta2, eps = self.beta1, self.beta2, self.eps
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        self._m[name] = m
        self._v[name] = v
        m_hat = m / (1.0 - beta1 ** self._t)
        v_hat = v / (1.0 - beta2 ** self._t)
        return param - self.lr * m_hat / (np.sqrt(v_hat) + eps)


def fit(
    router: RouterDC,
    queries,
    scores: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    epochs: int = 100,
    batch_size: Optional[int] = None,
    lr: float = 1e-2,
    k_pos: int = 3,
    k_neg: int = 3,
    h: int = 3,
    lam: float = 1.0,
    seed: Optional[int] = None,
    clip: Optional[float] = 10.0,
) -> Dict[str, np.ndarray]:
    """Fit ``router`` on offline training data; returns per-epoch losses.

    ``scores`` has shape ``(n_queries, n_endpoints)`` and ``cluster_ids`` is
    the k-means cluster of each training query (see :func:`routerdc.data`
    / :func:`routerdc.kmeans`).  Updates the router in place.
    """
    rng = np.random.default_rng(0 if seed is None else seed)
    features = router._encode(queries)
    scores = np.asarray(scores, dtype=np.float64)
    cluster_ids = np.asarray(cluster_ids)
    n = features.shape[0]
    if batch_size is None or batch_size > n:
        batch_size = n

    optimizer = Adam(lr=lr)
    history: Dict[str, np.ndarray] = {
        "llm": [],
        "ss": [],
        "total": [],
        "epoch": [],
    }

    for epoch in range(epochs):
        perm = rng.permutation(n)
        llm_acc = ss_acc = tot_acc = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            loss_llm, loss_ss, total, dk, dw = loss_and_gradients(
                router.W,
                router.K,
                features[idx],
                scores[idx],
                cluster_ids[idx],
                k_pos,
                k_neg,
                h,
                lam,
                rng,
            )
            if clip is not None and clip > 0:
                dk = _clip(dk, clip)
                dw = _clip(dw, clip)
            router.W = optimizer.step("W", router.W, dw)
            router.K = optimizer.step("K", router.K, dk)
            llm_acc += loss_llm
            ss_acc += loss_ss
            tot_acc += total
            n_batches += 1
        history["llm"].append(llm_acc / n_batches)
        history["ss"].append(ss_acc / n_batches)
        history["total"].append(tot_acc / n_batches)
        history["epoch"].append(epoch)

    for key in ("llm", "ss", "total", "epoch"):
        history[key] = np.asarray(history[key])
    return history


def _clip(g: np.ndarray, max_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(g))
    if norm > max_norm:
        return g * (max_norm / norm)
    return g