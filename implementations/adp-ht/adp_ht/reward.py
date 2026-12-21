"""Hybrid reward learner: shared task-difficulty score + per-endpoint adjustment
+ UCB exploration bonus (reconstruction of the paper's Eq. 5/6).

* Shared component (Eq. 5): a linear logistic score ``w · x_s`` over the task
  difficulty features — the *same* weights for every endpoint.
* Per-endpoint adjustment (Eq. 6): an additive intercept ``b_a`` per endpoint.
* UCB: a Hoeffding-style exploration bonus
  ``ucb_c * sqrt(log(t+1) / (N_a + 1))`` added to the estimated solve
  probability, encouraging under-explored endpoints.

The combined solve-probability estimate is ``p_s(a) = sigmoid(w · x_s + b_a)``
and the UCB-adjusted estimate is ``clip(p_s(a) + bonus, 0, 1)``.  The weights
``w`` and ``b_a`` are fitted offline by logistic regression on replay
trajectories and then refined online with one stochastic-gradient step per
observed outcome.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


class HybridRewardModel:
    def __init__(self, ucb_c: float = 1.0, l2: float = 1e-3,
                 lr: float = 0.1, max_iter: int = 300, tol: float = 1e-6):
        self.ucb_c = float(ucb_c)
        self.l2 = float(l2)
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.w: Optional[np.ndarray] = None   # shared difficulty weights (d,)
        self.b: dict[str, float] = {}          # endpoint_id -> adjustment
        self.N: dict[str, int] = {}            # endpoint_id -> pull count
        self.t = 0                             # total pulls

    # -- offline fitting ---------------------------------------------------
    def fit(self, history: Iterable) -> None:
        entries = list(history)
        if not entries:
            return
        dim = int(np.asarray(entries[0].features, dtype=float).size)
        endpoint_ids = sorted({e.endpoint_id for e in entries})
        id2idx = {eid: i for i, eid in enumerate(endpoint_ids)}
        n = len(entries)
        X = np.zeros((n, dim + len(endpoint_ids)), dtype=float)
        y = np.zeros(n, dtype=float)
        for i, e in enumerate(entries):
            x = np.asarray(e.features, dtype=float).reshape(-1)
            X[i, :dim] = x
            X[i, dim + id2idx[e.endpoint_id]] = 1.0
            y[i] = 1.0 if e.solved else 0.0
        coef = _logistic_fit(X, y, l2=self.l2, lr=self.lr,
                             max_iter=self.max_iter, tol=self.tol)
        self.w = coef[:dim].copy()
        for eid, i in id2idx.items():
            self.b[eid] = float(coef[dim + i])
        for eid in endpoint_ids:
            self.N.setdefault(eid, 0)

    # -- queries -----------------------------------------------------------
    def _bias(self, endpoint_id: str) -> float:
        return float(self.b.get(endpoint_id, 0.0))

    def _logit(self, features, endpoint_id: str) -> float:
        x = np.asarray(features, dtype=float).reshape(-1)
        if self.w is None:
            return self._bias(endpoint_id)
        return float(np.dot(self.w, x) + self._bias(endpoint_id))

    def solve_probability(self, features, endpoint_id: str) -> float:
        return float(sigmoid(self._logit(features, endpoint_id)))

    def ucb_score(self, features, endpoint_id: str) -> float:
        p = self.solve_probability(features, endpoint_id)
        n_a = self.N.get(endpoint_id, 0)
        bonus = self.ucb_c * np.sqrt(np.log(self.t + 1.0) / (n_a + 1.0))
        return float(np.clip(p + bonus, 0.0, 1.0))

    # -- online update -----------------------------------------------------
    def update(self, endpoint_id: str, features, solved: bool) -> None:
        self.t += 1
        self.N[endpoint_id] = self.N.get(endpoint_id, 0) + 1
        x = np.asarray(features, dtype=float).reshape(-1)
        if self.w is None:
            # no offline fit: lazily allocate zero weights of the right size
            self.w = np.zeros(x.size, dtype=float)
        b = self._bias(endpoint_id)
        p = float(sigmoid(float(np.dot(self.w, x)) + b))
        target = 1.0 if solved else 0.0
        grad = p - target
        # one stochastic-gradient step (with L2 shrinkage)
        self.w = self.w - self.lr * (grad * x + self.l2 * self.w)
        self.b[endpoint_id] = b - self.lr * grad


def _logistic_fit(X, y, l2, lr, max_iter, tol):
    """Deterministic (zero-init) gradient-descent logistic regression with L2."""
    n, d = X.shape
    w = np.zeros(d, dtype=float)
    for _ in range(max_iter):
        z = X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
        grad = (X.T @ (p - y)) / n + l2 * w
        w = w - lr * grad
        if float(np.max(np.abs(grad))) < tol:
            break
    return w