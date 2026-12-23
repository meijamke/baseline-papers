"""The consistency predictor ``f_theta`` — a lightweight MLP.

The paper learns a *lightweight MLP* ``f_theta`` that predicts ``S_hat(x)``,
the semantic consistency of the DLM (device) response with a higher tier
(0..1).  Here ``f_theta`` is a single-hidden-layer sigmoid MLP trained with
mean squared error (MSE) against the fused soft label (Eq.8) by mini-batch
gradient descent — pure Python (no NumPy/torch), deterministic given ``seed``.
"""

from __future__ import annotations

import math
import random
from typing import Iterable, List, Sequence

from .encoder import standardize


def _sigmoid(z: float) -> float:
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def _rand_mat(rows: int, cols: int, rng: random.Random, scale: float) -> List[List[float]]:
    return [[rng.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]


class ConsistencyPredictor:
    """Protocol: map a query representation to a consistency score in [0, 1]."""

    def predict(self, representation: Sequence[float]) -> float:
        raise NotImplementedError


class MLPConsistencyPredictor(ConsistencyPredictor):
    """Single-hidden-layer sigmoid MLP predicting ``S_hat(x)`` in [0, 1]."""

    def __init__(self, input_dim: int, hidden_dim: int = 16) -> None:
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self._w1: List[List[float]] = []
        self._b1: List[float] = []
        self._w2: List[float] = []
        self._b2: float = 0.0
        self._mean: List[float] = []
        self._std: List[float] = []
        self._fitted = False

    def _forward(self, x: Sequence[float]) -> tuple:
        # hidden layer
        h = [0.0] * self.hidden_dim
        for j in range(self.hidden_dim):
            acc = self._b1[j]
            for i in range(self.input_dim):
                acc += self._w1[j][i] * x[i]
            h[j] = _sigmoid(acc)
        # output layer
        z = self._b2
        for j in range(self.hidden_dim):
            z += self._w2[j] * h[j]
        return h, _sigmoid(z)

    def _init(self, rng: random.Random) -> None:
        scale1 = math.sqrt(2.0 / self.input_dim)
        self._w1 = _rand_mat(self.hidden_dim, self.input_dim, rng, scale1)
        self._b1 = [0.0] * self.hidden_dim
        self._w2 = [rng.uniform(-scale1, scale1) for _ in range(self.hidden_dim)]
        self._b2 = 0.0

    def fit(
        self,
        xs: Sequence[Sequence[float]],
        ys: Sequence[float],
        mean: Sequence[float],
        std: Sequence[float],
        epochs: int = 400,
        learning_rate: float = 0.5,
        batch_size: int = 32,
        seed: int = 0,
    ) -> "MLPConsistencyPredictor":
        """Fit on ``(x -> y)`` pairs, y in [0, 1]. Deterministic given ``seed``."""
        if len(xs) != len(ys) or len(xs) == 0:
            raise ValueError("need the same non-zero number of xs and ys")
        self._mean = [float(m) for m in mean]
        self._std = [float(s) for s in std]
        rng = random.Random(seed)
        self._init(rng)

        data = list(zip(xs, ys))
        n = len(data)
        for _epoch in range(epochs):
            rng.shuffle(data)
            for start in range(0, n, batch_size):
                batch = data[start : start + batch_size]
                self._step(batch, learning_rate)
        self._fitted = True
        return self

    def _step(self, batch: Sequence[tuple], lr: float) -> None:
        # Accumulate full-batch gradients for this mini-batch.
        gw1 = [[0.0] * self.input_dim for _ in range(self.hidden_dim)]
        gb1 = [0.0] * self.hidden_dim
        gw2 = [0.0] * self.hidden_dim
        gb2 = 0.0
        m = len(batch)
        for x_raw, y in batch:
            x = standardize(x_raw, self._mean, self._std)
            h, out = self._forward(x)
            # MSE loss L = (out - y)^2 (Eq.8); with a sigmoid output the
            # gradient is dL/dz2 = 2 * (out - y) * out * (1 - out).  The
            # constant factor 2 is absorbed into the learning rate.
            d_z2 = (out - float(y)) * out * (1.0 - out)
            # output weights
            for j in range(self.hidden_dim):
                gw2[j] += d_z2 * h[j]
            gb2 += d_z2
            # hidden layer
            for j in range(self.hidden_dim):
                d_h = self._w2[j] * d_z2
                d_z1 = d_h * h[j] * (1.0 - h[j])
                gb1[j] += d_z1
                for i in range(self.input_dim):
                    gw1[j][i] += d_z1 * x[i]
        scale = lr / m
        for j in range(self.hidden_dim):
            self._b1[j] -= scale * gb1[j]
            self._w2[j] -= scale * gw2[j]
            for i in range(self.input_dim):
                self._w1[j][i] -= scale * gw1[j][i]
        self._b2 -= scale * gb2

    def predict(self, representation: Sequence[float]) -> float:
        if not self._fitted:
            raise RuntimeError("predict() called before fit()")
        x = standardize(representation, self._mean, self._std)
        _, out = self._forward(x)
        return float(out)

    def predict_many(self, representations: Sequence[Sequence[float]]) -> List[float]:
        return [self.predict(r) for r in representations]