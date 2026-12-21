"""The router model (§4.1) and its offline training (§3, Eq. 1/2/4).

The paper's backbone is DeBERTa-v3-large.  Here the encoder is injectable via
the ``FeatureExtractor`` interface (default stand-in: ``HashingNgramFeatures``).
The learned head is linear-logistic, minimising binary cross-entropy with
full-batch gradient descent — no network, no GPU, seeded for reproducibility.
"""
from __future__ import annotations

import math
import random
from typing import Protocol, Sequence

from .features import FeatureExtractor, HashingNgramFeatures


class Router(Protocol):
    def score(self, query: str) -> float: ...


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class LogisticRouter:
    """A linear-logistic router whose score estimates ``Pr[H(x) >= 0]``.

    ``score`` returns a value in ``(0, 1)``; at inference time a query is routed
    to the small model iff ``score > threshold`` (§4.5).
    """

    def __init__(self, extractor: FeatureExtractor | None = None, seed: int = 0) -> None:
        self._extractor = extractor if extractor is not None else HashingNgramFeatures()
        self.seed = seed
        self._weights: list[float] | None = None
        self._bias: float = 0.0

    @property
    def is_fitted(self) -> bool:
        return self._weights is not None

    def score(self, query: str) -> float:
        if self._weights is None:
            raise RuntimeError("router is not fitted; call fit() first")
        feat = self._extractor.extract(query)
        if len(feat) != len(self._weights):
            raise ValueError("feature dimension changed after fitting")
        z = self._bias + sum(w * x for w, x in zip(self._weights, feat))
        return _sigmoid(z)

    def fit(
        self,
        queries: Sequence[str],
        labels: Sequence[float],
        *,
        lr: float = 0.5,
        epochs: int = 300,
        seed: int | None = None,
    ) -> "LogisticRouter":
        """Fit weights by full-batch binary cross-entropy gradient descent."""
        if len(queries) != len(labels):
            raise ValueError("queries and labels must have equal length")
        if not queries:
            raise ValueError("cannot fit on an empty dataset")
        rng = random.Random(self.seed if seed is None else seed)
        features = [self._extractor.extract(q) for q in queries]
        dim = self._extractor.dim()
        weights = [rng.gauss(0.0, 0.01) for _ in range(dim)]
        bias = 0.0
        n = len(features)
        for _ in range(epochs):
            grad_w = [0.0] * dim
            grad_b = 0.0
            for feat, y in zip(features, labels):
                z = bias + sum(w * x for w, x in zip(weights, feat))
                err = _sigmoid(z) - y
                for i in range(dim):
                    grad_w[i] += err * feat[i]
                grad_b += err
            for i in range(dim):
                weights[i] -= lr * grad_w[i] / n
            bias -= lr * grad_b / n
        self._weights = weights
        self._bias = bias
        return self