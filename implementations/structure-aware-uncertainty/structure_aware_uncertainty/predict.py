"""Per-model risk predictors (paper Section IV-C).

The paper averages a per-model Logistic Regression and a Random Forest trained
on the 29 structure-aware features ("Structure-Aware Combined" predictor). This
module provides a :class:`RiskPredictor` interface plus stdlib-only reference
implementations of both learners and the combined average, so training and
scoring remain fully offline and dependency-free.

All learners standardise features internally (z-score from the training set).
"""

from __future__ import annotations

import math
import random
from typing import List, Protocol, Sequence, Tuple

from .util import mean, pstdev

Number = float


def _sig(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


class RiskPredictor(Protocol):
    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "RiskPredictor": ...

    def predict_risk(self, X: Sequence[Sequence[float]]) -> List[float]: ...


class _Standardizer:
    """Z-score standardisation fitted on training columns."""

    def __init__(self) -> None:
        self.mu: List[float] = []
        self.sigma: List[float] = []

    def fit(self, X: Sequence[Sequence[float]]) -> None:
        n_rows = len(X)
        if n_rows == 0:
            return
        n_cols = len(X[0])
        self.mu = [mean([X[i][j] for i in range(n_rows)]) for j in range(n_cols)]
        self.sigma = [
            (s if s > 1e-12 else 1.0)
            for s in (pstdev([X[i][j] for i in range(n_rows)]) for j in range(n_cols))
        ]

    def apply(self, x: Sequence[float]) -> List[float]:
        return [(x[j] - self.mu[j]) / self.sigma[j] for j in range(len(x))]


class LogisticRisk:
    """Binary L2-regularised logistic regression via full-batch gradient descent."""

    def __init__(self, lr: float = 0.3, epochs: int = 300, l2: float = 1e-3) -> None:
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self._std = _Standardizer()
        self.w: List[float] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "LogisticRisk":
        self._std.fit(X)
        Xs = [self._std.apply(x) for x in X]
        n = len(Xs)
        d = len(Xs[0]) if n else 0
        self.w = [0.0] * (d + 1)
        for _ in range(self.epochs):
            grad = [0.0] * (d + 1)
            for xi, yi in zip(Xs, y):
                p = _sig(sum(self.w[k] * xi[k] for k in range(d)) + self.w[d])
                err = p - yi
                for k in range(d):
                    grad[k] += err * xi[k]
                grad[d] += err
            for k in range(d):
                self.w[k] -= self.lr * (grad[k] / n + self.l2 * self.w[k])
            self.w[d] -= self.lr * (grad[d] / n)
        return self

    def predict_risk(self, X: Sequence[Sequence[float]]) -> List[float]:
        out: List[float] = []
        for x in X:
            xs = self._std.apply(x)
            z = sum(self.w[k] * xs[k] for k in range(len(xs))) + self.w[len(xs)]
            out.append(_sig(z))
        return out


class _Tree:
    """A single classification tree (Gini impurity, deterministic RNG-driven splits)."""

    __slots__ = ("leaf", "prob", "feature", "threshold", "left", "right")

    def __init__(self) -> None:
        self.leaf = True
        self.prob = 0.0
        self.feature = -1
        self.threshold = 0.0
        self.left = None
        self.right = None


def _gini(y: Sequence[int]) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    c1 = sum(y)
    c0 = n - c1
    p0 = c0 / n
    p1 = c1 / n
    return 1.0 - p0 * p0 - p1 * p1


class RandomForestRisk:
    """Deterministic random forest of CART decision trees (classification)."""

    def __init__(
        self,
        n_trees: int = 25,
        max_depth: int = 12,
        min_samples_leaf: int = 2,
        seed: int = 1,
    ) -> None:
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self._std = _Standardizer()
        self.trees: List[_Tree] = []

    # -- training ---------------------------------------------------------
    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "RandomForestRisk":
        self._std.fit(X)
        Xs = [self._std.apply(x) for x in X]
        n = len(Xs)
        d = len(Xs[0]) if n else 0
        self._n_features = max(1, int(math.sqrt(d))) if d else 1
        rng = random.Random(self.seed)
        self.trees = []
        for _ in range(self.n_trees):
            idx = [rng.randrange(n) for _ in range(n)] if n else []
            tree = self._build(Xs, y, idx, depth=0, rng=rng)
            self.trees.append(tree)
        return self

    def _build(
        self,
        X: List[List[float]],
        y: Sequence[int],
        idx: List[int],
        depth: int,
        rng: random.Random,
    ) -> _Tree:
        node = _Tree()
        labels = [y[i] for i in idx]
        if (
            not labels
            or depth >= self.max_depth
            or len(set(labels)) <= 1
            or len(idx) < 2 * self.min_samples_leaf
        ):
            node.leaf = True
            node.prob = sum(labels) / len(labels) if labels else 0.0
            return node

        feature, threshold = self._best_split(X, y, idx, rng)
        if feature < 0:
            node.leaf = True
            node.prob = sum(labels) / len(labels)
            return node

        left_idx = [i for i in idx if X[i][feature] <= threshold]
        right_idx = [i for i in idx if X[i][feature] > threshold]
        if not left_idx or not right_idx:
            node.leaf = True
            node.prob = sum(labels) / len(labels)
            return node

        node.leaf = False
        node.feature = feature
        node.threshold = threshold
        node.left = self._build(X, y, left_idx, depth + 1, rng)
        node.right = self._build(X, y, right_idx, depth + 1, rng)
        return node

    def _best_split(
        self,
        X: List[List[float]],
        y: Sequence[int],
        idx: List[int],
        rng: random.Random,
    ) -> Tuple[int, float]:
        d = len(X[0]) if idx else 0
        features = rng.sample(range(d), min(self._n_features, d)) if d else []
        parent_gini = _gini([y[i] for i in idx])
        best_gain = -1.0
        best_feature = -1
        best_threshold = 0.0
        n = len(idx)
        for j in features:
            order = sorted(idx, key=lambda i: X[i][j])
            # iterate thresholds at midpoints between consecutive values,
            # maintaining left / right class counts.
            left0 = left1 = 0
            right0 = sum(1 for i in order if y[i] == 0)
            right1 = n - right0
            i = 0
            while i < n - 1:
                yi = y[order[i]]
                if yi == 0:
                    left0 += 1
                    right0 -= 1
                else:
                    left1 += 1
                    right1 -= 1
                va = X[order[i]][j]
                vb = X[order[i + 1]][j]
                if va != vb:
                    threshold = (va + vb) / 2.0
                    nl = i + 1
                    nr = n - nl
                    if nl >= self.min_samples_leaf and nr >= self.min_samples_leaf:
                        gl = 1.0 - (left0 / nl) ** 2 - (left1 / nl) ** 2
                        gr = 1.0 - (right0 / nr) ** 2 - (right1 / nr) ** 2
                        weighted = (nl * gl + nr * gr) / n
                        gain = parent_gini - weighted
                        if gain > best_gain:
                            best_gain = gain
                            best_feature = j
                            best_threshold = threshold
                i += 1
        if best_gain <= 0:
            return -1, 0.0
        return best_feature, best_threshold

    # -- inference --------------------------------------------------------
    def predict_risk(self, X: Sequence[Sequence[float]]) -> List[float]:
        return [self._predict_row(self._std.apply(x)) for x in X]

    def _predict_row(self, x: List[float]) -> float:
        total = 0.0
        for tree in self.trees:
            node = tree
            while node is not None and not node.leaf:
                node = node.left if x[node.feature] <= node.threshold else node.right
            if node is not None:
                total += node.prob
        return total / len(self.trees) if self.trees else 0.0


class CombinedRisk:
    """Average of :class:`LogisticRisk` and :class:`RandomForestRisk` (paper's Combined)."""

    def __init__(self, models: Sequence[RiskPredictor] | None = None) -> None:
        self.models: List[RiskPredictor] = list(models) if models else [
            LogisticRisk(),
            RandomForestRisk(seed=1),
        ]

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "CombinedRisk":
        for m in self.models:
            m.fit(X, y)
        return self

    def predict_risk(self, X: Sequence[Sequence[float]]) -> List[float]:
        n = len(X)
        if not self.models:
            return [0.0] * n
        acc = [0.0] * n
        for m in self.models:
            risks = m.predict_risk(X)
            for i in range(n):
                acc[i] += risks[i]
        k = len(self.models)
        return [a / k for a in acc]


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve (rank-based, ties averaged)."""
    pairs = sorted(zip(scores, y_true), key=lambda p: p[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rank = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        # ranks i..j-1 (0-based) -> average rank (1-based) = (i + j - 1) / 2 + 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        rank += avg_rank * sum(1 for k in range(i, j) if pairs[k][1] == 1)
        i = j
    return (rank - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)