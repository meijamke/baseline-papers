"""Unsupervised few-shot feature alignment (paper Section IV-D 2, part 2).

Function-level predictors are trained on full functions; agent edits are short
incremental patches whose raw features sit on a different scale. The paper
bridges this with a few *unlabelled* sample patches:

* for each feature, sort the values of the unlabelled agent sample and the
  function-level training reference;
* when a new input's feature falls at percentile ``q`` in the agent sample,
  replace it with the value at percentile ``q`` of the function-level
  distribution.

The routing threshold is then the risk percentile (10% / 25% / 50%) of the
aligned unlabelled scores — no agent labels required.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import List, Sequence

from .util import quantile


def build_reference(X: Sequence[Sequence[float]]) -> List[List[float]]:
    """Per-feature sorted value lists (a compact empirical distribution)."""
    if not X:
        return []
    n_features = len(X[0])
    return [sorted(X[i][j] for i in range(len(X))) for j in range(n_features)]


def ecdf(sorted_values: Sequence[float], value: float) -> float:
    """Empirical CDF ``P(X <= value)`` over a sorted list."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    return bisect_right(sorted_values, value) / n


class Alignment:
    """Quantile-maps agent-scale features onto the function-level scale."""

    def __init__(self, func_ref: Sequence[Sequence[float]], agent_ref: Sequence[Sequence[float]]) -> None:
        self.func_ref = func_ref
        self.agent_ref = agent_ref

    def align(self, x: Sequence[float]) -> List[float]:
        out: List[float] = []
        for j in range(len(x)):
            q = ecdf(self.agent_ref[j], x[j])
            out.append(quantile(self.func_ref[j], q))
        return out

    def align_all(self, X: Sequence[Sequence[float]]) -> List[List[float]]:
        return [self.align(x) for x in X]


def build_alignment(
    train_X: Sequence[Sequence[float]],
    agent_raw_X: Sequence[Sequence[float]],
) -> Alignment:
    """Build an :class:`Alignment` from function-level training data and agent samples."""
    return Alignment(build_reference(train_X), build_reference(agent_raw_X))


def select_threshold(aligned_risks: Sequence[float], fraction: float) -> float:
    """Routing threshold: the ``(1 - fraction)`` risk quantile of aligned scores.

    ``fraction`` is the cloud-routing budget (0.10 / 0.25 / 0.50 in the paper),
    so ``fraction=0.25`` routes roughly the riskiest 25% of patches.
    """
    if not aligned_risks:
        return 1.0
    return quantile(list(aligned_risks), 1.0 - fraction)