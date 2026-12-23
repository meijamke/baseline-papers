"""Router training labels — §3, equations (1)–(4) of arXiv 2404.14618.

Notation from the paper (``q`` = response quality, ``S`` = small model,
``L`` = large model, ``x`` = query):

* deterministic (unnumbered inline): ``y_i^det = 1[q(S(x_i)) >= q(L(x_i))]``
* probabilistic (unnumbered inline): ``y_i^prob = E[1[q(S(x_i)) >= q(L(x_i))]]``
* data transformation (unnumbered inline): ``y_i^trans(t) = Pr[q(S(x_i)) > q(L(x_i)) - t]``,
  for ``t > 0``
* threshold selection (Eq. 3 objective):

  ``t* = argmax_t  (1/N^2) * sum_{i,j} |y_i^trans(t) - y_j^trans(t)|``

  and Eq. 4 trains on ``y_i^trans(t*)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

Number = int | float


def _as_sample_lists(
    values: Sequence[Number] | Sequence[Sequence[Number]],
) -> list[list[float]]:
    """Normalise quality values to one list of per-sample values per query.

    A flat sequence is treated as one sample per query; a nested sequence is
    treated as one list of samples per query.
    """
    out: list[list[float]] = []
    for item in values:
        if isinstance(item, (int, float)):
            out.append([float(item)])
        else:
            out.append([float(v) for v in item])
    return out


def deterministic_labels(
    small_quality: Sequence[Number],
    large_quality: Sequence[Number],
) -> list[float]:
    """Deterministic label: ``1[q(S(x_i)) >= q(L(x_i))]`` using one sampled response each."""
    if len(small_quality) != len(large_quality):
        raise ValueError("small_quality and large_quality must have equal length")
    return [1.0 if s >= l else 0.0 for s, l in zip(small_quality, large_quality)]


def _mean_indicator(
    small: Sequence[Number] | Sequence[Sequence[Number]],
    large: Sequence[Number] | Sequence[Sequence[Number]],
    indicator,
) -> list[float]:
    small_lists = _as_sample_lists(small)
    large_lists = _as_sample_lists(large)
    if len(small_lists) != len(large_lists):
        raise ValueError("small_quality and large_quality must have equal query counts")
    out: list[float] = []
    for s_samples, l_samples in zip(small_lists, large_lists):
        if len(s_samples) != len(l_samples):
            raise ValueError("each query must have matched sample counts")
        if not s_samples:
            raise ValueError("each query must have at least one sample")
        hits = sum(1.0 for s, l in zip(s_samples, l_samples) if indicator(s, l))
        out.append(hits / len(s_samples))
    return out


def probabilistic_labels(
    small_quality: Sequence[Number] | Sequence[Sequence[Number]],
    large_quality: Sequence[Number] | Sequence[Sequence[Number]],
) -> list[float]:
    """Probabilistic label: sample-mean of ``1[q(S) >= q(L)]``, one probability per query."""
    return _mean_indicator(small_quality, large_quality, lambda s, l: s >= l)


def transformed_labels(
    small_quality: Sequence[Number] | Sequence[Sequence[Number]],
    large_quality: Sequence[Number] | Sequence[Sequence[Number]],
    t: float,
) -> list[float]:
    """Transformed label: sample-mean of ``1[q(S) > q(L) - t]`` for ``t > 0``."""
    if t <= 0:
        raise ValueError("t must be > 0")
    return _mean_indicator(small_quality, large_quality, lambda s, l: s > l - t)


def _mean_abs_pairwise_diff(y: Sequence[float]) -> float:
    """``(1/N^2) * sum_{i,j} |y_i - y_j|`` (the Eq. 3 objective)."""
    n = len(y)
    if n == 0:
        return 0.0
    total = 0.0
    for i in range(n):
        yi = y[i]
        for j in range(n):
            total += abs(yi - y[j])
    return total / (n * n)


@dataclass(frozen=True)
class GridSearchResult:
    t_star: float
    best_value: float
    values: Mapping[float, float]


def select_transform_threshold(
    small_quality: Sequence[Number] | Sequence[Sequence[Number]],
    large_quality: Sequence[Number] | Sequence[Sequence[Number]],
    t_candidates: Sequence[float],
) -> GridSearchResult:
    """Grid-search ``t*`` that maximises the Eq. 3 spread objective."""
    if not t_candidates:
        raise ValueError("t_candidates must not be empty")
    values: dict[float, float] = {}
    for t in t_candidates:
        if t <= 0:
            raise ValueError("t candidates must be > 0")
        y = transformed_labels(small_quality, large_quality, t)
        values[float(t)] = _mean_abs_pairwise_diff(y)
    t_star = max(values, key=values.get)
    return GridSearchResult(t_star=t_star, best_value=values[t_star], values=values)
