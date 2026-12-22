"""Small numeric helpers shared across the package (stdlib only).

Percentiles use Hyndman–Fan type 7 (the same linear-interpolation rule as
numpy's default ``np.percentile`` / R's default), so results are unambiguous
and reproducible.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence


def quantile(values: Sequence[float], q: float) -> float:
    """Return the ``q``-quantile (0 <= q <= 1) of ``values``.

    Uses linear interpolation between order statistics (type 7). Empty input
    yields ``0.0``; a single value yields that value.
    """
    v = sorted(values)
    n = len(v)
    if n == 0:
        return 0.0
    if n == 1:
        return float(v[0])
    h = (n - 1) * q
    lo = int(h)
    hi = lo + 1 if lo + 1 < n else lo
    frac = h - lo
    return v[lo] * (1.0 - frac) + v[hi] * frac


def median(values: Sequence[float]) -> float:
    return quantile(values, 0.5)


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def pstdev(values: Sequence[float]) -> float:
    """Population standard deviation (denominator N)."""
    n = len(values)
    if n == 0:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / n)


def frac_above(values: Sequence[float], threshold: float) -> float:
    if not values:
        return 0.0
    return sum(1 for x in values if x > threshold) / len(values)


def log1p_nonneg(x: float) -> float:
    """``log(1 + x)``; safe for x >= 0 (used for log token/cell counts)."""
    return math.log1p(max(0.0, x))


def top_k_mean(values: Sequence[float], k: int) -> float:
    """Mean of the ``k`` largest values (or all, if fewer than ``k``)."""
    if not values:
        return 0.0
    top = sorted(values, reverse=True)[:k]
    return sum(top) / len(top)


def unique_sorted(values: Iterable[float]) -> List[float]:
    return sorted(set(values))