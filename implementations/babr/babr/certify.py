"""Finite-sample certification of a frozen policy.

The certificate is the exact one-sided **Clopper–Pearson** binomial interval,
computed with the regularized incomplete beta function (implemented here in pure
NumPy/`math` so the package needs no SciPy)::

    risk upper     U = Beta_{1-delta_r}(K+1, M-K)     (K wrong commits of M)
    coverage lower L = Beta_{delta_c}(M, n-M+1)        (M commits of n)

The two confidence budgets ``(delta_r, delta_c)`` are tuned on ``D_opt`` to
maximize the bottleneck slack (the smaller of ``alpha - U`` and ``L - kappa``),
summing to the total budget ``delta``.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------- #
# Regularized incomplete beta function and its inverse (Clopper-Pearson needs
# the beta quantile).  All parameters used here satisfy a >= 1 and b >= 1.
# --------------------------------------------------------------------------- #
def _ln_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    max_it = 200
    fpmin = 1e-300
    eps = 3e-14
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(-_ln_beta(a, b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_ppf(a: float, b: float, p: float) -> float:
    """Inverse of ``betai`` (the beta quantile), by bisection."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if betai(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- #
# Outcome counts
# --------------------------------------------------------------------------- #
def counts(sim: dict) -> dict:
    """``{N0, N1, N2, n, M, K}`` from a simulation: N0 defer, N1 commit-correct,
    N2 commit-wrong; ``M = N1+N2`` commits, ``K = N2`` wrong commits."""
    A = np.asarray(sim["A"], dtype=bool)
    W = np.asarray(sim["W"], dtype=bool)
    n = int(len(A))
    M = int(A.sum())
    K = int(W.sum())
    N1 = int((A & ~W).sum())
    N2 = K
    N0 = n - M
    return {"N0": N0, "N1": N1, "N2": N2, "n": n, "M": M, "K": K}


# --------------------------------------------------------------------------- #
# Clopper-Pearson one-sided bounds
# --------------------------------------------------------------------------- #
def cp_upper(x: int, m: int, delta: float) -> float:
    if m == 0:
        return 1.0
    if x == m:
        return 1.0
    return float(beta_ppf(x + 1, m - x, 1.0 - delta))


def cp_lower(x: int, m: int, delta: float) -> float:
    if m == 0:
        return 0.0
    if x == 0:
        return 0.0
    return float(beta_ppf(x, m - x + 1, delta))


def cp_certificate(cnt: dict, alpha: float, kappa: float,
                   delta_r: float, delta_c: float) -> dict:
    """CP risk-upper <= alpha AND coverage-lower >= kappa.  M == 0 -> fail."""
    M, K, n = cnt["M"], cnt["K"], cnt["n"]
    if M == 0:
        return {"cert_pass": False, "risk_upper": 1.0, "coverage_lower": 0.0,
                "delta_r": delta_r, "delta_c": delta_c}
    U = cp_upper(K, M, delta_r)
    L = cp_lower(M, n, delta_c)
    return {"cert_pass": bool(U <= alpha and L >= kappa),
            "risk_upper": U, "coverage_lower": L,
            "delta_r": delta_r, "delta_c": delta_c}


def tune_delta_split(cnt_opt: dict, alpha: float, kappa: float, delta: float) -> Tuple[float, float]:
    """Pick ``(delta_r, delta_c)`` on ``D_opt`` maximizing the bottleneck slack
    ``min(alpha - U, L - kappa)``, with ``delta_r + delta_c = delta``."""
    best: Tuple[float, float] | None = None
    best_score = -np.inf
    M, K, n = cnt_opt["M"], cnt_opt["K"], cnt_opt["n"]
    for frac in np.arange(0.1, 0.95, 0.1):
        dr = round(float(frac) * delta, 6)
        dc = round(delta - dr, 6)
        if M == 0:
            score = -np.inf
        else:
            score = min(alpha - cp_upper(K, M, dr), cp_lower(M, n, dc) - kappa)
        if score > best_score:
            best_score, best = score, (dr, dc)
    return best