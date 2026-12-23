"""Per-cluster threshold learning via Bayesian optimisation (and grid fallback).

For each cluster the paper learns ``(tau1, tau2)`` with Bayesian optimisation,
maximising ``U = lam1*Acc - lam2*Latency - lam3*Cost``.  The same optimisers are
reused by :meth:`consroute.router.ConsRouteRouter.refresh_thresholds` for the
paper's online incremental BO updates (Algorithm 2); the offline-only case just
calls them once per cluster during ``fit``.

Two deterministic optimisers over the valid triangle ``0 <= tau2 < tau1 <= 1``
(``tau1`` is the DLM/device gate, ``tau2 > 0`` the ELM/edge gate, so ``tau1 >
tau2`` strictly; the diagonal is excluded):

* :class:`GridSearchOptimizer` — exhaustive grid (baseline, trivially
  reproducible);
* :class:`BayesianOptimizer` — a Gaussian-process surrogate (RBF kernel) with
  Expected-Improvement acquisition over the same candidate grid.

Both are deterministic given their inputs (the seed is accepted for API
parity and reproducibility bookkeeping).
"""

from __future__ import annotations

import math
from typing import Callable, List, Sequence, Tuple

PolicyObjectiveFn = Callable[[float, float], float]


def _candidate_grid(steps: int = 21) -> List[Tuple[float, float]]:
    vals = [i / (steps - 1) for i in range(steps)]
    return [(t1, t2) for t1 in vals for t2 in vals if t1 > t2]


class GridSearchOptimizer:
    """Exhaustive grid search over ``(tau1, tau2)``."""

    def __init__(self, steps: int = 101) -> None:
        self.steps = steps

    def optimize(
        self, objective: PolicyObjectiveFn, seed: int = 0
    ) -> Tuple[float, float, float]:
        best = None
        for tau1, tau2 in _candidate_grid(self.steps):
            value = objective(tau1, tau2)
            if best is None or value > best[2]:
                best = (tau1, tau2, value)
        return best


class _GaussianProcess:
    """Tiny RBF GP with Gaussian-noise observations (pure Python)."""

    def __init__(self, lengthscale: float = 0.25, sigma_f: float = 1.0,
                 noise: float = 1e-6) -> None:
        self.lengthscale = lengthscale
        self.sigma_f = sigma_f
        self.noise = noise
        self._X: List[Tuple[float, float]] = []
        self._K_inv: List[List[float]] = []
        self._alpha: List[float] = []  # K^{-1} y

    def _k(self, a, b) -> float:
        d2 = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
        return self.sigma_f ** 2 * math.exp(-d2 / (2.0 * self.lengthscale ** 2))

    def fit(self, X: Sequence[Tuple[float, float]], y: Sequence[float]) -> None:
        n = len(X)
        self._X = list(X)
        K = [[self._k(X[i], X[j]) for j in range(n)] for i in range(n)]
        for i in range(n):
            K[i][i] += self.noise
        self._K_inv = _invert(K)
        self._alpha = [sum(self._K_inv[i][j] * y[j] for j in range(n)) for i in range(n)]

    def predict(self, x: Tuple[float, float]) -> Tuple[float, float]:
        n = len(self._X)
        k_star = [self._k(x, self._X[j]) for j in range(n)]
        mean = sum(k_star[j] * self._alpha[j] for j in range(n))
        # var = k(x,x) - k_star^T K_inv k_star
        kk = self._k(x, x)
        for i in range(n):
            for j in range(n):
                kk -= k_star[i] * self._K_inv[i][j] * k_star[j]
        return mean, max(kk, 1e-12)


def _invert(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    """Gauss-Jordan inversion with partial pivoting (n is small here)."""
    n = len(matrix)
    a = [[float(matrix[i][j]) for j in range(n)] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-14:
            raise ValueError("singular matrix in GP inversion")
        a[col], a[pivot] = a[pivot], a[col]
        pv = a[col][col]
        for j in range(2 * n):
            a[col][j] /= pv
        for r in range(n):
            if r != col and abs(a[r][col]) > 1e-14:
                factor = a[r][col]
                for j in range(2 * n):
                    a[r][j] -= factor * a[col][j]
    return [row[n:] for row in a]


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _normal_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _expected_improvement(mean: float, var: float, best: float, xi: float = 0.01) -> float:
    sigma = math.sqrt(var)
    if sigma < 1e-12:
        return max(0.0, mean - best)
    z = (mean - best - xi) / sigma
    return (mean - best - xi) * _normal_cdf(z) + sigma * _normal_pdf(z)


class BayesianOptimizer:
    """GP + Expected-Improvement Bayesian optimisation over the valid triangle."""

    def __init__(self, iterations: int = 15, grid_steps: int = 21,
                 lengthscale: float = 0.25, xi: float = 0.01) -> None:
        self.iterations = iterations
        self.grid_steps = grid_steps
        self.lengthscale = lengthscale
        self.xi = xi

    def optimize(
        self, objective: PolicyObjectiveFn, seed: int = 0
    ) -> Tuple[float, float, float]:
        candidates = _candidate_grid(self.grid_steps)
        # Initial observations: interior points of the valid triangle
        # ``0 <= tau2 < tau1 <= 1`` (mirroring corners + centre of the old
        # upper triangle).
        initials = [(0.5, 0.0), (1.0, 0.0), (0.5, 0.25), (0.25, 0.0), (1.0, 0.5), (0.75, 0.25)]
        observed_x: List[Tuple[float, float]] = []
        observed_y: List[float] = []
        best = None
        for x in initials:
            y = objective(x[0], x[1])
            observed_x.append(x)
            observed_y.append(y)
            if best is None or y > best[2]:
                best = (x[0], x[1], y)

        for _ in range(self.iterations):
            gp = _GaussianProcess(lengthscale=self.lengthscale)
            gp.fit(observed_x, observed_y)
            best_y = best[2]
            chosen, chosen_ei = None, -1.0
            for x in candidates:
                if x in observed_x:
                    continue
                mean, var = gp.predict(x)
                ei = _expected_improvement(mean, var, best_y, self.xi)
                if ei > chosen_ei:
                    chosen, chosen_ei = x, ei
            if chosen is None:
                break
            y = objective(chosen[0], chosen[1])
            observed_x.append(chosen)
            observed_y.append(y)
            if y > best[2]:
                best = (chosen[0], chosen[1], y)
        return best