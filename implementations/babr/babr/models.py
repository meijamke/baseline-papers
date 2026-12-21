"""Pure-NumPy regressors used by BABR.

The official code uses scikit-learn's ``LogisticRegression`` + ``IsotonicRegression``
for the commit-risk predictors and a ``StandardScaler`` + ``Ridge`` pipeline for
the continuation-value regressors.  To keep this reference implementation
dependency-free beyond NumPy, the same estimators are re-implemented here in
closed form (the shapes and semantics match, with the hyper-parameters the
official code uses: L2 logistic, isotonic calibration clipped to [1e-6, 1-1e-6],
and ridge ``alpha=1.0`` on standardized features).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------- #
# L2-regularized logistic regression (Newton, features standardized)
# --------------------------------------------------------------------------- #
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


class LogisticRegressor:
    """Binary L2-logistic regression fitted by a few Newton steps.

    ``C`` follows scikit-learn's convention (inverse penalty strength).
    """

    def __init__(self, C: float = 1.0, max_iter: int = 200, tol: float = 1e-7):
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < EPS] = 1.0
        Xs = (X - mean) / std
        Xa = np.hstack([Xs, np.ones((n, 1))])
        w = np.zeros(d + 1)
        lam = 1.0 / self.C
        reg = np.ones(d + 1)
        reg[-1] = 0.0                      # no penalty on the intercept
        for _ in range(self.max_iter):
            p = _sigmoid(Xa @ w)
            g = Xa.T @ (p - y) + lam * reg * w
            W = p * (1.0 - p) + EPS
            H = (Xa * W[:, None]).T @ Xa
            H += lam * np.diag(reg)
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H, g, rcond=None)[0]
            w = w - step
            if float(np.max(np.abs(step))) < self.tol:
                break
        self.mean_ = mean
        self.std_ = std
        self.coef_ = w[:-1]
        self.intercept_ = w[-1]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        Xs = (X - self.mean_) / self.std_
        return _sigmoid(Xs @ self.coef_ + self.intercept_)


# --------------------------------------------------------------------------- #
# Isotonic (non-decreasing) least-squares regression via Pool Adjacent Violators
# --------------------------------------------------------------------------- #
class IsotonicRegressor:
    """Monotone step regressor fit/apply via the PAV algorithm."""

    def __init__(self, y_min: float = 0.0, y_max: float = 1.0):
        self.y_min = float(y_min)
        self.y_max = float(y_max)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "IsotonicRegressor":
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        order = np.argsort(x, kind="stable")
        xs, ys = x[order], y[order]
        # PAV blocks stored as (sum_x, sum_y, count)
        blocks: List[List[float]] = []
        for xi, yi in zip(xs, ys):
            blocks.append([float(xi), float(yi), 1.0])
        i = 0
        while i < len(blocks) - 1:
            mu_i = blocks[i][1] / blocks[i][2]
            mu_j = blocks[i + 1][1] / blocks[i + 1][2]
            if mu_i <= mu_j:
                i += 1
            else:
                merged = [blocks[i][0] + blocks[i + 1][0],
                          blocks[i][1] + blocks[i + 1][1],
                          blocks[i][2] + blocks[i + 1][2]]
                blocks[i:i + 2] = [merged]
                i = max(i - 1, 0)
        self.x_ = np.array([b[0] / b[2] for b in blocks])
        self.y_ = np.array([b[1] / b[2] for b in blocks])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).ravel()
        out = np.interp(x, self.x_, self.y_, left=self.y_[0], right=self.y_[-1])
        return np.clip(out, self.y_min, self.y_max)


# --------------------------------------------------------------------------- #
# Standardized ridge regression (scikit-learn pipeline equivalent)
# --------------------------------------------------------------------------- #
class RidgeRegressor:
    """``StandardScaler()`` + ``Ridge(alpha=1.0)`` with a centered intercept."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < EPS] = 1.0
        self.std_ = std
        Xs = (X - self.mean_) / self.std_
        ymean = float(y.mean())
        yc = y - ymean
        d = Xs.shape[1]
        A = Xs.T @ Xs + self.alpha * np.eye(d)
        b = Xs.T @ yc
        try:
            self.coef_ = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            self.coef_ = np.linalg.lstsq(A, b, rcond=None)[0]
        # prediction is centered+standardized on X, centered on y:
        #   y_hat = ymean + Xs @ coef  =>  intercept_ = ymean
        self.intercept_ = ymean
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        Xs = (X - self.mean_) / self.std_
        return Xs @ self.coef_ + self.intercept_


# --------------------------------------------------------------------------- #
# Calibrated logistic commit-risk predictor
# --------------------------------------------------------------------------- #
class CalLogit:
    """L2-logistic on the legal features followed by isotonic calibration.

    Both stages are fit on the training split only.  A degenerate label column
    (all-zero or all-one) falls back to a clipped constant predictor.
    """

    def __init__(self, feats: List[str], C: float = 1.0):
        self.feats = list(feats)
        self.C = float(C)

    def fit(self, frame, target: str) -> "CalLogit":
        X = frame.matrix(self.feats)
        y = frame[target].astype(float)
        if float(y.min()) == float(y.max()):
            self.const_ = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
            return self
        self.const_ = None
        self.lr_ = LogisticRegressor(C=self.C).fit(X, y)
        raw = self.lr_.predict_proba(X)
        self.iso_ = IsotonicRegressor().fit(raw, y)
        return self

    def predict(self, frame) -> np.ndarray:
        if self.const_ is not None:
            return np.full(len(frame), self.const_)
        raw = self.lr_.predict_proba(frame.matrix(self.feats))
        return np.clip(self.iso_.predict(raw), 1e-6, 1.0 - 1e-6)