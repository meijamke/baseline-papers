import numpy as np

from babr.models import CalLogit, IsotonicRegressor, LogisticRegressor, RidgeRegressor
from babr.synthetic import make_calibration


def test_logistic_separable():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(float)
    lr = LogisticRegressor(C=1.0).fit(X, y)
    p = lr.predict_proba(X)
    assert np.all((p >= 0.0) & (p <= 1.0))
    assert float(((p > 0.5) == (y == 1.0)).mean()) > 0.9


def test_isotonic_non_decreasing():
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    y = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3])
    iso = IsotonicRegressor().fit(x, y)
    pred = iso.predict(x)
    assert np.all(np.diff(pred) >= -1e-12)
    assert pred.min() >= 0.0 and pred.max() <= 1.0


def test_ridge_constant_target():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    y = np.full(50, 7.0)
    r = RidgeRegressor(alpha=1.0).fit(X, y)
    assert np.allclose(r.predict(X), 7.0, atol=1e-9)


def test_ridge_recovers_linear_target():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(500, 3))
    coef = np.array([1.5, -2.0, 0.5])
    y = X @ coef + 3.0
    r = RidgeRegressor(alpha=0.01).fit(X, y)
    pred = r.predict(X)
    assert np.corrcoef(pred, y)[0, 1] > 0.999


def test_calogit_predict_in_unit_interval():
    frame = make_calibration(200, seed=0)
    cl = CalLogit(["qlen", "conf_3B", "u_3B", "entropy_3B", "margin_3B"]).fit(frame, "wrong_3B")
    p = cl.predict(frame)
    assert np.all(p >= 1e-6) and np.all(p <= 1.0 - 1e-6)


def test_calogit_degenerate_constant():
    frame = make_calibration(20, seed=0)
    frame = frame.with_column("wrong_const", np.zeros(len(frame)))
    cl = CalLogit(["qlen"]).fit(frame, "wrong_const")
    assert np.allclose(cl.predict(frame), 1e-6, atol=1e-9)
