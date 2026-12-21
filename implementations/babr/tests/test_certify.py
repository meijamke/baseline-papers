import numpy as np

from babr.certify import (
    beta_ppf,
    betai,
    counts,
    cp_certificate,
    cp_lower,
    cp_upper,
    tune_delta_split,
)


def test_beta_ppf_self_consistent():
    # betai(beta_ppf(a,b,p)) == p for integer params used by Clopper-Pearson
    for a in (1, 2, 3, 5, 10):
        for b in (1, 2, 3, 5, 10, 50):
            for p in (0.01, 0.05, 0.5, 0.95, 0.99):
                q = beta_ppf(a, b, p)
                assert abs(betai(a, b, q) - p) < 1e-12


def test_cp_upper_known_value():
    # beta.ppf(0.95, 31, 970) == 0.040472237280866... (cross-checked vs scipy)
    assert abs(cp_upper(30, 1000, 0.05) - 0.040472237280866) < 1e-9


def test_cp_lower_known_value():
    # beta.ppf(0.05, 500, 501) == 0.473517731235691... (cross-checked vs scipy)
    assert abs(cp_lower(500, 1000, 0.05) - 0.473517731235691) < 1e-9


def test_cp_bounds_bracket_point_estimate():
    # risk: K=30 of M=1000 -> r_hat = 0.03 inside [0, U]
    U = cp_upper(30, 1000, 0.05)
    assert 0.03 <= U <= 1.0
    # coverage: M=500 of n=1000 -> q_hat = 0.5 above L
    L = cp_lower(500, 1000, 0.05)
    assert 0.0 <= L <= 0.5


def test_counts():
    sim = {
        "A": np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 1], dtype=bool),
        "W": np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], dtype=bool),
    }
    c = counts(sim)
    assert c["n"] == 10
    assert c["M"] == 8
    assert c["K"] == 2
    assert c["N0"] == 2
    assert c["N1"] == 6
    assert c["N2"] == 2


def test_tune_delta_split_sums_to_delta():
    dr, dc = tune_delta_split({"M": 500, "K": 20, "n": 1000}, 0.10, 0.5, 0.10)
    assert abs((dr + dc) - 0.10) < 1e-9
    assert dr > 0 and dc > 0


def test_cp_certificate_fails_when_no_commits():
    cp = cp_certificate({"M": 0, "K": 0, "n": 100}, 0.10, 0.5, 0.05, 0.05)
    assert cp["cert_pass"] is False
    assert cp["risk_upper"] == 1.0
    assert cp["coverage_lower"] == 0.0
