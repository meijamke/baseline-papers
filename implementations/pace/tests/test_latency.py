"""Tests for the latency quantities (Eq. (1)-(4))."""

from pytest import approx

from pace import (
    Level,
    constraints_satisfied,
    coverage,
    expected_pl,
    path_latency,
    perceived_latency,
    ptfr,
)


def test_ptfr_eq1():
    assert ptfr(0.05, 0.0) == approx(0.05)
    assert ptfr(0.05, 1.5) == approx(1.55)


def test_path_latency_levels():
    assert path_latency(Level.CACHE, 0.0, 2.0) == approx(0.0)
    assert path_latency(Level.RETRIEVAL, 0.35, 2.0) == approx(0.35)
    assert path_latency(Level.LLM, 0.0, 2.0) == approx(2.0)  # uses TTFT_hat


def test_pl_eq2():
    assert perceived_latency(True, 0.4, 1.5) == approx(0.4)   # filler first
    assert perceived_latency(True, 2.0, 1.5) == approx(1.5)   # answer first
    assert perceived_latency(False, 0.4, 1.5) == approx(1.5)  # no filler


def test_coverage_eq3():
    assert coverage(0.4, 1.5) == approx(0.4)
    assert coverage(2.0, 1.5) == approx(1.5)


def test_eq4_objective_helpers():
    assert expected_pl([0.4, 0.5, 0.6]) == approx(0.5)
    assert constraints_satisfied(0.9, 100.0, 0.8, 200.0) is True
    assert constraints_satisfied(0.7, 100.0, 0.8, 200.0) is False  # quality
    assert constraints_satisfied(0.9, 250.0, 0.8, 200.0) is False  # cost
