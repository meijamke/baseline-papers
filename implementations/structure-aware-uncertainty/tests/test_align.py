"""Tests for align.py (unsupervised percentile alignment + threshold selection)."""

from structure_aware_uncertainty import (
    Alignment,
    build_reference,
    ecdf,
    select_threshold,
)


def test_ecdf_basic():
    ref = sorted([1.0, 2.0, 3.0, 4.0])
    assert ecdf(ref, 0.0) == 0.0
    assert ecdf(ref, 2.0) == 0.5
    assert ecdf(ref, 4.0) == 1.0
    assert ecdf(ref, 2.5) == 0.5  # strictly between 2 and 3


def test_alignment_preserves_order_and_stays_in_range():
    func = build_reference([[float(j)] for j in range(20)])
    agent_vals = [float(j * 2) for j in range(10)]
    agent = build_reference([[v] for v in agent_vals])
    a = Alignment(func, agent)
    aligned = [a.align([v])[0] for v in agent_vals]
    assert aligned == sorted(aligned)  # monotone (order-preserving)
    assert min(aligned) >= 0.0
    assert max(aligned) <= 19.0


def test_alignment_maps_agent_scale_onto_function_scale():
    # agent scale is [0, 10]; function scale is [100, 110]. The mapping must be
    # monotone and stay within the function-level range (boundary percentiles
    # follow the inclusive ECDF, so min maps near — not exactly — the minimum).
    func = build_reference([[100.0 + j] for j in range(11)])
    agent = build_reference([[float(j)] for j in range(11)])
    a = Alignment(func, agent)
    lo = a.align([0.0])[0]
    hi = a.align([10.0])[0]
    assert 100.0 <= lo <= 110.0
    assert 100.0 <= hi <= 110.0
    assert lo < hi


def test_select_threshold_is_top_fraction_quantile():
    risks = [float(i) / 10.0 for i in range(1, 11)]  # 0.1 .. 1.0
    t = select_threshold(risks, 0.25)  # 75th percentile, type-7
    # h = 9 * 0.75 = 6.75 -> v[6] + 0.75*(v[7]-v[6]) = 0.7 + 0.075
    assert abs(t - 0.775) < 1e-9


def test_select_threshold_empty_returns_one():
    assert select_threshold([], 0.25) == 1.0