"""Cost-model tests: exact fixed-reference-price arithmetic and S_cost."""

import pytest

from routeweaver.cost import call_cost, s_cost, trajectory_cost
from routeweaver.workers import C_REF


def test_call_cost_worker_1():
    assert call_cost("worker_1", 1_000_000, 0) == pytest.approx(0.02)
    assert call_cost("worker_1", 0, 1_000_000) == pytest.approx(0.05)


def test_call_cost_mixed():
    assert call_cost("worker_3", 1_000_000, 1_000_000) == pytest.approx(0.10 + 0.30)
    assert call_cost("worker_4", 500_000, 500_000) == pytest.approx(
        (0.119 + 0.20) / 2.0
    )


def test_call_cost_unknown_worker():
    with pytest.raises(ValueError):
        call_cost("worker_42", 1, 1)


def test_trajectory_cost():
    total, details = trajectory_cost(
        [("worker_1", 1_000_000, 0), ("worker_3", 0, 1_000_000)]
    )
    assert total == pytest.approx(0.02 + 0.30)
    assert len(details) == 2
    assert details[0]["usd"] == pytest.approx(0.02)


def test_s_cost_shape():
    assert s_cost(0.0) == pytest.approx(1.0)
    assert s_cost(C_REF) == pytest.approx(0.5)
    # Monotone decreasing in (0, 1].
    assert 0.0 < s_cost(10 * C_REF) < 0.5


def test_s_cost_refuses_to_invent_reference():
    with pytest.raises(ValueError):
        s_cost(1.0, reference=0.0)