import numpy as np
import pytest

from adp_ht.reward import HybridRewardModel
from adp_ht.synthetic import make_endpoints, make_history


def test_solve_probability_in_unit_interval():
    model = HybridRewardModel()
    model.fit(make_history(make_endpoints(), n_tasks=200, seed=1))
    x = np.array([0.1, -0.2, 0.3, 0.5])
    for eid in ("small", "medium", "large"):
        p = model.solve_probability(x, eid)
        assert 0.0 <= p <= 1.0


def test_fit_orders_endpoints_by_capability():
    # synthetic data gives expensive endpoints a higher solve rate; the fitted
    # per-endpoint adjustment should reflect that ordering
    model = HybridRewardModel()
    model.fit(make_history(make_endpoints(), n_tasks=5000, seed=7))
    x = np.zeros(4)  # neutral difficulty
    p_small = model.solve_probability(x, "small")
    p_large = model.solve_probability(x, "large")
    assert p_large > p_small


def test_ucb_bonus_prefers_unpulled_endpoint():
    model = HybridRewardModel()
    model.fit(make_history(make_endpoints(), n_tasks=500, seed=3))
    x = np.zeros(4)
    for _ in range(40):
        model.update("large", x, True)
    # exploration bonus = ucb_score - point estimate; the never-pulled "small"
    # endpoint keeps a larger bonus than the heavily-pulled "large" one
    bonus_large = model.ucb_score(x, "large") - model.solve_probability(x, "large")
    bonus_small = model.ucb_score(x, "small") - model.solve_probability(x, "small")
    assert bonus_small > bonus_large


def test_ucb_at_least_point_estimate():
    model = HybridRewardModel()
    model.fit(make_history(make_endpoints(), n_tasks=200, seed=4))
    x = np.zeros(4)
    assert model.ucb_score(x, "large") >= model.solve_probability(x, "large")
