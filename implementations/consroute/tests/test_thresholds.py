"""Threshold branching ``(tau1, tau2)`` and the per-cluster optimisers."""

import pytest

from consroute.cluster import elbow_k, kmeans
from consroute.objective import route_tier
from consroute.thresholds import BayesianOptimizer, GridSearchOptimizer


def test_route_tier_branches_to_three_tiers():
    assert route_tier(0.9, 0.3, 0.7) == "device"
    assert route_tier(0.5, 0.3, 0.7) == "edge"
    assert route_tier(0.1, 0.3, 0.7) == "cloud"


def test_route_tier_boundaries_are_inclusive():
    assert route_tier(0.7, 0.3, 0.7) == "device"  # score == tau2
    assert route_tier(0.3, 0.3, 0.7) == "edge"  # score == tau1


def test_route_tier_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        route_tier(0.5, 0.7, 0.3)


def _two_hump_objective():
    def obj(t1, t2):
        return -((t1 - 0.2) ** 2 + (t2 - 0.8) ** 2)

    return obj


def test_optimisers_find_valid_threshold_pair():
    for opt in [GridSearchOptimizer(steps=41), BayesianOptimizer(iterations=12)]:
        t1, t2, _value = opt.optimize(_two_hump_objective(), seed=0)
        assert 0.0 <= t1 <= t2 <= 1.0
        # close to the optimum (0.2, 0.8) of the quadratic surrogate
        assert abs(t1 - 0.2) < 0.15
        assert abs(t2 - 0.8) < 0.15


def test_kmeans_returns_k_clusters_with_valid_inertia():
    vectors = [[i, i * 0.5] for i in range(50)]
    assignments, inertia, centroids = kmeans(vectors, 3, seed=0)
    assert len(set(assignments)) == 3
    assert len(centroids) == 3
    assert inertia >= 0.0


def test_elbow_k_is_within_bounds():
    vectors = [[i, 0.0] for i in range(30)]
    k = elbow_k(vectors, k_max=5, seed=0)
    assert 1 <= k <= 5