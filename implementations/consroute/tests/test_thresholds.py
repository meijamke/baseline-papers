"""Threshold branching ``(tau1, tau2)`` and the per-cluster optimisers.

``tau1`` is the DLM/device gate and ``tau2`` the ELM/edge gate, with
``tau1 > tau2`` and *strict* ``>`` boundaries (paper Algorithm 1).
"""

import pytest

from consroute.cluster import elbow_k, kmeans
from consroute.objective import route_tier
from consroute.thresholds import BayesianOptimizer, GridSearchOptimizer


def test_route_tier_branches_to_three_tiers():
    # tau1 = 0.7 (device gate) > tau2 = 0.3 (edge gate)
    assert route_tier(0.9, 0.7, 0.3) == "device"  # score > tau1
    assert route_tier(0.5, 0.7, 0.3) == "edge"    # tau2 < score <= tau1
    assert route_tier(0.1, 0.7, 0.3) == "cloud"   # score <= tau2


def test_route_tier_boundaries_are_strict():
    assert route_tier(0.7, 0.7, 0.3) == "edge"   # score == tau1 -> NOT device
    assert route_tier(0.3, 0.7, 0.3) == "cloud"  # score == tau2 -> NOT edge


def test_route_tier_rejects_non_strictly_ordered_thresholds():
    with pytest.raises(ValueError):
        route_tier(0.5, 0.3, 0.7)  # tau1 < tau2 (inverted)
    with pytest.raises(ValueError):
        route_tier(0.5, 0.5, 0.5)  # tau1 == tau2


def _two_hump_objective():
    # Optimum at (t1=0.8, t2=0.2), which lies inside the valid triangle
    # ``0 <= t2 < t1 <= 1``.
    def obj(t1, t2):
        return -((t1 - 0.8) ** 2 + (t2 - 0.2) ** 2)

    return obj


def test_optimisers_find_valid_threshold_pair():
    for opt in [GridSearchOptimizer(steps=41), BayesianOptimizer(iterations=12)]:
        t1, t2, _value = opt.optimize(_two_hump_objective(), seed=0)
        assert 0.0 <= t2 < t1 <= 1.0
        # close to the optimum (0.8, 0.2) of the quadratic surrogate
        assert abs(t1 - 0.8) < 0.15
        assert abs(t2 - 0.2) < 0.15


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
