"""Reproducibility: a fixed seed reproduces thresholds and routing."""

from consroute.router import ConsRouteRouter
from consroute.simulator import default_endpoints, generate_samples
from consroute.types import Observation


def _observations(samples):
    return [
        Observation(query=str(i), representation=s.representation)
        for i, s in enumerate(samples)
    ]


def test_same_seed_reproduces_thresholds_and_routing():
    eps = default_endpoints()
    samples = generate_samples(eps, 200, dim=8, seed=5)
    r1 = ConsRouteRouter(eps, n_clusters=3, seed=5).fit(samples)
    r2 = ConsRouteRouter(eps, n_clusters=3, seed=5).fit(samples)
    assert r1.thresholds == r2.thresholds
    observations = _observations(samples)
    for obs in observations:
        assert r1.route(obs) == r2.route(obs)


def test_synthetic_data_is_seed_reproducible():
    eps = default_endpoints()
    a = generate_samples(eps, 150, dim=8, seed=9)
    b = generate_samples(eps, 150, dim=8, seed=9)
    assert a == b
    c = generate_samples(eps, 150, dim=8, seed=10)
    assert a != c


def test_inference_is_deterministic():
    eps = default_endpoints()
    samples = generate_samples(eps, 150, dim=8, seed=13)
    router = ConsRouteRouter(eps, n_clusters=3, seed=13).fit(samples)
    obs = _observations(samples)[0]
    assert router.route(obs) == router.route(obs)