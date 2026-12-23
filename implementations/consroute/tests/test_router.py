"""Tier selection: the router maps ``(score, tau1, tau2)`` to an endpoint."""

from consroute.encoder import HiddenStateRepresenter
from consroute.objective import UtilityScorer, route_tier
from consroute.router import ConsRouteRouter, _ClusterModel
from consroute.simulator import default_endpoints, generate_samples
from consroute.thresholds import GridSearchOptimizer
from consroute.types import TIER_ORDER, Observation, TierOutcome, TrainingSample


class _FixedPredictor:
    def __init__(self, score):
        self.score = score
        self._fitted = True

    def predict(self, rep):
        return self.score

    def predict_many(self, reps):
        return [self.score] * len(reps)


def _stub_router(tau1, tau2, score):
    endpoints = default_endpoints()
    r = ConsRouteRouter(endpoints, n_clusters=1, seed=0)
    r.representer = HiddenStateRepresenter(1)
    r.predictor = _FixedPredictor(score)
    r._clusters = [_ClusterModel(centroid=(0.0,), tau1=tau1, tau2=tau2)]
    r._fitted = True
    return r


def test_tier_selection_device_edge_cloud():
    obs = Observation(query="q", representation=[0.0])
    assert _stub_router(0.7, 0.3, 0.9).route(obs).tier == "device"
    assert _stub_router(0.7, 0.3, 0.5).route(obs).tier == "edge"
    assert _stub_router(0.7, 0.3, 0.1).route(obs).tier == "cloud"


def test_route_returns_matching_endpoint():
    eps = default_endpoints()
    obs = Observation(query="q", representation=[0.0])
    dec = _stub_router(0.7, 0.3, 0.9).route(obs)
    assert dec.endpoint is not None
    assert dec.endpoint.tier == dec.tier
    assert dec.endpoint.name in {e.name for e in eps}


def test_fitted_router_routes_all_samples_to_known_endpoints():
    eps = default_endpoints()
    samples = generate_samples(eps, 300, dim=8, seed=7)
    router = ConsRouteRouter(eps, n_clusters=3, seed=7).fit(samples)
    observations = [
        Observation(query=str(i), representation=s.representation)
        for i, s in enumerate(samples)
    ]
    names = {e.name for e in eps}
    for dec in router.route_batch(observations):
        assert dec.endpoint.name in names
        assert dec.tier in TIER_ORDER
        assert dec.endpoint.tier == dec.tier


def test_route_is_consistent_with_branch_function():
    eps = default_endpoints()
    samples = generate_samples(eps, 200, dim=8, seed=11)
    router = ConsRouteRouter(eps, n_clusters=3, seed=11).fit(samples)
    for i, s in enumerate(samples):
        obs = Observation(query=str(i), representation=s.representation)
        dec = router.route(obs)
        assert dec.tier == route_tier(dec.consistency, dec.thresholds[0], dec.thresholds[1])
        assert dec.thresholds[0] > dec.thresholds[1]


def test_route_requires_fit():
    eps = default_endpoints()
    r = ConsRouteRouter(eps, n_clusters=1, seed=0)
    try:
        r.route(Observation(query="q", representation=[0.0]))
    except RuntimeError:
        return
    raise AssertionError("route() before fit() should raise RuntimeError")


def test_online_refresh_is_valid_and_deterministic():
    eps = default_endpoints()
    samples = generate_samples(eps, 250, dim=8, seed=7)
    new_batch = generate_samples(eps, 120, dim=8, seed=77)
    r1 = ConsRouteRouter(eps, n_clusters=3, seed=7).fit(samples)
    r2 = ConsRouteRouter(eps, n_clusters=3, seed=7).fit(samples)

    a = r1.refresh_thresholds(new_batch)
    b = r2.refresh_thresholds(new_batch)
    assert a == b
    for t1, t2 in a:
        assert 0.0 <= t2 < t1 <= 1.0
    # routing after the refresh stays consistent with the branch function
    for i, s in enumerate(new_batch):
        dec = r1.route(Observation(query=str(i), representation=s.representation))
        assert dec.tier == route_tier(dec.consistency, dec.thresholds[0], dec.thresholds[1])


def test_online_refresh_moves_threshold_for_shifted_feedback():
    # White-box: the single cluster's gate starts at tau1=1.0 (routes a 0.95
    # score to edge); a batch of easy queries, where device is the uniquely
    # optimal tier, must move tau1 down below 0.95 to admit device.
    eps = default_endpoints()
    router = ConsRouteRouter(
        eps, n_clusters=1, seed=0, optimizer=GridSearchOptimizer(steps=11)
    )
    router.representer = HiddenStateRepresenter(1)
    router.predictor = _FixedPredictor(0.95)
    router.scorer = UtilityScorer.from_endpoints(eps, reference_tokens=128)
    router._clusters = [_ClusterModel(centroid=(0.0,), tau1=1.0, tau2=0.9)]
    router._fitted = True

    outcomes = {
        "device": TierOutcome(0.95, 84.0, 128, 1.0),
        "edge": TierOutcome(0.70, 346.0, 128, 7.0),
        "cloud": TierOutcome(0.95, 860.0, 128, 37.0),
    }
    easy = [TrainingSample(representation=(0.0,), consistency=0.95, outcomes=outcomes)]

    (tau1, tau2), = router.refresh_thresholds(easy)
    assert 0.0 <= tau2 < tau1 <= 1.0
    assert tau1 < 1.0  # device gate lowered to admit the 0.95 score