import pytest

from self_ref.confidence import ConfidenceTerms
from self_ref.models import Endpoint, LOCAL_TIER, Observation
from self_ref.router import _pick_endpoints, route, route_batch, route_local_or_cloud
from self_ref.synthetic import make_default_candidates


class _FixedProvider:
    def __init__(self, cn, un):
        self._terms = ConfidenceTerms(cn, un)

    def confidence(self, observation):
        return self._terms


def test_pick_endpoints_rejects_wrong_candidates():
    with pytest.raises(ValueError):
        _pick_endpoints([Endpoint("local", LOCAL_TIER)])


def test_confident_routes_to_local():
    d = route(
        Observation("q", "a"),
        make_default_candidates(),
        _FixedProvider(5.0, 0.0),
        route_threshold=0.5,
    )
    assert d.is_local and d.endpoint.name == "local"


def test_unconfident_routes_to_cloud():
    d = route(
        Observation("q", "a"),
        make_default_candidates(),
        _FixedProvider(0.0, 5.0),
        route_threshold=0.5,
    )
    assert d.is_cloud and d.endpoint.name == "cloud"


def test_very_unconfident_abstains():
    d = route(
        Observation("q", "a"),
        make_default_candidates(),
        _FixedProvider(-20.0, 0.0),
        route_threshold=0.5,
        abstain_threshold=0.2,
    )
    assert d.is_abstain and d.endpoint is None


def test_two_way_never_abstains():
    d = route_local_or_cloud(
        Observation("q", "a"),
        make_default_candidates(),
        _FixedProvider(-200.0, 0.0),
        threshold=0.5,
    )
    assert d.is_cloud


def test_route_batch_length():
    obs = [Observation("q", "a")] * 5
    ds = route_batch(
        obs, make_default_candidates(), _FixedProvider(0.0, 0.0), route_threshold=0.5
    )
    assert len(ds) == 5


def test_confidence_uses_exact_formula():
    # c = sigmoid(cn - un) = sigmoid(2) ≈ 0.8808 > 0.85 → local.
    d = route(
        Observation("q", "a"),
        make_default_candidates(),
        _FixedProvider(2.0, 0.0),
        route_threshold=0.85,
    )
    assert d.is_local