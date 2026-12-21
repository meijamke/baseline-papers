import pytest

from hybrid_llm.models import Observation
from hybrid_llm.routing import route, route_batch
from hybrid_llm.synthetic import make_default_candidates


class _FixedRouter:
    def __init__(self, value):
        self.value = value

    def score(self, query):
        return self.value


def test_score_above_threshold_routes_to_small():
    candidates = make_default_candidates()
    decision = route(Observation("q"), candidates, _FixedRouter(0.7), 0.5)
    assert decision.routed_to_small
    assert decision.endpoint.tier == "small"


def test_score_below_threshold_routes_to_large():
    candidates = make_default_candidates()
    decision = route(Observation("q"), candidates, _FixedRouter(0.3), 0.5)
    assert not decision.routed_to_small
    assert decision.endpoint.tier == "large"


def test_score_equal_to_threshold_routes_to_large():
    # "higher than the threshold" (§4.5) => equality is NOT small.
    candidates = make_default_candidates()
    decision = route(Observation("q"), candidates, _FixedRouter(0.5), 0.5)
    assert decision.endpoint.tier == "large"


def test_accepts_plain_string_observation():
    candidates = make_default_candidates()
    decision = route("q", candidates, _FixedRouter(0.99), 0.5)
    assert decision.endpoint.tier == "small"


def test_requires_exactly_one_small_and_one_large():
    only_small = make_default_candidates()[:1]
    with pytest.raises(ValueError):
        route("q", only_small, _FixedRouter(0.9), 0.5)


def test_route_batch_matches_single_route():
    candidates = make_default_candidates()
    batch = route_batch(["a", "b", "c"], candidates, _FixedRouter(0.9), 0.5)
    assert [d.endpoint.name for d in batch] == ["small", "small", "small"]
    assert [d.score for d in batch] == [0.9, 0.9, 0.9]