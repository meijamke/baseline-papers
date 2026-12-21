from hybrid_llm.labels import deterministic_labels
from hybrid_llm.quality import SyntheticQualityScorer
from hybrid_llm.router import LogisticRouter
from hybrid_llm.routing import sweep_thresholds
from hybrid_llm.synthetic import make_default_candidates, make_synthetic_data


def _fit_router(n=200, seed=5):
    data = make_synthetic_data(n, seed=seed)
    scorer = SyntheticQualityScorer()
    queries = [e.query for e in data]
    labels = deterministic_labels(
        [scorer.quality(e.small_response, e.reference) for e in data],
        [scorer.quality(e.large_response, e.reference) for e in data],
    )
    router = LogisticRouter(seed=0).fit(queries, labels)
    return router, queries


def test_cost_advantage_is_monotone_non_increasing():
    router, queries = _fit_router()
    thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
    points = sweep_thresholds(queries, make_default_candidates(), router, thresholds)
    cost_advantages = [p.cost_advantage for p in points]
    assert cost_advantages == sorted(cost_advantages, reverse=True)


def test_extreme_thresholds_yield_all_small_and_all_large():
    router, queries = _fit_router(n=100, seed=6)
    points = sweep_thresholds(queries, make_default_candidates(), router, [-1.0, 1.0])
    assert points[0].cost_advantage == 1.0  # every sigmoid score > -1
    assert points[1].cost_advantage == 0.0  # no sigmoid score > 1


def test_mean_quality_reported_when_responses_supplied():
    router, queries = _fit_router(n=50, seed=9)
    data = make_synthetic_data(50, seed=9)
    scorer = SyntheticQualityScorer()
    points = sweep_thresholds(
        queries,
        make_default_candidates(),
        router,
        [0.5],
        small_responses=[e.small_response for e in data],
        large_responses=[e.large_response for e in data],
        references=[e.reference for e in data],
        quality_scorer=scorer,
    )
    assert points[0].mean_quality is not None
    assert 0.0 <= points[0].mean_quality <= 1.0