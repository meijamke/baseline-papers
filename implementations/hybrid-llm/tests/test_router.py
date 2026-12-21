import pytest

from hybrid_llm.labels import deterministic_labels
from hybrid_llm.quality import SyntheticQualityScorer
from hybrid_llm.router import LogisticRouter
from hybrid_llm.synthetic import EASY_WORDS, HARD_WORDS, make_synthetic_data


def _fit_router(n=200, seed=7, epochs=400):
    data = make_synthetic_data(n, seed=seed)
    scorer = SyntheticQualityScorer()
    labels = deterministic_labels(
        [scorer.quality(e.small_response, e.reference) for e in data],
        [scorer.quality(e.large_response, e.reference) for e in data],
    )
    router = LogisticRouter(seed=0).fit(
        [e.query for e in data], labels, epochs=epochs
    )
    return router


def test_score_requires_fit():
    with pytest.raises(RuntimeError):
        LogisticRouter().score("hello")


def test_score_is_in_unit_interval():
    router = _fit_router()
    data = make_synthetic_data(20, seed=1)
    for e in data:
        s = router.score(e.query)
        assert 0.0 < s < 1.0


def test_fit_is_reproducible_with_fixed_seed():
    data = make_synthetic_data(100, seed=7)
    scorer = SyntheticQualityScorer()
    queries = [e.query for e in data]
    labels = deterministic_labels(
        [scorer.quality(e.small_response, e.reference) for e in data],
        [scorer.quality(e.large_response, e.reference) for e in data],
    )
    r1 = LogisticRouter(seed=0).fit(queries, labels)
    r2 = LogisticRouter(seed=0).fit(queries, labels)
    for q in queries[:20]:
        assert r1.score(q) == r2.score(q)


def test_router_gives_higher_score_to_easy_queries():
    router = _fit_router(n=300, seed=3, epochs=600)
    easy_score = router.score(" ".join(EASY_WORDS[:6]))
    hard_score = router.score(" ".join(HARD_WORDS[:6]))
    assert easy_score > hard_score