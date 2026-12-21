"""Seed reproducibility: identical inputs -> identical routing decisions."""

import random

from pace import (
    HashingScoreProvider,
    LoadMonitor,
    PaceRouter,
    ThresholdController,
    FillerController,
    default_endpoints,
    make_synthetic_request,
    make_synthetic_requests,
)


def test_hashing_score_provider_deterministic():
    s1 = HashingScoreProvider(seed=0)
    s2 = HashingScoreProvider(seed=0)
    for a, b in (("hello world", "hello"), ("car price", "car"), ("", "x")):
        assert s1.cache_similarity(a, b) == s2.cache_similarity(a, b)


def test_synthetic_requests_reproducible():
    a = make_synthetic_requests(50, seed=42)
    b = make_synthetic_requests(50, seed=42)
    sa = [(r.cache_score, r.retrieval_score) for r in a]
    sb = [(r.cache_score, r.retrieval_score) for r in b]
    assert sa == sb


def test_router_reproduces_same_decisions():
    def run():
        r = PaceRouter(
            load=LoadMonitor(),
            thresholds=ThresholdController(),
            filler=FillerController(),
        )
        eps = default_endpoints()
        rng = random.Random(7)
        levels = []
        for i in range(60):
            request = make_synthetic_request(rng)
            d = r.route(request, eps, now=i * 5.0)
            levels.append((d.level.value, d.endpoint, d.filler_launched))
        return levels

    assert run() == run()