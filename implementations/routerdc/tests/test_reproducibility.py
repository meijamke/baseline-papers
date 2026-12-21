"""Reproducibility tests: a fixed seed must reproduce the same decisions."""

import numpy as np

from routerdc import HashingFeatureExtractor, RouterDC, fit, make_synthetic_data


def _trained(seed):
    data = make_synthetic_data(n_queries=90, seed=seed)
    extractor = HashingFeatureExtractor(feature_dim=256, seed=seed)
    router = RouterDC(data.endpoints, extractor, embed_dim=32, seed=seed)
    fit(router, data.queries, data.scores, data.cluster_ids,
        epochs=30, lr=2e-2, k_pos=1, k_neg=3, seed=seed)
    return router, data


def test_training_is_reproducible():
    r1, data1 = _trained(11)
    r2, data2 = _trained(11)

    assert data1.queries == data2.queries
    assert np.array_equal(data1.scores, data2.scores)
    assert np.array_equal(r1.W, r2.W)
    assert np.array_equal(r1.K, r2.K)

    for q in data1.queries:
        assert r1.route(q) == r2.route(q)


def test_different_seed_gives_different_initialisation():
    extractor = HashingFeatureExtractor(feature_dim=16, seed=0)
    a = RouterDC(["x", "y"], extractor, embed_dim=8, seed=0)
    b = RouterDC(["x", "y"], extractor, embed_dim=8, seed=1)
    assert not np.array_equal(a.W, b.W)


def test_synthetic_data_is_reproducible():
    d1 = make_synthetic_data(n_queries=40, seed=5)
    d2 = make_synthetic_data(n_queries=40, seed=5)
    assert d1.queries == d2.queries
    assert np.array_equal(d1.scores, d2.scores)
    assert np.array_equal(d1.cluster_ids, d2.cluster_ids)