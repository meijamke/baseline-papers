"""End-to-end training test on synthetic offline data."""

import numpy as np

from routerdc import (
    HashingFeatureExtractor,
    RouterDC,
    best_endpoint_per_query,
    fit,
    make_synthetic_data,
)


def test_training_learns_to_route_better_than_random():
    seed = 3
    data = make_synthetic_data(n_queries=240, endpoints=("llm-a", "llm-b", "llm-c", "llm-d"),
                               n_topics=4, seed=seed)
    extractor = HashingFeatureExtractor(feature_dim=256, seed=seed)
    router = RouterDC(data.endpoints, extractor, embed_dim=32, seed=seed)

    history = fit(router, data.queries, data.scores, data.cluster_ids,
                  epochs=120, lr=2e-2, k_pos=1, k_neg=3, h=3, lam=1.0, seed=seed)

    preds = [router.route(q) for q in data.queries]
    truth = best_endpoint_per_query(data)
    accuracy = np.mean([p == t for p, t in zip(preds, truth)])

    random_baseline = 1.0 / len(data.endpoints)
    assert accuracy > random_baseline + 0.35, (
        f"accuracy {accuracy:.3f} not clearly above random {random_baseline:.3f}"
    )
    # Loss should have decreased over training.
    assert history["total"][-1] < history["total"][0]


def test_route_matches_highest_similarity_after_training():
    seed = 3
    data = make_synthetic_data(n_queries=60, seed=seed)
    router = RouterDC(data.endpoints, HashingFeatureExtractor(feature_dim=128, seed=seed),
                      embed_dim=16, seed=seed)
    fit(router, data.queries, data.scores, data.cluster_ids,
        epochs=40, lr=2e-2, k_pos=1, k_neg=3, seed=seed)
    for q in data.queries:
        sims = router.similarities([q])[0]
        assert router.route(q) == data.endpoints[int(np.argmax(sims))]