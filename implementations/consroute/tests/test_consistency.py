"""Consistency sub-score ``S_hat(x)``: the lightweight MLP ``f_theta``."""

import math

from consroute.encoder import fit_normalizer
from consroute.predictor import MLPConsistencyPredictor
from consroute.simulator import default_endpoints, generate_samples


def _pearson(a, b):
    n = len(a)
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    cov = sum((a[i] - mean_a) * (b[i] - mean_b) for i in range(n)) / n
    sa = math.sqrt(sum((x - mean_a) ** 2 for x in a) / n)
    sb = math.sqrt(sum((x - mean_b) ** 2 for x in b) / n)
    return cov / (sa * sb)


def test_consistency_score_is_unit_interval():
    eps = default_endpoints()
    samples = generate_samples(eps, 200, dim=8, seed=3)
    reps = [list(s.representation) for s in samples]
    labels = [s.consistency for s in samples]
    mean, std = fit_normalizer(reps)
    mlp = MLPConsistencyPredictor(8, 16).fit(reps, labels, mean, std, seed=3)
    for score in mlp.predict_many(reps):
        assert 0.0 <= score <= 1.0


def test_consistency_score_tracks_label():
    eps = default_endpoints()
    samples = generate_samples(eps, 400, dim=8, seed=7)
    reps = [list(s.representation) for s in samples]
    labels = [s.consistency for s in samples]
    mean, std = fit_normalizer(reps)
    mlp = MLPConsistencyPredictor(8, 16).fit(reps, labels, mean, std, seed=7)
    scores = mlp.predict_many(reps)
    # The synthetic label is a linear function of the leading feature coords, so
    # the MLP should recover it almost exactly.
    assert _pearson(scores, labels) > 0.9


def test_mlp_fit_is_seed_reproducible():
    eps = default_endpoints()
    samples = generate_samples(eps, 120, dim=8, seed=1)
    reps = [list(s.representation) for s in samples]
    labels = [s.consistency for s in samples]
    mean, std = fit_normalizer(reps)
    a = MLPConsistencyPredictor(8, 16).fit(reps, labels, mean, std, seed=1)
    b = MLPConsistencyPredictor(8, 16).fit(reps, labels, mean, std, seed=1)
    assert a.predict_many(reps) == b.predict_many(reps)


def test_mlp_rejects_predict_before_fit():
    mlp = MLPConsistencyPredictor(8, 16)
    try:
        mlp.predict([0.0] * 8)
    except RuntimeError:
        return
    raise AssertionError("predict() before fit() should raise RuntimeError")