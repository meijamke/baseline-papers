"""Forward pass tests: embedding -> cosine -> softmax -> argmax (Eq. 3)."""

import numpy as np
import pytest

from routerdc import HashingFeatureExtractor, RouterDC
from routerdc.encoder import FeatureExtractor


class _StubExtractor(FeatureExtractor):
    """Returns a fixed, hand-chosen feature vector per known string."""

    def __init__(self, vectors):
        self.vectors = vectors
        self._dim = len(next(iter(vectors.values())))

    @property
    def dim(self):
        return self._dim

    def encode(self, texts):
        out = np.array([self.vectors[t] for t in texts], dtype=np.float64)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms < 1e-12, 1.0, norms)


def _router():
    extractor = _StubExtractor({
        "a": np.array([1.0, 0.0, 0.0]),
        "b": np.array([0.0, 1.0, 0.0]),
        "c": np.array([0.0, 0.0, 1.0]),
    })
    router = RouterDC(["e0", "e1", "e2"], extractor, embed_dim=3, seed=0)
    # Hand-set parameters so the geometry is fully known.
    router.W = np.eye(3)
    router.K = np.array([[1.0, 0.0, 0.0],
                         [0.0, 1.0, 0.0],
                         [0.0, 0.0, 1.0]])
    return router


def test_probabilities_are_softmax_of_cosine_similarities():
    router = _router()
    sims = router.similarities(["a"])
    probs = router.probabilities(["a"])

    # Query "a" -> unit vector e0; cosine with each k_t is 1,0,0.
    assert np.allclose(sims, [[1.0, 0.0, 0.0]], atol=1e-9)
    assert np.allclose(probs.sum(axis=1), 1.0)
    # Softmax over [1,0,0] has mass concentrated on endpoint e0.
    assert probs[0, 0] > probs[0, 1]
    assert probs[0, 0] > probs[0, 2]


def test_similarities_equal_manual_cosine():
    router = _router()
    features = router._encode(["a"])
    _, qhat = router._query_embeddings(features)
    khat = router._llm_embeddings()
    expected = (qhat / np.linalg.norm(qhat, axis=1, keepdims=True)) @ khat.T
    assert np.allclose(router.similarities(["a"]), expected, atol=1e-9)


def test_route_returns_argmax_endpoint():
    router = _router()
    assert router.route("a") == "e0"
    assert router.route("b") == "e1"
    assert router.route("c") == "e2"


def test_rank_is_descending_by_similarity():
    router = _router()
    assert router.rank("a") == ["e0", "e1", "e2"]


def test_scores_dict_matches_probabilities():
    router = _router()
    probs = router.probabilities(["a"])[0]
    scores = router.scores("a")
    for t, ep in enumerate(router.endpoints):
        assert np.isclose(scores[ep], probs[t], atol=1e-12)


def test_same_seed_reproduces_initial_params():
    extractor = HashingFeatureExtractor(feature_dim=32, seed=7)
    r1 = RouterDC(["x", "y"], extractor, embed_dim=8, seed=7)
    r2 = RouterDC(["x", "y"], extractor, embed_dim=8, seed=7)
    assert np.array_equal(r1.W, r2.W)
    assert np.array_equal(r1.K, r2.K)
    assert r1.route("some query") == r2.route("some query")


def test_rejects_duplicate_endpoints():
    extractor = HashingFeatureExtractor(feature_dim=8)
    with pytest.raises(ValueError):
        RouterDC(["same", "same"], extractor, embed_dim=4)