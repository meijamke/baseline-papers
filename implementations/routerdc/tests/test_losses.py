"""Loss value and gradient tests (Eq. 4, Eq. 5, Eq. 6)."""

import math

import numpy as np

from routerdc import (
    positive_negative_indices,
    sample_llm_loss,
    sample_sample_loss,
    total_loss,
)
from routerdc.model import loss_and_gradients


def test_sample_llm_loss_known_value():
    # One query, one positive (index 0), two negatives (1, 2).
    r = np.array([[0.2, 0.5, 0.8]])
    pos = [np.array([0])]
    neg = [np.array([1, 2])]
    denom = math.exp(0.2) + math.exp(0.5) + math.exp(0.8)
    expected = -0.2 + math.log(denom)
    assert np.isclose(sample_llm_loss(r, pos, neg), expected, atol=1e-12)


def test_sample_llm_loss_sums_over_positives():
    r = np.array([[0.3, 0.6, 0.9]])
    pos = [np.array([0, 1])]
    neg = [np.array([2])]
    # Each positive has its own denominator containing itself + negatives.
    denom0 = math.exp(0.3) + math.exp(0.9)
    denom1 = math.exp(0.6) + math.exp(0.9)
    expected = (-0.3 + math.log(denom0)) + (-0.6 + math.log(denom1))
    assert np.isclose(sample_llm_loss(r, pos, neg), expected, atol=1e-12)


def test_sample_sample_loss_known_value():
    # q0 anchor (positive q1, negative q2); anchors 1 and 2 skipped (-1).
    qhat = np.eye(3)
    ss_pos = np.array([1, -1, -1])
    ss_neg = [np.array([2]), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)]
    z = float(qhat[0] @ qhat[1])  # 0.0
    r_neg = float(qhat[0] @ qhat[2])  # 0.0
    denom = math.exp(z) + math.exp(r_neg)
    expected = -z + math.log(denom)
    assert np.isclose(sample_sample_loss(qhat, ss_pos, ss_neg), expected, atol=1e-12)


def test_total_loss_is_weighted_sum():
    r = np.array([[0.1, 0.4, 0.7]])
    qhat = np.eye(3)
    llm = sample_llm_loss(r, [np.array([0])], [np.array([1, 2])])
    ss_pos = np.array([1, -1, -1])
    ss_neg = [np.array([2]), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)]
    ss = sample_sample_loss(qhat, ss_pos, ss_neg)
    lam = 2.5
    expected = llm + lam * ss
    assert np.isclose(
        total_loss(r, [np.array([0])], [np.array([1, 2])],
                   qhat, ss_pos, ss_neg, lam), expected, atol=1e-12)


def test_positive_negative_indices():
    scores = np.array([[0.9, 0.4, 0.1, 0.05]])
    pos, neg = positive_negative_indices(scores, k_pos=1, k_neg=2)
    assert list(pos[0]) == [0]
    # bottom-2 among score<0.5 = indices {3 (0.05), 2 (0.1)} in ascending order.
    assert list(neg[0]) == [3, 2]


def test_positive_negative_falls_back_when_few_low_scores():
    scores = np.array([[0.9, 0.8, 0.7, 0.6]])
    pos, neg = positive_negative_indices(scores, k_pos=1, k_neg=2)
    assert list(pos[0]) == [0]
    assert sorted(list(neg[0])) == [2, 3]  # global bottom two


def _fixture():
    rng_seed = 1234
    np_rng = np.random.default_rng(7)
    feature_dim, embed_dim, T, n = 4, 3, 2, 3
    W = np_rng.normal(0, 1.0, size=(embed_dim, feature_dim))
    K = np_rng.normal(0, 1.0, size=(T, embed_dim))
    F = np_rng.normal(0, 1.0, size=(n, feature_dim))
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    scores = np.array([[0.9, 0.1], [0.2, 0.8], [0.05, 0.85]])
    clusters = np.array([0, 1, 1])
    return W, K, F, scores, clusters, rng_seed


def _loss_for(w, k):
    W, K, F, scores, clusters, rng_seed = _fixture()
    rng = np.random.default_rng(rng_seed)
    return loss_and_gradients(w, k, F, scores, clusters, 1, 1, 1, 1.0, rng)[2]


def test_analytic_gradients_match_finite_differences():
    W, K, F, scores, clusters, rng_seed = _fixture()
    rng = np.random.default_rng(rng_seed)
    _llm, _ss, _loss, dk, dw = loss_and_gradients(
        W, K, F, scores, clusters, 1, 1, 1, 1.0, rng
    )

    eps = 1e-6
    rng_dir = np.random.default_rng(99)

    # Directional derivative check for W and K.
    for _ in range(3):
        vw = rng_dir.normal(size=dw.shape)
        dW_num = (_loss_for(W + eps * vw, K) - _loss_for(W - eps * vw, K)) / (2 * eps)
        dW_an = float(np.sum(dw * vw))
        assert np.isclose(dW_num, dW_an, rtol=1e-4, atol=1e-6), (
            f"W grad mismatch: {dW_num} vs {dW_an}"
        )

        vk = rng_dir.normal(size=dk.shape)
        dK_num = (_loss_for(W, K + eps * vk) - _loss_for(W, K - eps * vk)) / (2 * eps)
        dK_an = float(np.sum(dk * vk))
        assert np.isclose(dK_num, dK_an, rtol=1e-4, atol=1e-6), (
            f"K grad mismatch: {dK_num} vs {dK_an}"
        )