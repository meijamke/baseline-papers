"""契约单测：四特征构造 + 阈值/校准（离线、无 GPU、无官方依赖，确定性）。"""

import math

import numpy as np
import pytest

from pro_router import contract
from pro_router.contract import (
    FEATURE_NAMES,
    N_FEATURES,
    as_features,
    auroc,
    from_openai,
    from_token_logprobs,
    report,
    threshold_for_accuracy,
    threshold_for_loss,
    threshold_for_ship_rate,
    validate_features,
)


def test_feature_shape_and_dtype():
    chosen = [math.log(0.5)] * 5
    top = [[math.log(0.5), math.log(0.4), math.log(0.1)]] * 5
    feats = from_token_logprobs(chosen, top)
    assert feats.shape == (5, N_FEATURES)
    assert feats.dtype == np.float32


def test_chosen_logprob_and_position_passthrough():
    chosen = [math.log(0.6), math.log(0.4), math.log(0.2)]
    top = [
        [math.log(0.6), math.log(0.3), math.log(0.1)],
        [math.log(0.4), math.log(0.5), math.log(0.1)],
        [math.log(0.2), math.log(0.7), math.log(0.1)],
    ]
    feats = from_token_logprobs(chosen, top)
    np.testing.assert_allclose(feats[:, 0], chosen, rtol=1e-6)  # chosen_logprob 透传
    np.testing.assert_allclose(feats[:, 3], [1 / 3, 2 / 3, 1.0], rtol=1e-6)  # position_frac


def test_max_prob_and_neg_entropy_values():
    # top-1 = 0.6 / 0.3 / 0.1 → max prob = 0.6，熵 = -(0.6 ln0.6 + 0.3 ln0.3 + 0.1 ln0.1)
    lp = [math.log(0.6), math.log(0.3), math.log(0.1)]
    feats = from_token_logprobs([lp[0]], [lp])
    np.testing.assert_allclose(feats[0, 1], 0.6, rtol=1e-6)
    ent = -(0.6 * math.log(0.6) + 0.3 * math.log(0.3) + 0.1 * math.log(0.1))
    np.testing.assert_allclose(feats[0, 2], -ent, rtol=1e-6)


def test_neg_entropy_nonpositive():
    rng = np.random.default_rng(0)
    feats = from_token_logprobs(
        list(np.log(rng.uniform(0.05, 0.95, 8))),
        [list(np.log(rng.uniform(0.01, 0.2, 20))) for _ in range(8)],
    )
    assert (feats[:, 2] <= 0).all()


def test_max_prob_uses_top_alternatives_when_chosen_missing():
    # chosen=0.9 不在 top-k 且比所有备选更可能 → 不补入，max_prob = max(备选) = 0.05
    chosen = [math.log(0.9)]
    top = [[math.log(0.05), math.log(0.03), math.log(0.02)]]
    feats = from_token_logprobs(chosen, top)
    np.testing.assert_allclose(feats[0, 0], math.log(0.9), rtol=1e-6)
    np.testing.assert_allclose(feats[0, 1], 0.05, rtol=1e-6)


def test_chosen_appended_when_less_likely_than_all():
    # chosen=0.005 不在 top-k 且比所有备选更不可能 → 补入参与熵重归一化（vLLM 行为）
    chosen = [math.log(0.005)]
    top = [[math.log(0.05), math.log(0.03), math.log(0.02)]]
    feats = from_token_logprobs(chosen, top)
    np.testing.assert_allclose(feats[0, 0], math.log(0.005), rtol=1e-6)
    probs = [0.05, 0.03, 0.02, 0.005]
    z = sum(probs)
    ent = -sum((p / z) * math.log(p / z) for p in probs)
    np.testing.assert_allclose(feats[0, 2], -ent, rtol=1e-6)


def test_empty_answer_is_empty_features():
    assert as_features([]).shape == (0, N_FEATURES)
    arr = np.zeros((0, N_FEATURES), dtype=np.float32)
    assert as_features(arr).shape == (0, N_FEATURES)


def test_from_openai_chat_format():
    resp = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {
                            "logprob": -0.5,
                            "top_logprobs": [
                                {"logprob": -0.5},
                                {"logprob": -1.0},
                                {"logprob": -1.5},
                            ],
                        }
                    ]
                }
            }
        ]
    }
    feats = from_openai(resp)
    assert feats.shape == (1, N_FEATURES)


def test_validate_features_rejects_bad_input():
    validate_features(np.zeros((3, N_FEATURES), dtype=np.float32))
    with pytest.raises(ValueError):
        validate_features(np.zeros((3, 5), dtype=np.float32))  # 列数错
    with pytest.raises(ValueError):
        validate_features(np.array([[np.nan] * N_FEATURES], dtype=np.float32))


def test_threshold_for_ship_rate_quantile():
    scores = np.arange(100, dtype=float)
    t = threshold_for_ship_rate(scores, 0.4)
    assert (scores >= t).mean() == pytest.approx(0.4)
    with pytest.raises(ValueError):
        threshold_for_ship_rate(scores, 1.5)


def test_threshold_for_accuracy_perfect_separation():
    # scores 5..9 为正确（label=1），0..4 为错误。min_accuracy=1.0 → 阈值=5，恰好 ship 5 条全对。
    scores = np.arange(10, dtype=float)
    labels = np.array([0] * 5 + [1] * 5)
    t = threshold_for_accuracy(scores, labels, min_accuracy=1.0, min_shipped=1)
    assert t == pytest.approx(5.0)
    shipped = scores >= t
    assert labels[shipped].mean() == pytest.approx(1.0)


def test_threshold_for_loss():
    # max_loss=0.0 → 一条错误都不能 ship → 阈值=5（只 ship scores 5..9 的全对答案）。
    scores = np.arange(10, dtype=float)
    labels = np.array([0] * 5 + [1] * 5)
    t = threshold_for_loss(scores, labels, max_loss=0.0)
    assert t == pytest.approx(5.0)


def test_auroc_extremes():
    assert auroc([0, 1], [0, 1]) == pytest.approx(1.0)
    assert auroc([0, 1], [1, 0]) == pytest.approx(0.0)
    assert math.isnan(auroc([0, 1], [0, 0]))  # 无正样本 → NaN


def test_report():
    out = report([0.8, 0.2, 0.9, 0.1], [1, 0, 1, 0], threshold=0.5)
    assert out["n"] == 4
    assert out["ship_rate"] == pytest.approx(0.5)
    assert out["accuracy_shipped"] == pytest.approx(1.0)
    assert out["accuracy_small_model"] == pytest.approx(0.5)
    assert out["auroc"] == pytest.approx(1.0)


def test_feature_names_contract():
    assert FEATURE_NAMES == (
        "chosen_logprob",
        "max_prob",
        "neg_entropy",
        "position_frac",
    )
    assert N_FEATURES == 4