"""二分类头前向 + 模型正确性 + 梯度检查。"""

from __future__ import annotations

import numpy as np
import pytest

from hera.model import HeraModel
from hera.types import CLOUD, DEVICE


def test_binary_head_forward_shape(model, config):
    x = np.asarray([[0.2, 0.5, 0.0, 0.3], [0.9, 0.5, 1.0, 0.1]])  # (T=2, feature_dim)
    logit = model.forward(x)
    assert np.isscalar(logit) or np.asarray(logit).size == 1

    p = model.proba_cloud(x)
    assert 0.0 < p < 1.0


def test_binary_head_sigmoid_monotonic(model, config):
    """logit 越大，云概率越大；sigmoid(logit) == proba。"""
    x = np.asarray([[0.3, 0.5, 0.0, 0.1]])
    logit = model.forward(x)
    p = model.proba_cloud(x)
    from hera.nn import sigmoid
    assert p == pytest.approx(float(sigmoid(np.asarray(logit))), abs=1e-9)


def test_decision_threshold(model):
    x_easy = np.asarray([[0.0, 0.1, 0.0, 0.0]])
    # decision 是确定函数；只需校验其输出 ∈ {DEVICE, CLOUD} 且与 p>=0.5 一致
    d = model.decision(x_easy)
    assert d in (DEVICE, CLOUD)
    p = model.proba_cloud(x_easy)
    assert d == (CLOUD if p >= 0.5 else DEVICE)


def test_single_step_and_history(model, config):
    """单步（T=1）与带历史（T>1）都能前向。"""
    x1 = np.zeros((1, config.feature_dim))
    assert np.isfinite(model.forward(x1))
    xN = np.zeros((config.max_seq_len, config.feature_dim))
    assert np.isfinite(model.forward(xN))


def test_seed_reproducible_model_params(config):
    for trial in range(2):
        m1 = HeraModel(config.feature_dim, config.d_model, config.n_layers,
                       config.n_heads, config.d_ff, config.max_seq_len,
                       np.random.default_rng(42))
        m2 = HeraModel(config.feature_dim, config.d_model, config.n_layers,
                       config.n_heads, config.d_ff, config.max_seq_len,
                       np.random.default_rng(42))
        assert np.allclose(m1.vec_params(), m2.vec_params())


def test_gradient_check(model, config):
    """对缩放后小模型的标量 logit 做随机方向梯度检查（验证手写反向正确）。"""
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 1.0, size=(3, config.feature_dim))

    model.zero_grad()
    _ = model.training_forward(x)
    model.backward(1.0)
    grads = model.vec_grads()
    params = model.vec_params()

    v = rng.normal(0.0, 1.0, size=params.shape)
    eps = 1e-5

    p_plus = params.copy()
    p_minus = params.copy()
    model.set_params(params + eps * v)
    f_plus = model.forward(x)
    model.set_params(params - eps * v)
    f_minus = model.forward(x)
    model.set_params(params)

    numeric = (f_plus - f_minus) / (2 * eps)
    analytic = float(np.dot(grads, v))
    assert numeric == pytest.approx(analytic, abs=1e-4)