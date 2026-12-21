"""pytest 共享 fixture。"""

from __future__ import annotations

import numpy as np
import pytest

from hera.config import HeraConfig
from hera.environment import SyntheticEnvironment, SyntheticTask, make_tasks
from hera.model import HeraModel
from hera.router import HeraRouter
from hera.encode import DefaultStateEncoder


@pytest.fixture
def config():
    c = HeraConfig(
        feature_dim=4,
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        max_seq_len=8,
        il_epochs=40,
        il_lr=0.5,
        rl_epochs=40,
        rl_lr=0.5,
    )
    return c


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def env():
    return SyntheticEnvironment(device_capacity=0.5, feature_dim=4)


@pytest.fixture
def tasks(rng):
    return make_tasks(rng, n_tasks=8, horizon=5)


@pytest.fixture
def model(config, rng):
    return HeraModel(
        feature_dim=config.feature_dim,
        d_model=config.d_model,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        d_ff=config.d_ff,
        max_seq_len=config.max_seq_len,
        rng=rng,
    )


@pytest.fixture
def encoder(config):
    return DefaultStateEncoder(config.feature_dim)


@pytest.fixture
def router(model, encoder):
    return HeraRouter(model, encoder)