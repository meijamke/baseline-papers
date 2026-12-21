"""Policy tests: mode branches, step-level selection, endpoints in pool."""

import numpy as np
import pytest

from routeweaver.policy import ParametricPolicy, ReferenceRouterPolicy, make_rng
from routeweaver.types import Mode, Observation
from routeweaver.workers import WORKER_POOL

ENDPOINTS = WORKER_POOL
REF = ReferenceRouterPolicy()


def test_single_mode_one_step():
    d = REF.route(Observation("What is the capital of France?"), ENDPOINTS, None)
    assert d.mode is Mode.SINGLE
    assert len(d.steps) == 1
    assert d.steps[0].model in {e.id for e in ENDPOINTS}


def test_multi_mode_two_to_four_steps():
    d = REF.route(
        Observation("First describe photosynthesis; then describe cellular respiration."),
        ENDPOINTS,
        None,
    )
    assert d.mode is Mode.MULTI
    assert 2 <= len(d.steps) <= 4
    for step in d.steps:
        assert step.model in {e.id for e in ENDPOINTS}
        assert step.query.strip()


def test_agentic_mode_roles_and_refs():
    d = REF.route(
        Observation("Compare the economic systems of capitalism and socialism."),
        ENDPOINTS,
        None,
    )
    assert d.mode is Mode.AGENTIC
    assert d.paradigm is not None
    assert 1 <= len(d.steps) <= 8
    for step in d.steps:
        assert step.model in {e.id for e in ENDPOINTS}
        assert step.role is not None
        assert step.route_id is not None


def test_reference_policy_deterministic():
    obs = Observation("What is the capital of France?")
    assert REF.route(obs, ENDPOINTS, None) == REF.route(obs, ENDPOINTS, None)


def test_parametric_greedy_endpoint_in_pool():
    policy = ParametricPolicy(seed=1)
    d = policy.route(Observation("Solve for x: 2x + 5 = 15."), ENDPOINTS, None)
    for step in d.steps:
        assert step.model in {e.id for e in ENDPOINTS}


def test_parametric_sampling_reproducible_with_seed():
    obs = Observation("Who wrote the novel 1984?")
    p1 = ParametricPolicy(seed=7)
    p2 = ParametricPolicy(seed=7)
    d1 = p1.route(obs, ENDPOINTS, make_rng(3), temperature=1.0)
    d2 = p2.route(obs, ENDPOINTS, make_rng(3), temperature=1.0)
    assert d1 == d2


def test_worker_logits_shape_and_probability():
    policy = ParametricPolicy(seed=0)
    z = policy.worker_logits("Solve a math problem", (), ENDPOINTS)
    assert z.shape == (len(ENDPOINTS),)
    p = np.exp(policy._log_softmax(z))
    assert p.sum() == pytest.approx(1.0)