"""COMET-GRPO tests: advantage identity, exploration, support, reproducibility."""

import numpy as np
import pytest

from routeweaver import data
from routeweaver.comet_grpo import (
    CometGrpoTrainer,
    alpha_for,
    compute_comet_advantage,
    is_forced,
    support_loss,
)
from routeweaver.policy import ParametricPolicy


def test_advantage_identity_mode_plus_inner_equals_group():
    # One free group: two single rows and two multi rows.
    scores = np.array([3.0, 2.0, 4.0, 1.0])
    modes = ["single", "single", "multi", "multi"]
    free = np.array([True, True, True, True])
    groups = [[0, 1, 2, 3]]
    adv = compute_comet_advantage(scores, modes, free, groups)
    for i in range(4):
        assert adv["a_mode"][i] + adv["a_inner"][i] == pytest.approx(adv["a_g"][i])


def test_advantage_forced_rows_are_stock():
    scores = np.array([3.0, 1.0])
    modes = ["single", "multi"]
    free = np.array([False, False])
    groups = [[0, 1]]
    adv = compute_comet_advantage(scores, modes, free, groups)
    assert adv["a_mode"].sum() == 0.0
    assert adv["a_inner"].sum() == 0.0
    assert adv["a_g"][0] == pytest.approx(1.0)
    assert adv["a_g"][1] == pytest.approx(-1.0)


def test_zero_variance_group_is_gated():
    scores = np.array([2.0, 2.0])
    modes = ["single", "single"]
    free = np.array([True, True])
    groups = [[0, 1]]
    adv = compute_comet_advantage(scores, modes, free, groups)
    assert adv["gated_groups"] == 1
    assert (adv["a_g"] == 0.0).all()


def test_exploration_schedule_anneals():
    assert alpha_for(0, start_batch=25, steps=50) == 1.0
    assert alpha_for(25, start_batch=25, steps=50) == 1.0
    assert alpha_for(75, start_batch=25, steps=50) == 0.0
    assert 0.0 < alpha_for(50, start_batch=25, steps=50) < 1.0


def test_is_forced_deterministic():
    assert is_forced("prompt-0", 1.0) is True
    assert is_forced("prompt-0", 0.0) is False
    assert is_forced("prompt-0", 0.5) == is_forced("prompt-0", 0.5)
    assert is_forced("prompt-0", 0.5) == is_forced("prompt-0", 0.5)


def test_support_loss_is_finite():
    rng = np.random.default_rng(0)
    scores = rng.standard_normal((20, 3))
    assert np.isfinite(support_loss(scores))


def test_trainer_reproducible_with_seed():
    prompts = list(data.observations())
    endpoints = data.endpoints()

    def run(seed):
        p = ParametricPolicy(seed=seed)
        trainer = CometGrpoTrainer(
            seed=seed, batches=5, group_size=4, start_batch=0, anneal_steps=4, lr=0.05
        )
        trained, metrics = trainer.fit(p, prompts, endpoints, data.task_reward, data.rollout_cost)
        return trained.get_params(), metrics

    (w1, b1, v1), m1 = run(11)
    (w2, b2, v2), m2 = run(11)
    for a, b in zip((w1, b1, v1), (w2, b2, v2)):
        np.testing.assert_allclose(a, b)
    assert [m["mean_reward"] for m in m1] == [m["mean_reward"] for m in m2]


def test_trainer_loss_is_finite():
    p = ParametricPolicy(seed=0)
    trainer = CometGrpoTrainer(seed=0, batches=5, group_size=4, start_batch=0, anneal_steps=4)
    trained, metrics = trainer.fit(
        p, list(data.observations()), data.endpoints(), data.task_reward, data.rollout_cost
    )
    for m in metrics:
        assert np.isfinite(m["loss"])
        assert np.isfinite(m["mean_reward"])
    for arr in trained.get_params():
        assert np.isfinite(arr).all()