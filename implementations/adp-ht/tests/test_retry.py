import pytest

from adp_ht.retry import RetryGate


def test_denies_when_max_retries_exhausted():
    gate = RetryGate(max_retries=2)
    assert gate.decide(0, remaining_frac=1.0, solve_prob=0.9,
                       cost_frac=0.1, shadow_price=0.01)
    assert gate.decide(1, remaining_frac=1.0, solve_prob=0.9,
                       cost_frac=0.1, shadow_price=0.01)
    assert not gate.decide(2, remaining_frac=1.0, solve_prob=0.9,
                           cost_frac=0.1, shadow_price=0.01)


def test_denies_when_budget_cannot_cover_cost():
    gate = RetryGate(max_retries=2)
    assert not gate.decide(0, remaining_frac=0.05, solve_prob=0.9,
                           cost_frac=0.1, shadow_price=0.0)


def test_denies_when_value_not_positive():
    gate = RetryGate(max_retries=2)
    # value = 0.5 - 5.0*0.1 = 0.0 -> not > 0
    assert not gate.decide(0, remaining_frac=1.0, solve_prob=0.5,
                           cost_frac=0.1, shadow_price=5.0)


def test_approves_when_all_conditions_met():
    gate = RetryGate(max_retries=2)
    assert gate.decide(0, remaining_frac=1.0, solve_prob=0.9,
                       cost_frac=0.1, shadow_price=0.01)


def test_min_gain_margin():
    gate = RetryGate(max_retries=2, min_gain=0.1)
    # value = 0.9 - 0.01*0.1 = 0.899, margin 0.1 -> 0.799 > 0 still approved
    assert gate.decide(0, remaining_frac=1.0, solve_prob=0.9,
                       cost_frac=0.1, shadow_price=0.01)
    # value = 0.9 - 8.0*0.1 = 0.1, margin 0.1 -> 0.0 -> denied
    assert not gate.decide(0, remaining_frac=1.0, solve_prob=0.9,
                           cost_frac=0.1, shadow_price=8.0)