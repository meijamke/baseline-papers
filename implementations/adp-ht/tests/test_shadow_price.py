import pytest

from adp_ht.shadow_price import ShadowPrice


def test_value_stays_in_bounds():
    sp = ShadowPrice(budget=100.0, horizon=10, lambda_max=1.0,
                     eta_fast=0.5, eta_slow=0.5)
    for charge, rem in [(0.0, 1.0), (0.05, 0.95), (0.5, 0.45), (0.45, 0.0)]:
        sp.update(charge, rem)
        assert 0.0 <= sp.value <= 1.0


def test_remaining_budget_penalty_raises_price():
    # slow timescale only, ahead-of-pace charges -> price climbs as budget drains
    sp = ShadowPrice(budget=100.0, horizon=10, lambda_max=10.0,
                     eta_fast=0.0, eta_slow=1.0)
    values = []
    rem = 1.0
    for _ in range(9):
        charge = 0.15  # outpaces the 0.1/task allowance
        rem -= charge
        sp.update(charge, max(rem, 0.0))
        values.append(sp.value)
    assert values[-1] > values[0]
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_fast_component_reacts_to_recent_charge():
    sp = ShadowPrice(budget=100.0, horizon=100, lambda_max=5.0,
                     eta_fast=1.0, eta_slow=0.0)
    sp.update(0.1, 0.9)   # baseline
    base = sp.value
    sp.update(0.8, 0.1)   # sudden large charge
    assert sp.value > base


def test_zero_charge_keeps_price_low():
    sp = ShadowPrice(budget=100.0, horizon=100, lambda_max=5.0,
                     eta_fast=0.5, eta_slow=0.5)
    for _ in range(5):
        sp.update(0.0, 1.0)
    assert sp.value == 0.0