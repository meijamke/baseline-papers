"""端到端离线 demo（offline.py）的单测：worked point 复现 + 确定性。"""

import pytest

from feasibility_condition import run_demo, kappa_floor, kappa_ceil


def test_run_demo_is_deterministic():
    r1 = run_demo()
    r2 = run_demo()
    assert r1 == r2


def test_run_demo_worked_point_values():
    r = run_demo()
    assert r.floor == pytest.approx(0.057, rel=2e-2)
    assert r.ceil == pytest.approx(0.65, rel=5e-3)
    assert r.e_q_floor == pytest.approx(0.94, rel=5e-3)
    assert r.n_star_floor == pytest.approx(1.7, rel=5e-2)
    assert r.n_star_upper == pytest.approx(19.6, rel=5e-2)


def test_run_demo_kappa_regimes_ordering():
    r = run_demo()
    labels = [label for _, label in r.kappa_regimes]
    # 沿 κ 轴：unconditional → conditional → impossible，不回头
    assert labels == sorted(labels, key=["unconditional", "conditional", "impossible"].index)


def test_run_demo_boundary_monotone():
    r = run_demo()
    kb = [kb for _, kb in r.boundary]
    assert all(a < b for a, b in zip(kb, kb[1:]))


def test_run_demo_chain_verdicts_cover_three_tiers():
    r = run_demo()
    names = [name for name, _ in r.chain_verdicts]
    assert names == ["local", "edge", "regional"]