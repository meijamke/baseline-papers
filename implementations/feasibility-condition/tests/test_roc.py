"""ROC 模型与操作点扫描的数值单测。"""

import math

import pytest

from feasibility_condition import (
    Workload,
    DiagonalROC,
    PerfectROC,
    BinormalROC,
    signal_roc,
    min_escalation_for_quality,
    feasible_operating_points,
    feasible_under_signal,
    e_q_signal_free,
    e_q_perfect,
    kappa_floor,
    kappa_ceil,
    feasible,
    phi,
    phi_inv,
)


@pytest.fixture
def worked() -> Workload:
    return Workload(q=0.6, u=0.05, delta=0.02)


# ---- Φ / Φ⁻¹ ----

def test_phi_roundtrip():
    for p in [0.001, 0.1, 0.3, 0.5, 0.7, 0.9, 0.999]:
        assert phi(phi_inv(p)) == pytest.approx(p, abs=1e-5)


def test_phi_known_values():
    assert phi(0.0) == pytest.approx(0.5)
    assert phi(1.96) == pytest.approx(0.975, abs=1e-3)


# ---- 三种 ROC 的结构 ----

def test_diagonal_is_identity():
    for op in DiagonalROC().sweep(11):
        assert op.s == pytest.approx(op.f)


def test_perfect_has_zero_f():
    ss = [op.s for op in PerfectROC().sweep(11)]
    for op in PerfectROC().sweep(11):
        assert op.f == 0.0
    assert ss[0] == pytest.approx(1.0)
    assert ss[-1] == pytest.approx(0.0)


def test_binormal_degenerate_to_diagonal_when_a_zero():
    roc = BinormalROC(a=0.0, b=1.0)
    for f in [0.1, 0.3, 0.5, 0.7, 0.9]:
        assert roc.sensitivity(f) == pytest.approx(f, abs=1e-4)


def test_binormal_monotone_in_f_and_dominate_diagonal():
    for a in [0.5, 1.0, 2.0]:
        roc = BinormalROC(a=a, b=1.0)
        prev = -1.0
        for f in [0.05, 0.2, 0.5, 0.8, 0.95]:
            s = roc.sensitivity(f)
            assert s >= f - 1e-9  # 位于对角之上
            assert s > prev  # 单调
            prev = s


def test_binormal_stronger_signal_dominates():
    for f in [0.1, 0.3, 0.5, 0.7]:
        assert BinormalROC(a=2.0).sensitivity(f) > BinormalROC(a=1.0).sensitivity(f)


# ---- e_q 扫描 vs 闭式值 ----

def test_diagonal_e_q_matches_closed_form(worked):
    e_q = min_escalation_for_quality(worked, DiagonalROC(), n=4000)
    assert e_q == pytest.approx(e_q_signal_free(worked), abs=1e-3)


def test_perfect_e_q_matches_closed_form(worked):
    e_q = min_escalation_for_quality(worked, PerfectROC(), n=4000)
    assert e_q == pytest.approx(e_q_perfect(worked), abs=1e-3)


def test_binormal_e_q_between_extremes(worked):
    # 中间 ROC 的 e_q 应夹在对角（大）与完美（小）之间
    e_floor = e_q_signal_free(worked)
    e_perf = e_q_perfect(worked)
    for a in [0.5, 1.0, 2.0, 4.0]:
        e_q = min_escalation_for_quality(worked, BinormalROC(a=a), n=4000)
        assert e_perf - 1e-6 <= e_q <= e_floor + 1e-6


# ---- 命题 1 通过扫描判定 ----

def test_feasible_operating_points_consistency(worked):
    # 在对角信号下取 κ = floor 附近：低于 floor 必有可行点，高于 ceil 必无
    roc = DiagonalROC()
    assert len(feasible_operating_points(worked, 0.03, roc, n=2000)) > 0
    assert len(feasible_operating_points(worked, 0.9, roc, n=2000)) == 0


def test_feasible_under_signal_matches_proposition(worked):
    a = 1.0
    e_q = min_escalation_for_quality(worked, BinormalROC(a=a), n=4000)
    kappa = 0.15
    assert feasible_under_signal(worked, kappa, a) == feasible(kappa, e_q)


def test_signal_roc_factory():
    assert isinstance(signal_roc(0.0), DiagonalROC)
    assert isinstance(signal_roc(1.0), BinormalROC)


def test_feasible_region_monotone_in_kappa(worked):
    # κ 越大（本地越贵）→ 越难可行
    a = 1.0
    feasible_at_small = feasible_under_signal(worked, 0.1, a)
    feasible_at_large = feasible_under_signal(worked, 0.6, a)
    assert feasible_at_small is True
    assert feasible_at_large is False