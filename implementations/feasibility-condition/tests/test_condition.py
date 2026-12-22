"""条件计算器（condition.py）的公式级单测。"""

import math

import pytest

from feasibility_condition import (
    Workload,
    kappa_ceil,
    kappa_floor,
    e_q_signal_free,
    e_q_perfect,
    escalation_rate,
    cascade_error,
    cascade_cost,
    cost_feasible,
    quality_feasible,
    feasible,
    feasibility_margin,
    sample_budget_floor,
    sample_budget_ceil,
    classify,
    evaluate,
    CostModel,
    OperatingPoint,
)


@pytest.fixture
def worked() -> Workload:
    """论文 §6.5 worked point。"""
    return Workload(q=0.6, u=0.05, delta=0.02)


# ---- 式(1)：升级率 ----

def test_escalation_rate_formula():
    # e = s(1-q) + f·q = 0.9*0.4 + 0.1*0.6 = 0.42
    assert escalation_rate(0.6, 0.1, 0.9) == pytest.approx(0.42)


def test_escalation_rate_extremes():
    # f=s=0 → 全本地，e=0；f=s=1 → 全升级，e=1
    assert escalation_rate(0.6, 0.0, 0.0) == pytest.approx(0.0)
    assert escalation_rate(0.6, 1.0, 1.0) == pytest.approx(1.0)


# ---- 式(4)：级联误差 ----

def test_cascade_error_formula():
    # E = (1-q)(1-s) + u·e = 0.4*0.1 + 0.05*0.42 = 0.061
    assert cascade_error(0.6, 0.05, 0.1, 0.9) == pytest.approx(0.061)


def test_cascade_error_all_local():
    # 全本地（f=0,s=0）：E = (1-q) + u*0 = 0.4
    assert cascade_error(0.6, 0.05, 0.0, 0.0) == pytest.approx(0.4)


def test_cascade_error_all_escalate():
    # 全升级（f=1,s=1）：E = 0 + u*1 = u
    assert cascade_error(0.6, 0.05, 1.0, 1.0) == pytest.approx(0.05)


# ---- 式(2)/(3)：成本 ----

def test_cascade_cost_and_kappa():
    cost = CostModel(c_L=2.0, c_D=10.0)
    assert cost.kappa == pytest.approx(0.2)
    # c_L + e·c_D
    assert cascade_cost(cost, 0.3) == pytest.approx(2.0 + 0.3 * 10.0)


def test_cost_feasible():
    # e < 1 - κ：0.3 < 0.8 True；0.9 < 0.8 False
    assert cost_feasible(0.2, 0.3) is True
    assert cost_feasible(0.2, 0.9) is False


# ---- 式(5)：质量约束 ----

def test_quality_feasible():
    w = Workload(q=0.6, u=0.05, delta=0.02)
    # f=0.1,s=0.9 的误差 0.061 ≤ u+δ=0.07 → 可行
    assert quality_feasible(w, escalation_rate(0.6, 0.1, 0.9), 0.1, 0.9) is True
    # 全本地误差 0.4 > 0.07 → 不可行
    assert quality_feasible(w, escalation_rate(0.6, 0.0, 0.0), 0.0, 0.0) is False


# ---- 推论 1/2 与式(7)/(8) ----

def test_floor_closed_form(worked):
    # κ*_floor = δ/[(1-q)-u] = 0.02/0.35
    assert kappa_floor(worked) == pytest.approx(0.02 / 0.35)
    assert e_q_signal_free(worked) == pytest.approx(1.0 - 0.02 / 0.35)


def test_ceil_closed_form(worked):
    # κ*_ceil = 1 - [(1-q)-u-δ]/(1-u) = 1 - 0.33/0.95
    assert kappa_ceil(worked) == pytest.approx(1.0 - 0.33 / 0.95)
    assert e_q_perfect(worked) == pytest.approx(0.33 / 0.95)


def test_worked_point_matches_paper(worked):
    """§6.5 数值：floor≈0.057、ceil≈0.65、e_q 对角≈0.94（§6.3）。"""
    assert kappa_floor(worked) == pytest.approx(0.057, rel=2e-2)
    assert kappa_ceil(worked) == pytest.approx(0.65, rel=5e-3)
    assert e_q_signal_free(worked) == pytest.approx(0.94, rel=5e-3)


def test_floor_below_ceil(worked):
    assert kappa_floor(worked) < kappa_ceil(worked)


# ---- 命题 1（式(6)） ----

def test_feasible_proposition():
    # κ < 1 - e_q
    assert feasible(0.3, 0.6) is True  # 0.3 < 0.4
    assert feasible(0.5, 0.6) is False  # 0.5 < 0.4?
    assert feasible(0.4, 0.6) is False  # 严格不等式：0.4 < 0.4 False


def test_feasibility_margin():
    assert feasibility_margin(0.3, 0.6) == pytest.approx(0.1)


# ---- 式(9)：样本预算 ----

def test_sample_budget(worked):
    rho = 30.0
    kappa = 1.0 / rho
    # 下界 N* = δ/(κ·gap) = (0.02*30)/0.35 ≈ 1.714
    assert sample_budget_floor(kappa, worked) == pytest.approx(0.02 * 30 / 0.35)
    # 上极值 N < (1-e_q_perfect)/κ ≈ 19.58
    assert sample_budget_ceil(kappa, worked) == pytest.approx(
        (1.0 - e_q_perfect(worked)) / kappa
    )


# ---- 三段划分 ----

def test_classify_regimes(worked):
    assert classify(0.03, worked).unconditional is True
    assert classify(0.03, worked).conditional is False
    assert classify(0.03, worked).impossible is False

    assert classify(0.3, worked).conditional is True
    assert classify(0.3, worked).unconditional is False

    assert classify(0.9, worked).impossible is True


def test_classify_labels(worked):
    assert classify(0.03, worked).label == "unconditional"
    assert classify(0.3, worked).label == "conditional"
    assert classify(0.9, worked).label == "impossible"


# ---- 单点判定 evaluate ----

def test_evaluate_single_point():
    w = Workload(q=0.6, u=0.05, delta=0.02)
    cost = CostModel(c_L=0.1, c_D=1.0)  # κ=0.1
    op = OperatingPoint(f=0.2, s=0.9)
    r = evaluate(w, cost, op)
    e = escalation_rate(0.6, 0.2, 0.9)
    assert r.e == pytest.approx(e)
    assert r.error == pytest.approx(cascade_error(0.6, 0.05, 0.2, 0.9))
    assert r.cost_ok == cost_feasible(0.1, e)
    assert r.quality_ok == quality_feasible(w, e, 0.2, 0.9)
    assert r.feasible == (r.cost_ok and r.quality_ok)


# ---- 模型校验 ----

def test_workload_rejects_degenerate():
    # δ ≥ (1-q)-u → 拒绝
    with pytest.raises(ValueError):
        Workload(q=0.6, u=0.05, delta=0.5)
    # (1-q) ≤ u → 拒绝
    with pytest.raises(ValueError):
        Workload(q=0.95, u=0.05, delta=0.01)


def test_operating_point_rejects_below_diagonal():
    with pytest.raises(ValueError):
        OperatingPoint(f=0.9, s=0.1)