"""合成验证（synthetic.py）的单测：把 ROC 抽象与阈值路由数值对齐。"""

import pytest

from feasibility_condition import (
    Workload,
    BinormalROC,
    min_escalation_for_quality,
    e_q_signal_free,
    make_synthetic_queries,
    route_score,
    empirical_operating_point,
    sweep_thresholds,
    brute_force_min_escalation,
    phi,
)


@pytest.fixture
def worked() -> Workload:
    return Workload(q=0.6, u=0.05, delta=0.02)


def test_queries_reproducible_with_seed():
    a = make_synthetic_queries(q=0.6, a=1.0, n=5000, seed=7)
    b = make_synthetic_queries(q=0.6, a=1.0, n=5000, seed=7)
    assert a == b
    c = make_synthetic_queries(q=0.6, a=1.0, n=5000, seed=8)
    assert a != c


def test_correct_rate_approximates_q():
    queries = make_synthetic_queries(q=0.6, a=1.0, n=50000, seed=0)
    correct = sum(1 for x in queries if x.correct) / len(queries)
    assert correct == pytest.approx(0.6, abs=0.02)


def test_route_score_decision():
    assert route_score(0.3, 0.5) == "escalate"
    assert route_score(0.7, 0.5) == "resolve"
    assert route_score(0.5, 0.5) == "resolve"


def test_empirical_operating_point_matches_binormal():
    # 双正态信号：score | correct ~ N(a,1)，score | wrong ~ N(0,1)。
    # 阈值 θ 处 f = Pr(score<θ|correct) = Φ(θ-a)，s = Pr(score<θ|wrong) = Φ(θ)。
    a = 1.0
    queries = make_synthetic_queries(q=0.6, a=a, n=50000, seed=1)
    for theta in [-1.0, 0.0, 1.0]:
        op = empirical_operating_point(queries, theta)
        assert op.f == pytest.approx(phi(theta - a), abs=0.02)
        assert op.s == pytest.approx(phi(theta), abs=0.02)


def test_sweep_thresholds_monotone(worked):
    queries = make_synthetic_queries(q=0.6, a=1.0, n=20000, seed=2)
    thresholds = [-2.0, -1.0, 0.0, 1.0, 2.0]
    rows = sweep_thresholds(queries, worked, thresholds)
    es = [r.e for r in rows]
    errs = [r.error for r in rows]
    # 阈值越大 → 升级越多 → e 单调增、级联误差单调减
    assert all(x <= y for x, y in zip(es, es[1:]))
    assert all(x >= y for x, y in zip(errs, errs[1:]))


def test_brute_force_matches_analytic_e_q(worked):
    """核心合成验证：暴力阈值扫描的 e_q 与抽象 ROC 扫描的 e_q 一致（命题 1 自洽）。"""
    a = 1.0
    queries = make_synthetic_queries(q=0.6, a=a, n=50000, seed=3)
    thresholds = [t / 10.0 for t in range(-60, 61)]  # -6.0 .. 6.0
    empirical_e_q = brute_force_min_escalation(queries, worked, thresholds)
    analytic_e_q = min_escalation_for_quality(worked, BinormalROC(a=a), n=4000)
    assert empirical_e_q == pytest.approx(analytic_e_q, abs=0.02)


def test_brute_force_diagonal_matches_floor(worked):
    """对角（无信息）信号：a=0，暴力 e_q 应逼近闭式对角值 1-δ/gap。"""
    queries = make_synthetic_queries(q=0.6, a=0.0, n=50000, seed=4)
    thresholds = [t / 10.0 for t in range(-60, 61)]
    empirical_e_q = brute_force_min_escalation(queries, worked, thresholds)
    assert empirical_e_q == pytest.approx(e_q_signal_free(worked), abs=0.02)