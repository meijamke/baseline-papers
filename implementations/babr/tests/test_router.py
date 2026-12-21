import pytest

from babr import BABRRouter, make_calibration, make_queries

ALPHA = 0.15
KAPPA = 0.50

SMALL_CFG = dict(NRUNG=6, MU_START=1.0, EXPAND=6, BISECT=5,
                 GUARD_MULTS=[0.9, 0.7, 0.5], SUB=2,
                 NUS=[0.0, 0.05, 0.2, 0.8, 2.0, 4.0])


@pytest.fixture(scope="module")
def fitted():
    router = BABRRouter(alpha=ALPHA, kappa=KAPPA, seed=0, dual_cfg=SMALL_CFG)
    calib = make_calibration(1000, seed=11)
    router.fit(calib)
    return router, calib


def test_selected_and_certified(fitted):
    router, _ = fitted
    res = router.result_
    assert res["selected"] == 1
    assert res["cert_pass"] is True


def test_selective_risk_and_coverage_certified(fitted):
    router, _ = fitted
    res = router.result_
    # finite-sample certificate: risk upper <= alpha, coverage lower >= kappa
    assert res["cert_U"] <= ALPHA
    assert res["cert_L"] >= KAPPA


def test_commit_continue_defer_branches(fitted):
    router, _ = fitted
    decisions = router.route_many(make_queries(40, seed=5))
    actions = {s.action for d in decisions for s in d.steps}
    assert "commit" in actions
    assert "continue" in actions
    assert "defer" in actions
    # selected endpoints span both an automated model and the human deferral
    selected = {d.selected_endpoint for d in decisions}
    assert "human" in selected
    assert selected - {"human"}


def test_evaluate_metrics(fitted):
    router, _ = fitted
    metrics = router.evaluate(make_calibration(200, seed=33))
    assert metrics["n"] == 200
    assert 0 < metrics["M"] <= 200
    assert 0.0 <= metrics["coverage"] <= 1.0
    assert metrics["cost_mean"] > 0.0
    # with a certified policy, empirical coverage on a fresh batch stays sane
    assert metrics["coverage"] >= 0.3


def test_seed_reproduces_trajectories(fitted):
    router, calib = fitted
    router2 = BABRRouter(alpha=ALPHA, kappa=KAPPA, seed=0, dual_cfg=SMALL_CFG)
    router2.fit(calib)
    queries = make_queries(20, seed=7)
    d1 = router.route_many(queries)
    d2 = router2.route_many(queries)
    assert [d.path for d in d1] == [d.path for d in d2]
    assert [d.selected_endpoint for d in d1] == [d.selected_endpoint for d in d2]