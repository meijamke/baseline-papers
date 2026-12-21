import pytest

from adp_ht.router import ADPHTRouter
from adp_ht.synthetic import (
    make_endpoints,
    make_history,
    make_observations,
    make_outcome_fn,
)
from adp_ht.types import Endpoint, Observation


def _fit_router(budget, **kw):
    r = ADPHTRouter(budget=budget, **kw)
    r.fit(make_history(make_endpoints(), n_tasks=500, seed=11))
    return r


def test_select_returns_ranking_and_best_first():
    r = _fit_router(budget=10_000.0)
    obs = make_observations(1, seed=2)[0]
    eps = make_endpoints()
    decision = r.select(obs, eps)
    assert not decision.stop
    assert decision.endpoint_id == decision.ranking[0][0]
    scores = [s for _, s in decision.ranking]
    assert scores == sorted(scores, reverse=True)


def test_budget_exhaustion_stops_service():
    r = _fit_router(budget=30.0, tail_quantile=0.5)
    obs = make_observations(200, seed=3)
    eps = make_endpoints()
    summary = r.run_episode(obs, eps, make_outcome_fn(seed=42))
    assert r.stopped
    assert summary["stopped"]
    # no call ever leaves the ledger crossing must still be bounded by stop logic
    assert summary["calls"] < len(obs)


def test_seed_reproduces_allocation_trajectory():
    obs = make_observations(60, seed=5)
    eps = make_endpoints()
    r1 = _fit_router(budget=500.0, seed=0)
    r2 = _fit_router(budget=500.0, seed=0)
    s1 = r1.run_episode(obs, eps, make_outcome_fn(seed=9))
    s2 = r2.run_episode(obs, eps, make_outcome_fn(seed=9))
    assert s1 == s2
    assert r1.trace == r2.trace
    assert r1.solved_tasks == r2.solved_tasks


def test_no_network_state_and_ledger_bookkeeping():
    r = _fit_router(budget=1000.0)
    ep = Endpoint(id="small", price_in=0.1, price_out=0.2)
    obs = Observation(task_id="t0", features=[0.0, 0.0, 0.0, 0.0],
                      input_tokens=10.0)
    r.observe(obs, ep, output_tokens=5.0, solved=True)
    assert r.ledger == pytest.approx(0.1 * 10.0 + 0.2 * 5.0)
    assert r.remaining_budget == pytest.approx(1000.0 - r.ledger)
    assert "t0" in r.solved_tasks


def test_retry_gate_triggers_on_first_failure():
    # every call fails; with a neutral shadow price and a permissive value
    # margin, the retry cap alone bounds the attempts (and it never hangs).
    obs = make_observations(5, seed=6)
    eps = make_endpoints()
    r = _fit_router(budget=10_000.0, max_retries=2, min_gain=-1e9,
                    lambda_max=0.0, eta_fast=0.0, eta_slow=0.0)

    def always_fail(endpoint, observation):
        return 10.0, False

    summary = r.run_episode(obs, eps, always_fail)
    # 5 tasks x (1 initial + 2 retries) = 15 max calls
    assert summary["calls"] == 15
    assert summary["retries"] == 10
    assert summary["solved"] == 0


def test_zero_retries_never_retries():
    obs = make_observations(5, seed=6)
    eps = make_endpoints()
    r = _fit_router(budget=10_000.0, max_retries=0, min_gain=-1e9,
                    lambda_max=0.0, eta_fast=0.0, eta_slow=0.0)

    def always_fail(endpoint, observation):
        return 10.0, False

    summary = r.run_episode(obs, eps, always_fail)
    assert summary["calls"] == 5
    assert summary["retries"] == 0