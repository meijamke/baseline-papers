"""Tests for router.py (uncertainty -> endpoint assignment)."""

from structure_aware_uncertainty import (
    CombinedRisk,
    analyze,
    all_tokens,
    build_cell_stats,
    build_routing_policy,
    compute,
    make_agent_patches,
    make_eval_patches,
    make_function_programs,
)


def _features(programs, stats):
    return [
        compute(analyze(p.source, p.line_entropies), all_tokens(p.line_entropies), stats)
        for p in programs
    ]


def test_policy_routes_subset_with_valid_decisions():
    programs = make_function_programs(seed=0, variants=8)
    stats = build_cell_stats([analyze(p.source, p.line_entropies) for p in programs])
    X = _features(programs, stats)
    y = [0 if p.label else 1 for p in programs]
    predictor = CombinedRisk().fit(X, y)

    agent = make_agent_patches(seed=5, variants=5)
    agent_X = _features(agent, stats)
    policy = build_routing_policy(predictor, X, agent_X, fraction=0.25)

    evl = make_eval_patches(seed=9, variants=8)
    evl_X = _features(evl, stats)
    decisions = policy.route_all(evl_X)

    assert len(decisions) == len(evl)
    assert all(d.endpoint in ("local", "cloud") for d in decisions)
    assert all(d.risk > policy.threshold for d in decisions if d.routed)
    assert all(d.risk <= policy.threshold for d in decisions if not d.routed)
    share = policy.cloud_call_share(evl_X)
    assert 0.0 < share < 1.0


def test_higher_budget_routes_at_least_as_many():
    programs = make_function_programs(seed=1, variants=6)
    stats = build_cell_stats([analyze(p.source, p.line_entropies) for p in programs])
    X = _features(programs, stats)
    y = [0 if p.label else 1 for p in programs]
    predictor = CombinedRisk().fit(X, y)
    agent_X = _features(make_agent_patches(seed=11, variants=4), stats)
    evl_X = _features(make_eval_patches(seed=12, variants=6), stats)

    p10 = build_routing_policy(predictor, X, agent_X, fraction=0.10)
    p50 = build_routing_policy(predictor, X, agent_X, fraction=0.50)
    assert p50.cloud_call_share(evl_X) >= p10.cloud_call_share(evl_X)