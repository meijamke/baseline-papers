"""Stage ②③④ 与演化主循环单测：候选生成、skill 演化、帕累托选择、G 轮循环。"""

import random

import pytest

from rsi_router.evolution import (
    N_CANDIDATES,
    N_ROUNDS,
    choose_best,
    evolve_router,
    evolve_skills,
    generate_routing_candidates,
    pareto_select,
    score_strategy,
    small_success_rate,
)
from rsi_router.cost import default_pricing
from rsi_router.models import MODEL_LARGE, MODEL_SMALL, RoutingStrategy
from rsi_router.synthetic import SUBTASK_NAMES, make_synthetic_datasets


def _small_est():
    # 供候选生成：前半子任务小模型胜任、后半不胜任。
    return {n: (1.0 if i < len(SUBTASK_NAMES) // 2 else 0.0) for i, n in enumerate(SUBTASK_NAMES)}


def test_generate_candidates_returns_n_unique():
    rng = random.Random(0)
    cands = generate_routing_candidates(SUBTASK_NAMES, _small_est(), rng, n=N_CANDIDATES)
    assert len(cands) == N_CANDIDATES
    names = [c.name for c in cands]
    assert len(set(names)) == len(names)
    # 前三类是固定的基线候选。
    assert names[:3] == ["all-large", "all-small", "greedy"]


def test_generate_candidates_avoids_negative_examples():
    rng = random.Random(0)
    base = generate_routing_candidates(SUBTASK_NAMES, _small_est(), rng, n=N_CANDIDATES)
    avoid = {tuple(sorted(base[0].assignment.items()))}  # 避开 all-large
    cands = generate_routing_candidates(SUBTASK_NAMES, _small_est(), rng, n=N_CANDIDATES, avoid=avoid)
    assert all(c.name != "all-large" for c in cands)


def test_greedy_routes_easy_to_small_hard_to_large():
    rng = random.Random(0)
    cands = generate_routing_candidates(SUBTASK_NAMES, _small_est(), rng, n=N_CANDIDATES)
    greedy = next(c for c in cands if c.name == "greedy")
    for i, name in enumerate(SUBTASK_NAMES):
        expected = MODEL_SMALL if i < len(SUBTASK_NAMES) // 2 else MODEL_LARGE
        assert greedy.model_for(name) == expected


def test_evolve_skills_covers_failures_and_redundancy():
    mining, _ = make_synthetic_datasets(seed=0)
    skills = evolve_skills(mining)
    by = {(s.subtask, s.model): s for s in skills}
    # 大模型偶发失败的子任务 → 大模型 skill；小模型能成功的子任务 → 小模型 skill。
    from collections import defaultdict
    steps = defaultdict(list)
    for t in mining:
        for s in t.steps:
            steps[s.subtask].append(s)
    for sub, ss in steps.items():
        if any(not s.large_succeeds for s in ss):
            assert (sub, MODEL_LARGE) in by
        if any(s.small_succeeds for s in ss):
            assert (sub, MODEL_SMALL) in by


def test_pareto_select_keeps_nondominated_and_returns_negatives():
    a = RoutingStrategy("a", {})
    b = RoutingStrategy("b", {})
    c = RoutingStrategy("c", {})
    scores = [
        _score(a, 1.0, 10.0),  # 高质量高成本
        _score(b, 0.5, 10.0),  # 同成本低质量 → 被 a 支配
        _score(c, 0.8, 5.0),    # 低质量低成本 → 与 a 互不支配
    ]
    front, neg = pareto_select(scores)
    front_names = {s.strategy.name for s in front}
    assert front_names == {"a", "c"}
    assert {s.strategy.name for s in neg} == {"b"}


def _score(strategy, quality, cost):
    from rsi_router.evolution import StrategyScore
    return StrategyScore(strategy, quality, cost)


def test_score_strategy_quality_and_cost_in_range():
    _, validation = make_synthetic_datasets(seed=0)
    skills = evolve_skills(validation)
    strategy = RoutingStrategy("all-large", {n: MODEL_LARGE for n in SUBTASK_NAMES})
    sc = score_strategy(strategy, validation, skills, default_pricing())
    assert 0.0 <= sc.quality <= 1.0
    assert sc.cost_usd > 0.0


def test_evolve_router_runs_g_rounds_and_returns_front():
    mining, validation = make_synthetic_datasets(seed=0)
    result = evolve_router(mining, validation, g=N_ROUNDS, n=N_CANDIDATES, seed=0)
    assert len(result.rounds) == N_ROUNDS
    assert result.front
    # 前沿内两两互不支配。
    for a in result.front:
        for b in result.front:
            if a is not b:
                assert not a.dominates(b)
    # 选出的 best 在前沿中。
    assert result.best in result.front


def test_evolve_router_best_is_near_optimal_and_not_wasteful():
    mining, validation = make_synthetic_datasets(seed=0)
    result = evolve_router(mining, validation, seed=0)
    max_q = max(s.quality for s in result.front)
    max_cost = max(s.cost_usd for s in result.front)
    assert max_q >= 0.9
    assert result.best.quality >= 0.9 * max_q
    assert result.best.cost_usd <= max_cost
    # 前沿至少两个不同成本点：证明存在质量-成本折衷（全大模型会被更便宜的同质量路由支配）。
    assert len({round(s.cost_usd, 9) for s in result.front}) >= 2


def test_choose_best_raises_on_empty():
    with pytest.raises(ValueError):
        choose_best([])