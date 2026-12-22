"""Stage ②③④ 的离线替代 + G 轮四阶段演化主循环。

论文的递归自改进演化（G=6 轮，每轮四阶段）由 Codex proposal agent 驱动；本实现把四阶段
逐一替换为**确定性离线替代**：

- Stage ② Routing Strategy Evolution：并行生成 N=4 个模型指派候选（全大 / 全小 / 贪心 /
  贪心+扰动），扰动由种子 RNG 决定；
- Stage ③ Model-Specific Skill Evolution：对比大模型-only 轨迹诊断「失败 / 冗余」，生成
  (子任务, 模型) 专属 skill（模板化文本 + 合成收益 boost）；
- Stage ④ Pareto-Optimal Router Selection：验证集「成功率 × 成本 USD」更新帕累托种群，
  被支配路由作负例（后续轮不再重新提议）。

offline skill 演化只取决于挖掘集、是确定性幂等的，故主循环里**计算一次并跨轮复用**
（论文的 LLM 演化每轮会 refine；离线确定性下等价）。
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import models
from .cost import Pricing, default_pricing, route_cost_usd
from .mining import RuleBasedSubtaskMiner, SubtaskMiner
from .models import (
    MODEL_LARGE,
    MODEL_SMALL,
    IdentificationRule,
    RouterKnowledge,
    RoutingStrategy,
    Skill,
    SubtaskDefinition,
    Trajectory,
)
from .synthetic import SKILL_BOOST

# 论文每轮并行生成的候选数 N=4。
N_CANDIDATES = 4
# 论文演化轮数 G=6。
N_ROUNDS = 6


def canonical_assignment(assignment: Mapping[str, str]) -> Tuple[Tuple[str, str], ...]:
    """路由策略所指派的规范形式（按子任务名排序），用于去重与负例集合。"""
    return tuple(sorted(assignment.items()))


@dataclass(frozen=True)
class StrategyScore:
    """一条路由策略在验证集上的 (质量, 成本) 得分。"""

    strategy: RoutingStrategy
    quality: float   # 成功率 ∈ [0,1]（WebShop 为平均 reward 0–1，同公式）
    cost_usd: float  # 验证集总美元成本（含路由与 skill 上下文 token）

    def dominates(self, other: "StrategyScore") -> bool:
        better_q = self.quality >= other.quality
        better_c = self.cost_usd <= other.cost_usd
        strict = self.quality > other.quality or self.cost_usd < other.cost_usd
        return better_q and better_c and strict


def small_success_rate(traces: Sequence[Trajectory]) -> Dict[str, float]:
    """每个子任务中小模型（不带 skill）的成功率估计，供贪心候选参考。"""
    ok: Dict[str, int] = defaultdict(int)
    tot: Dict[str, int] = defaultdict(int)
    for traj in traces:
        for step in traj.steps:
            tot[step.subtask] += 1
            ok[step.subtask] += int(step.small_succeeds)
    return {sub: (ok[sub] / tot[sub] if tot[sub] else 0.0) for sub in tot}


def generate_routing_candidates(
    subtasks: Sequence[str],
    small_est: Mapping[str, float],
    rng: random.Random,
    n: int = N_CANDIDATES,
    avoid: Iterable[Tuple[Tuple[str, str], ...]] = (),
) -> List[RoutingStrategy]:
    """Stage ②：并行生成 ``n`` 个去重的模型指派候选（避开负例 ``avoid``）。"""
    avoid_set = set(avoid)
    seen = set()
    out: List[RoutingStrategy] = []

    def add(name: str, assignment: Dict[str, str]) -> None:
        c = canonical_assignment(assignment)
        if c in seen or c in avoid_set:
            return
        seen.add(c)
        out.append(RoutingStrategy(name, dict(assignment)))

    all_large = {s: MODEL_LARGE for s in subtasks}
    all_small = {s: MODEL_SMALL for s in subtasks}
    greedy = {
        s: (MODEL_SMALL if small_est.get(s, 0.0) >= 0.5 else MODEL_LARGE) for s in subtasks
    }

    add("all-large", all_large)
    add("all-small", all_small)
    add("greedy", greedy)

    flip = 1
    while len(out) < n and flip <= len(subtasks):
        pert = dict(greedy)
        flipped = sorted(rng.sample(list(subtasks), k=min(len(subtasks), flip)))
        for s in flipped:
            pert[s] = MODEL_SMALL if pert[s] == MODEL_LARGE else MODEL_LARGE
        add("perturb-" + ",".join(flipped), pert)
        flip += 1
    return out


def evolve_skills(
    traces: Sequence[Trajectory], boost: float = SKILL_BOOST
) -> List[Skill]:
    """Stage ③：对比大模型-only 轨迹诊断「失败 / 冗余」，生成 (子任务, 模型) skill。

    - 失败：大模型在该子任务上有失败实例 → 生成大模型 skill；
    - 冗余：小模型本就能成功（大模型-only 在这些实例上是冗余的）→ 生成小模型 skill（可下放端侧）。
    """
    steps_by: Dict[str, List] = defaultdict(list)
    for traj in traces:
        for step in traj.steps:
            steps_by[step.subtask].append(step)

    skills: List[Skill] = []
    for sub in sorted(steps_by):
        steps = steps_by[sub]
        n = len(steps)
        large_fail = sum(1 for s in steps if not s.large_succeeds)
        small_can = sum(1 for s in steps if s.small_succeeds)

        if large_fail > 0:
            skills.append(
                Skill(
                    subtask=sub,
                    model=MODEL_LARGE,
                    text=(
                        f"For subtask '{sub}', the large model failed on "
                        f"{large_fail}/{n} traces; attach this focused instruction "
                        f"and re-check the hardest instances."
                    ),
                    boost=boost,
                )
            )
        if small_can > 0:
            skills.append(
                Skill(
                    subtask=sub,
                    model=MODEL_SMALL,
                    text=(
                        f"For subtask '{sub}', the small model already succeeds on "
                        f"{small_can}/{n} traces; keep it on-device and apply this "
                        f"subtask-specific skill."
                    ),
                    boost=boost,
                )
            )
    return skills


def score_strategy(
    strategy: RoutingStrategy,
    validation_traces: Sequence[Trajectory],
    skills: Sequence[Skill],
    pricing: Pricing,
) -> StrategyScore:
    """验证集上：质量 = 成功率，成本 = 总美元成本（含路由 + skill 上下文，逐字口径）。"""
    skill_by = {(s.subtask, s.model): s for s in skills}
    total_ok = 0
    total_steps = 0
    total_cost = 0.0
    for traj in validation_traces:
        for step in traj.steps:
            model = strategy.model_for(step.subtask)
            skill = skill_by.get((step.subtask, model))
            total_ok += int(step.succeeds(model, skill))
            total_steps += 1
            total_cost += route_cost_usd(
                pricing, model, step, skill, routing_input_tokens=step.input_tokens
            )
    quality = total_ok / total_steps if total_steps else 0.0
    return StrategyScore(strategy, quality, total_cost)


def pareto_select(
    scores: Iterable[StrategyScore],
) -> Tuple[List[StrategyScore], List[StrategyScore]]:
    """Stage ④：质量×成本二维帕累托。返回 (前沿, 被支配负例)。"""
    scores = list(scores)
    front: List[StrategyScore] = []
    negative: List[StrategyScore] = []
    for i, cand in enumerate(scores):
        dominated = any(
            other.dominates(cand) for j, other in enumerate(scores) if i != j
        )
        if dominated:
            negative.append(cand)
        else:
            front.append(cand)
    return front, negative


def choose_best(front: Sequence[StrategyScore], quality_floor: float = 0.9) -> StrategyScore:
    """从帕累托前沿挑一个「最便宜且质量 ≥ floor×最高质量」的路由（展示成本-质量折衷）。"""
    if not front:
        raise ValueError("empty Pareto front")
    max_q = max(s.quality for s in front)
    pool = [s for s in front if s.quality >= quality_floor * max_q]
    return min(pool or front, key=lambda s: s.cost_usd)


@dataclass(frozen=True)
class RoundRecord:
    generation: int
    candidates: List[RoutingStrategy]
    skills: List[Skill]
    front: List[StrategyScore]
    negative: List[StrategyScore]


@dataclass(frozen=True)
class EvolutionResult:
    rounds: List[RoundRecord]
    front: List[StrategyScore]
    negative: List[StrategyScore]
    best: StrategyScore
    knowledge: RouterKnowledge


def evolve_router(
    mining_traces: Sequence[Trajectory],
    validation_traces: Sequence[Trajectory],
    *,
    g: int = N_ROUNDS,
    n: int = N_CANDIDATES,
    seed: int = 0,
    miner: Optional[SubtaskMiner] = None,
    pricing: Optional[Pricing] = None,
) -> EvolutionResult:
    """G 轮四阶段演化主循环，返回最终帕累托种群 + 负例 + 选出的 router 知识包。"""
    miner = miner or RuleBasedSubtaskMiner()
    pricing = pricing or default_pricing()
    rng = random.Random(seed)

    definitions, rules = miner.mine(mining_traces)
    subtasks = [d.name for d in definitions]
    small_est = small_success_rate(mining_traces)
    skills = evolve_skills(mining_traces)  # 确定性幂等，跨轮复用

    population: List[StrategyScore] = []
    avoid: set = set()
    negative_scores: List[StrategyScore] = []
    records: List[RoundRecord] = []

    for generation in range(g):
        candidates = generate_routing_candidates(
            subtasks, small_est, rng, n=n, avoid=avoid
        )
        # 去重：基线与旧扰动会被重新提议，按指派规范形式与已在种群中的个体去重。
        existing = {canonical_assignment(s.strategy.assignment) for s in population}
        seen_this_round = set()
        fresh: List[RoutingStrategy] = []
        for c in candidates:
            ca = canonical_assignment(c.assignment)
            if ca in existing or ca in seen_this_round:
                continue
            seen_this_round.add(ca)
            fresh.append(c)
        if not fresh:
            records.append(RoundRecord(generation, [], skills, list(population), []))
            continue
        new_scores = [
            score_strategy(c, validation_traces, skills, pricing) for c in fresh
        ]
        front, negative = pareto_select(list(population) + new_scores)
        population = front
        records.append(RoundRecord(generation, fresh, skills, front, negative))
        for d in negative:
            c = canonical_assignment(d.strategy.assignment)
            if c not in avoid:
                avoid.add(c)
                negative_scores.append(d)

    if not population:
        raise ValueError("evolution produced an empty Pareto population")

    best = choose_best(population)
    knowledge = RouterKnowledge(
        subtasks=tuple(definitions),
        rules=tuple(rules),
        strategy=best.strategy,
        skills=tuple(skills),
    )
    return EvolutionResult(
        rounds=records,
        front=population,
        negative=negative_scores,
        best=best,
        knowledge=knowledge,
    )