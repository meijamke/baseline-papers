"""rsi_router — RSI-Router（arXiv 2609.34712）的离线参考实现。

论文是「大-小模型任务内协同」的子任务级路由（大模型 DeepSeek-V4.1-Flash、小模型
Qwen3.5-9B），通过 G=6 轮四阶段演化（Subtask Mining / Routing Strategy Evolution /
Model-Specific Skill Evolution / Pareto-Optimal Router Selection）得到路由器；推理时
小模型当路由器，依前 3 步历史预测子任务 → 选模型 → 拼 skill。

本包是**离线、纯 Python、可测试**的结构复现：演化在论文中由 Codex proposal agent 驱动，
离线用确定性的规则/启发式 + 合成数据替代（见 README §fidelity 的逐项对照）。

    from rsi_router import make_synthetic_datasets, evolve_router, route, \
        RuleBasedSubtaskPredictor, make_default_endpoints
    mining, validation = make_synthetic_datasets(seed=0)
    result = evolve_router(mining, validation, seed=0)
    d = route(["translate the phrase good morning into Spanish"],
              result.knowledge, RuleBasedSubtaskPredictor(), make_default_endpoints())
"""

from __future__ import annotations

from . import models
from .cost import (
    DEFAULT_LARGE_INPUT_USD_PER_1M,
    DEFAULT_LARGE_OUTPUT_USD_PER_1M,
    ROUTING_OUTPUT_TOKENS,
    SMALL_RATIO,
    Pricing,
    default_pricing,
    route_cost_usd,
)
from .evolution import (
    N_CANDIDATES,
    N_ROUNDS,
    EvolutionResult,
    RoundRecord,
    StrategyScore,
    choose_best,
    evolve_router,
    evolve_skills,
    generate_routing_candidates,
    pareto_select,
    score_strategy,
    small_success_rate,
)
from .mining import RuleBasedSubtaskMiner, SubtaskMiner
from .offline import run_demo
from .router import RuleBasedSubtaskPredictor, SubtaskPredictor, route, route_batch
from .synthetic import (
    CATALOG,
    LARGE_COMPETENCE,
    SKILL_BOOST,
    SUBTASK_NAMES,
    default_knowledge,
    make_default_endpoints,
    make_synthetic_datasets,
    make_synthetic_traces,
)

__version__ = "0.1.0"

__all__ = [
    "models",
    "Pricing",
    "default_pricing",
    "route_cost_usd",
    "DEFAULT_LARGE_INPUT_USD_PER_1M",
    "DEFAULT_LARGE_OUTPUT_USD_PER_1M",
    "SMALL_RATIO",
    "ROUTING_OUTPUT_TOKENS",
    "N_CANDIDATES",
    "N_ROUNDS",
    "EvolutionResult",
    "RoundRecord",
    "StrategyScore",
    "choose_best",
    "evolve_router",
    "evolve_skills",
    "generate_routing_candidates",
    "pareto_select",
    "score_strategy",
    "small_success_rate",
    "RuleBasedSubtaskMiner",
    "SubtaskMiner",
    "RuleBasedSubtaskPredictor",
    "SubtaskPredictor",
    "route",
    "route_batch",
    "run_demo",
    "CATALOG",
    "LARGE_COMPETENCE",
    "SKILL_BOOST",
    "SUBTASK_NAMES",
    "default_knowledge",
    "make_default_endpoints",
    "make_synthetic_datasets",
    "make_synthetic_traces",
    "__version__",
]