"""Feasibility-Condition（arXiv 2611.05394）离线参考实现。

置信门控分层 LLM 推理「何时值得做」的闭式可行性条件计算器 + ROC 操作点参数扫描 +
三层拓扑判定。纯 Python、仅标准库、离线可跑。
"""

from .condition import (
    Regime,
    cascade_cost,
    cascade_error,
    classify,
    cost_feasible,
    e_q_perfect,
    e_q_signal_free,
    escalation_rate,
    evaluate,
    feasible,
    feasibility_margin,
    kappa_ceil,
    kappa_floor,
    quality_feasible,
    sample_budget_ceil,
    sample_budget_floor,
)
from .models import CostModel, OperatingPoint, Workload
from .roc import (
    BinormalROC,
    DiagonalROC,
    PerfectROC,
    feasible_under_signal,
    min_escalation_for_quality,
    feasible_operating_points,
    phi,
    phi_inv,
    signal_roc,
)
from .sweep import (
    boundary_curve,
    feasible_grid,
    sweep_kappa,
)
from .synthetic import (
    SyntheticQuery,
    make_synthetic_queries,
    empirical_operating_point,
    route_score,
    sweep_thresholds,
    brute_force_min_escalation,
)
from .topology import ForwardTier, TierTopology, make_default_topology
from .offline import run_demo

__version__ = "0.1.0"

__all__ = [
    # models
    "Workload",
    "CostModel",
    "OperatingPoint",
    # condition
    "escalation_rate",
    "cascade_error",
    "cascade_cost",
    "cost_feasible",
    "quality_feasible",
    "e_q_signal_free",
    "e_q_perfect",
    "kappa_floor",
    "kappa_ceil",
    "feasibility_margin",
    "feasible",
    "sample_budget_floor",
    "sample_budget_ceil",
    "classify",
    "Regime",
    "evaluate",
    # roc
    "DiagonalROC",
    "PerfectROC",
    "BinormalROC",
    "signal_roc",
    "min_escalation_for_quality",
    "feasible_operating_points",
    "feasible_under_signal",
    "phi",
    "phi_inv",
    # sweep
    "sweep_kappa",
    "boundary_curve",
    "feasible_grid",
    # synthetic
    "SyntheticQuery",
    "make_synthetic_queries",
    "empirical_operating_point",
    "route_score",
    "sweep_thresholds",
    "brute_force_min_escalation",
    # topology
    "ForwardTier",
    "TierTopology",
    "make_default_topology",
    # offline
    "run_demo",
]