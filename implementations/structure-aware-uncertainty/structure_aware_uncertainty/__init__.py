"""Structure-Aware-Uncertainty (arXiv 2612.22031) — offline reference implementation.

Public API surface (all stdlib-only, offline, deterministic):

Pipeline (paper Section II):
- ``shannon_entropy``            — token-level Shannon entropy (Eq. 1).
- ``align_tokens_to_lines``      — map a token stream to per-line entropy lists.
- ``line_infos`` / ``analyze``   — AST structural mapping (Eq. 3) + line metrics (Eq. 2).

Features (Section IV-C):
- ``FEATURE_NAMES``, ``global_features``, ``cell_features``, ``axis_features``,
  ``compute``, ``build_cell_stats``, ``CellStats``.

Prediction (Section IV-C):
- ``LogisticRisk``, ``RandomForestRisk``, ``CombinedRisk``, ``roc_auc``.

Routing (Section IV-D):
- ``Alignment``, ``build_alignment``, ``select_threshold``,
  ``RoutingPolicy``, ``build_routing_policy``, ``RouteDecision``.

Synthetic + demo:
- ``make_function_programs``, ``make_agent_patches``, ``make_eval_patches``,
  ``run_demo``, ``main``.
"""

from .align import Alignment, build_alignment, build_reference, ecdf, select_threshold
from .entropy import TokenEntropy, align_tokens_to_lines, shannon_entropy
from .features import (
    FEATURE_NAMES,
    CellStats,
    axis_features,
    build_cell_stats,
    cell_features,
    compute,
    global_features,
)
from .offline import DemoReport, features_of, main, run_demo
from .predict import (
    CombinedRisk,
    LogisticRisk,
    RandomForestRisk,
    RiskPredictor,
    roc_auc,
)
from .router import CLOUD, LOCAL, RouteDecision, RoutingPolicy, build_routing_policy
from .structure import LineRecord, all_tokens, analyze, line_infos
from .synthetic import (
    ScoredProgram,
    make_agent_patches,
    make_eval_patches,
    make_function_programs,
)
from .taxonomy import MAX_DEPTH_BIN, STATEMENT_TYPES, depth_bin, statement_type_of

__all__ = [
    "shannon_entropy",
    "TokenEntropy",
    "align_tokens_to_lines",
    "line_infos",
    "analyze",
    "LineRecord",
    "all_tokens",
    "STATEMENT_TYPES",
    "MAX_DEPTH_BIN",
    "depth_bin",
    "statement_type_of",
    "FEATURE_NAMES",
    "global_features",
    "cell_features",
    "axis_features",
    "compute",
    "CellStats",
    "build_cell_stats",
    "LogisticRisk",
    "RandomForestRisk",
    "CombinedRisk",
    "RiskPredictor",
    "roc_auc",
    "Alignment",
    "build_alignment",
    "build_reference",
    "ecdf",
    "select_threshold",
    "RouteDecision",
    "RoutingPolicy",
    "build_routing_policy",
    "LOCAL",
    "CLOUD",
    "ScoredProgram",
    "make_function_programs",
    "make_agent_patches",
    "make_eval_patches",
    "run_demo",
    "DemoReport",
    "features_of",
    "main",
]
