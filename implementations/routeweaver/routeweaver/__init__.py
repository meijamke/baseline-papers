"""RouteWeaver (arXiv 2610.19705) — pure-Python reference implementation.

This package re-implements the *routing decision structure* of RouteWeaver:
a single policy pi_theta that first selects an execution mode
``m in {single, multi, agentic}`` and then, step by step, routes frozen
workers inside that mode.  A reference cumulative-advantage decomposition
(COMET: mode-level ``A_mode`` vs. within-mode ``A_inner``) and an offline
fitter are included so the training algorithm's shape can be studied without
a GPU, network, or the trained Qwen3-4B router.

This is **not** the trained Qwen3-4B policy and does **not** reproduce the
paper's reported accuracies.  See ``README.md`` for the fidelity boundary.
"""

from .types import Endpoint, Mode, Observation, RouteCall, RoutingDecision
from .workers import WORKER_POOL, C_REF, worker_by_id
from .cost import call_cost, trajectory_cost, s_cost
from .reward import combined_reward
from .grammar import GrammarError, parse_decision, serialize_decision
from .policy import ReferenceRouterPolicy, ParametricPolicy

__all__ = [
    "Endpoint",
    "Mode",
    "Observation",
    "RouteCall",
    "RoutingDecision",
    "WORKER_POOL",
    "C_REF",
    "worker_by_id",
    "call_cost",
    "trajectory_cost",
    "s_cost",
    "combined_reward",
    "GrammarError",
    "parse_decision",
    "serialize_decision",
    "ReferenceRouterPolicy",
    "ParametricPolicy",
]

__version__ = "0.1.0"