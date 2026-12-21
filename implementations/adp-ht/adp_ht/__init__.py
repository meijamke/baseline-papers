"""ADP-HT: Pathwise-Budgeted LLM Routing with K-Bit Tail-Cost Learning.

Reference implementation of arXiv 2611.05835 as a pure-Python, offline, seeded
policy.  See ``README.md`` for usage and the fidelity boundary.
"""

from .types import Endpoint, HistoryEntry, Observation, RouteDecision
from .tail_cost import TailCostEstimator
from .reward import HybridRewardModel, sigmoid
from .shadow_price import ShadowPrice
from .retry import RetryGate
from .router import ADPHTRouter
from .synthetic import (
    make_endpoints,
    make_history,
    make_observations,
    make_outcome_fn,
)

__all__ = [
    "ADPHTRouter",
    "Endpoint",
    "Observation",
    "HistoryEntry",
    "RouteDecision",
    "TailCostEstimator",
    "HybridRewardModel",
    "sigmoid",
    "ShadowPrice",
    "RetryGate",
    "make_endpoints",
    "make_history",
    "make_observations",
    "make_outcome_fn",
]