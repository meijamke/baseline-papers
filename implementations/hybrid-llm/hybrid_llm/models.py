"""Core data structures for the Hybrid-LLM (arXiv 2404.14618) router.

The paper routes each *query* to exactly one of two models (a small edge model
or a large cloud model).  These dataclasses model that two-level cascade.
"""
from __future__ import annotations

from dataclasses import dataclass

SMALL_TIER = "small"
LARGE_TIER = "large"


@dataclass(frozen=True)
class Endpoint:
    """A candidate model endpoint in the two-level cascade.

    ``tier`` must be ``"small"`` or ``"large"``.  ``cost_per_token`` and
    ``seconds_per_step`` are optional *bench-side* accounting values used only
    for reporting.  They are **not** part of the paper's decision rule: the
    paper's "cost advantage" is the dimensionless fraction of queries sent to
    the small model (§2.3), and latency is not defined as a routing axis.
    """

    name: str
    tier: str
    cost_per_token: float = 0.0
    seconds_per_step: float = 0.0


@dataclass(frozen=True)
class Observation:
    """The routing input observation: the natural-language query text."""

    query: str


@dataclass(frozen=True)
class RouteDecision:
    """The outcome of routing one observation."""

    endpoint: Endpoint
    score: float
    threshold: float
    routed_to_small: bool
