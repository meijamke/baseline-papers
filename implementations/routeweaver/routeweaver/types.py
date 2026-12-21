"""Core data types for the RouteWeaver reference implementation.

These mirror RouteWeaver's action space (arXiv 2610.19705) at the level of the
*routing decision*, not the Qwen3-4B token stream.  The seedable/reference
policy and the offline COMET fitter operate on these objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Mode(str, Enum):
    """The three execution modes selected by the single policy pi_theta."""

    SINGLE = "single"
    MULTI = "multi"
    AGENTIC = "agentic"


@dataclass(frozen=True)
class Endpoint:
    """A frozen Worker, as it is exposed to the router.

    Per the paper / official code, the router only ever sees the *anonymous*
    ``id`` plus a capability description; the backend model name and price are
    routing-side bookkeeping (see :mod:`routeweaver.workers`).
    """

    id: str
    capabilities: str
    input_price_per_1m: float   # fixed reference price, USD / 1M input tokens
    output_price_per_1m: float  # fixed reference price, USD / 1M output tokens


@dataclass(frozen=True)
class Observation:
    """The per-step observation: the question plus prior step results."""

    question: str
    history: tuple[str, ...] = ()
    step: int = 0


@dataclass(frozen=True)
class RouteCall:
    """One router-emitted worker call (a ``<route>`` action).

    ``route_id`` is the ``"<layer>-<index>"`` id used only in agentic mode;
    ``role`` and ``refs`` are likewise agentic-only and empty for
    single/multi.
    """

    model: str
    query: str
    route_id: str | None = None
    role: str | None = None
    refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class RoutingDecision:
    """Mode plus every per-step worker selection (and sub-query)."""

    mode: Mode
    paradigm: str | None
    steps: tuple[RouteCall, ...] = ()


@dataclass(frozen=True)
class Rollout:
    """One full trajectory for offline fitting: a decision plus outcomes."""

    observation: Observation
    decision: RoutingDecision
    task_reward: int            # r_task in {1, 0, -1}
    cost_usd: float             # sum of per-call worker cost (router excluded)
    mode_free: bool             # False when the mode was externally assigned