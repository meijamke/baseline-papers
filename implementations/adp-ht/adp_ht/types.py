"""Shared data types for the ADP-HT reference implementation.

These dataclasses define the offline-injectable interface: the router never
talks to a real model or billing API.  Callers inject observations, candidate
endpoints and (in simulations) an outcome function; everything else is pure
NumPy and deterministic given a seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Endpoint:
    """A candidate model/endpoint.

    Pricing follows the paper's cost model (Eq. 1): the monetary cost of a call
    is ``price_in * input_tokens + price_out * output_tokens``, i.e. pure
    dollars per token.  Latency is *not* modelled (the paper defines none).
    """

    id: str
    price_in: float
    price_out: float

    def cost(self, input_tokens: float, output_tokens: float) -> float:
        return float(self.price_in) * float(input_tokens) + float(self.price_out) * float(output_tokens)


@dataclass(frozen=True)
class Observation:
    """One incoming task.

    ``features`` is the task-difficulty feature vector ``x_s`` (the contextual
    signal).  ``input_tokens`` is the prompt length in tokens, which is the same
    across endpoints for a fixed prompt; the *output* length is what varies per
    endpoint and is estimated pre-call by the K-bit tail-cost estimator.
    """

    task_id: str
    features: np.ndarray
    input_tokens: float = 0.0

    def __post_init__(self) -> None:
        arr = np.asarray(self.features, dtype=float).reshape(-1)
        object.__setattr__(self, "features", arr)


@dataclass(frozen=True)
class HistoryEntry:
    """One replay tuple used to fit the reward learner and tail grid offline."""

    features: np.ndarray
    endpoint_id: str
    input_tokens: float
    output_tokens: float
    solved: bool

    def __post_init__(self) -> None:
        arr = np.asarray(self.features, dtype=float).reshape(-1)
        object.__setattr__(self, "features", arr)


@dataclass(frozen=True)
class RouteDecision:
    """The router's per-task output: a chosen endpoint (or a refusal to spend).

    ``ranking`` is the full ``(endpoint_id, score)`` list, best first, so the
    decision doubles as an ordered candidate ranking ("selected endpoint or
    ranking").
    """

    endpoint_id: Optional[str]
    stop: bool            # budget exhausted -> service must stop serving
    reject: bool          # task refused (no positive-value endpoint) but service continues
    score: float
    solve_prob: float
    cost_bound: float
    shadow_price: float
    ranking: Tuple[Tuple[str, float], ...] = ()
