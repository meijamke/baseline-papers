"""ConsRoute (arXiv 2603.21237) — offline, pure-Python reference implementation.

ConsRoute is a consistency-aware, per-query router over a three-tier
device / edge / cloud topology:

* a lightweight MLP ``f_theta`` predicts the semantic consistency ``S_hat(x)``
  (0..1) between the on-device model (DLM) and a stronger model, from the
  ``[EOS]`` hidden state ``h_T`` of a DLM prefill;
* queries are clustered with K-means (K chosen by the elbow method);
* per cluster, two thresholds ``(tau1, tau2)`` are learned with Bayesian
  optimisation to maximise ``U = lam1*Acc - lam2*Latency - lam3*Cost``;
* a query is routed to the cheapest tier expected to be semantically
  consistent with the stronger model (score > tau1 -> device,
  tau2 < score <= tau1 -> edge, score <= tau2 -> cloud).

This is a *paper reproduction* (no official code).  Where the paper leaves a
decision implicit, the choices are documented in ``README.md`` and in the
per-module docstrings.
"""

from .router import ConsRouteRouter
from .types import (
    TIER_ORDER,
    Endpoint,
    Observation,
    RouteDecision,
    TierOutcome,
    TrainingSample,
)

__all__ = [
    "ConsRouteRouter",
    "TIER_ORDER",
    "Endpoint",
    "Observation",
    "RouteDecision",
    "TierOutcome",
    "TrainingSample",
]