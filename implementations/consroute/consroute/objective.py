"""The routing objective ``U = lam1*Acc - lam2*Latency - lam3*Cost``.

The paper maximises ``U = lam1*Acc - lam2*Latency - lam3*Cost`` over a cluster,
where

* ``Acc(pi)``    = "average correctness of responses over all served queries"
  (exact match / LLM judge),
* ``Latency(pi)`` = "expected end-to-end latency" (computation + communication),
* ``Cost(pi)``    = "total number of activated model parameters multiplied by
  the number of generated tokens" (a compute quantity, **not** money).

Latency and cost are normalised so the device endpoint maps to 0 and the cloud
endpoint to 1 ("device=(0,0), cloud=(100,100)" in the paper), making the three
terms comparable under ``lam``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional, Sequence

from .types import Endpoint, TIER_ORDER, TierOutcome, TrainingSample

#: Default trade-off weights.  The paper writes ``U = lam1*Acc - lam2*Latency -
#: lam3*Cost`` but never fixes the ``lam`` values; we default to ``(1.0, 0.2,
#: 0.2)`` so that one correctness point (``lam1``) trades against normalized
#: latency/cost mapped to ``[0, 1]`` between device and cloud.  Freely tunable.
DEFAULT_LAMBDAS: tuple = (1.0, 0.2, 0.2)


@dataclass(frozen=True)
class UtilityScorer:
    """Normalises the latency/cost axes and evaluates ``U`` per outcome."""

    lam1: float = DEFAULT_LAMBDAS[0]
    lam2: float = DEFAULT_LAMBDAS[1]
    lam3: float = DEFAULT_LAMBDAS[2]
    latency_anchor: Optional[Sequence[float]] = None  # (min, max) ms across tiers
    cost_anchor: Optional[Sequence[float]] = None  # (min, max) across tiers

    @classmethod
    def from_endpoints(
        cls,
        endpoints: Sequence[Endpoint],
        reference_tokens: int,
        lam1: float = DEFAULT_LAMBDAS[0],
        lam2: float = DEFAULT_LAMBDAS[1],
        lam3: float = DEFAULT_LAMBDAS[2],
    ) -> "UtilityScorer":
        """Build anchors from the device (min) and cloud (max) endpoints.

        ``reference_tokens`` is the expected per-query token count used to put
        latency and cost anchors on a common scale; device -> 0, cloud -> 1.
        """
        by_tier = {e.tier: e for e in endpoints}
        if set(by_tier) != set(TIER_ORDER):
            raise ValueError("need exactly one endpoint per tier (device/edge/cloud)")
        latency = [by_tier[t].base_latency_ms + by_tier[t].per_token_latency_ms * reference_tokens for t in TIER_ORDER]
        cost = [by_tier[t].activated_params * reference_tokens for t in TIER_ORDER]
        return cls(
            lam1=lam1, lam2=lam2, lam3=lam3,
            latency_anchor=(latency[0], latency[-1]),
            cost_anchor=(cost[0], cost[-1]),
        )

    def norm_latency(self, latency_ms: float) -> float:
        lo, hi = self.latency_anchor
        span = (hi - lo) or 1.0
        return (latency_ms - lo) / span

    def norm_cost(self, cost: float) -> float:
        lo, hi = self.cost_anchor
        span = (hi - lo) or 1.0
        return (cost - lo) / span

    def utility(self, correctness: float, latency_ms: float, cost: float) -> float:
        return (
            self.lam1 * correctness
            - self.lam2 * self.norm_latency(latency_ms)
            - self.lam3 * self.norm_cost(cost)
        )


def cost_of(outcome: TierOutcome) -> float:
    """Cost = activated parameters x generated tokens (the paper's unit)."""
    return outcome.activated_params * outcome.n_tokens


def route_tier(score: float, tau1: float, tau2: float) -> str:
    """Map a consistency score to a tier via the two thresholds.

    High consistency -> cheapest (device), low -> strongest (cloud):

    * ``score >= tau2`` -> ``"device"``
    * ``tau1 <= score < tau2`` -> ``"edge"``
    * ``score < tau1`` -> ``"cloud"``

    The paper gives only the *semantic* direction of this branch (higher
    consistency => a cheaper tier), so this mapping is the documented implicit
    choice; see README.
    """
    if tau1 > tau2:
        raise ValueError(f"tau1 ({tau1}) must be <= tau2 ({tau2})")
    if score >= tau2:
        return "device"
    if score >= tau1:
        return "edge"
    return "cloud"


PolicyObjectiveFn = Callable[[float, float], float]


def cluster_objective(
    samples: Sequence[TrainingSample],
    scores: Mapping[int, float],
    scorer: UtilityScorer,
) -> PolicyObjectiveFn:
    """Return ``obj(tau1, tau2) -> U`` for the samples referenced by ``scores``.

    ``scores`` is ``sample_index -> S_hat(x)``; only those samples are routed.
    """
    items = [(idx, samples[idx], scores[idx]) for idx in scores]

    def objective(tau1: float, tau2: float) -> float:
        if tau1 > tau2:
            return -1e9  # invalid configuration is simply never chosen
        total = 0.0
        for _idx, sample, score in items:
            tier = route_tier(score, tau1, tau2)
            out = sample.outcomes[tier]
            total += scorer.utility(out.correctness, out.latency_ms, cost_of(out))
        return total / len(items) if items else 0.0

    return objective