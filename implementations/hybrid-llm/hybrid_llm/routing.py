"""Threshold routing (§3/§4.5) and the threshold-sweep curve."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .models import LARGE_TIER, SMALL_TIER, Endpoint, Observation, RouteDecision
from .quality import QualityScorer
from .router import Router


def _pick_endpoints(candidates: Sequence[Endpoint]) -> tuple[Endpoint, Endpoint]:
    smalls = [c for c in candidates if c.tier == SMALL_TIER]
    larges = [c for c in candidates if c.tier == LARGE_TIER]
    if len(smalls) != 1 or len(larges) != 1:
        raise ValueError("expected exactly one 'small' and one 'large' endpoint")
    return smalls[0], larges[0]


def route(
    observation: Observation | str,
    candidates: Sequence[Endpoint],
    router: Router,
    threshold: float,
) -> RouteDecision:
    """Route one query to the small endpoint iff ``score > threshold`` (§4.5)."""
    small, large = _pick_endpoints(candidates)
    query = observation.query if isinstance(observation, Observation) else observation
    score = router.score(query)
    routed_to_small = score > threshold
    return RouteDecision(
        endpoint=small if routed_to_small else large,
        score=score,
        threshold=threshold,
        routed_to_small=routed_to_small,
    )


def route_batch(
    observations: Sequence[Observation | str],
    candidates: Sequence[Endpoint],
    router: Router,
    threshold: float,
) -> list[RouteDecision]:
    """Route a sequence of observations with a single threshold."""
    return [route(obs, candidates, router, threshold) for obs in observations]


@dataclass(frozen=True)
class SweepPoint:
    threshold: float
    n_routed_small: int
    n_total: int
    cost_advantage: float
    mean_quality: float | None


def sweep_thresholds(
    observations: Sequence[Observation | str],
    candidates: Sequence[Endpoint],
    router: Router,
    thresholds: Sequence[float],
    *,
    small_responses: Sequence[str] | None = None,
    large_responses: Sequence[str] | None = None,
    references: Sequence[str] | None = None,
    quality_scorer: QualityScorer | None = None,
) -> list[SweepPoint]:
    """Return ``cost_advantage`` (and optional mean selected quality) per tau.

    ``cost_advantage`` is the fraction routed to the small model — the paper's
    dimensionless cost (§2.3).  The mean quality of the *selected* model's
    response is reported only when ``small_responses``, ``large_responses``,
    ``references`` and a ``quality_scorer`` are all supplied.
    """
    _pick_endpoints(candidates)
    n = len(observations)
    if n == 0:
        raise ValueError("no observations to sweep")
    scores = [
        router.score(o.query if isinstance(o, Observation) else o) for o in observations
    ]
    want_quality = quality_scorer is not None
    if want_quality:
        if small_responses is None or large_responses is None or references is None:
            raise ValueError(
                "quality sweep requires small_responses, large_responses, "
                "references and quality_scorer"
            )
        if not (len(small_responses) == len(large_responses) == len(references) == n):
            raise ValueError("response/reference counts must match observations")
    points: list[SweepPoint] = []
    for t in thresholds:
        routed = [s > t for s in scores]
        n_small = int(sum(routed))
        mean_q: float | None = None
        if want_quality:
            total = 0.0
            for i, to_small in enumerate(routed):
                resp = small_responses[i] if to_small else large_responses[i]
                total += quality_scorer.quality(resp, references[i])
            mean_q = total / n
        points.append(
            SweepPoint(
                threshold=t,
                n_routed_small=n_small,
                n_total=n,
                cost_advantage=n_small / n,
                mean_quality=mean_q,
            )
        )
    return points