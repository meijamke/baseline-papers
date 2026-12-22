"""Uncertainty-guided routing (paper Section IV-D 2, part 1).

The paper's contract is *uncertainty → endpoint assignment* for a two-tier
coding agent: routine steps stay on the local open-weight LLM, and only Python
edits whose aligned risk exceeds the routing threshold are handed to a stronger
cloud LLM (GLM-5.3). This module realises that contract with an injectable
``RiskPredictor`` and frozen feature alignment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

from .align import Alignment, build_alignment, select_threshold
from .predict import RiskPredictor

LOCAL = "local"
CLOUD = "cloud"


@dataclass
class RouteDecision:
    """One routing decision: predicted risk and the assigned endpoint."""

    risk: float
    endpoint: str
    routed: bool


@dataclass
class RoutingPolicy:
    """Frozen predictor + alignment + threshold; maps a patch's features to an endpoint."""

    predictor: RiskPredictor
    alignment: Alignment
    threshold: float
    local_name: str = "local"
    cloud_name: str = "cloud"

    def route(self, x: Sequence[float]) -> RouteDecision:
        aligned = self.alignment.align(x)
        risk = self.predictor.predict_risk([aligned])[0]
        routed = risk > self.threshold
        return RouteDecision(
            risk=risk,
            endpoint=self.cloud_name if routed else self.local_name,
            routed=routed,
        )

    def route_all(self, X: Sequence[Sequence[float]]) -> List[RouteDecision]:
        return [self.route(x) for x in X]

    def cloud_call_share(self, X: Sequence[Sequence[float]]) -> float:
        decisions = self.route_all(X)
        if not decisions:
            return 0.0
        return sum(1 for d in decisions if d.routed) / len(decisions)


def build_routing_policy(
    predictor: RiskPredictor,
    train_X: Sequence[Sequence[float]],
    agent_raw_X: Sequence[Sequence[float]],
    fraction: float = 0.25,
) -> RoutingPolicy:
    """Fit alignment on the unlabelled agent sample and select the routing threshold."""
    alignment = build_alignment(train_X, agent_raw_X)
    aligned_risks = predictor.predict_risk(alignment.align_all(agent_raw_X))
    threshold = select_threshold(aligned_risks, fraction)
    return RoutingPolicy(predictor=predictor, alignment=alignment, threshold=threshold)