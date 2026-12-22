"""Threshold routing + rejection driven by the confidence-token signal.

Given a confidence score ``c``, the paper routes the local model's answer to the
larger cloud model when confidence is low (§5.1) and, separately, supports
abstaining (rejecting the answer) on a confidence threshold (§4.2 / Figure 3).
This module exposes a two-way route (local/cloud) and a three-way route
(local/cloud/abstain) on the same signal.
"""
from __future__ import annotations

from typing import Sequence

from .confidence import ConfidenceProvider, confidence_score
from .models import (
    ACTION_ABSTAIN,
    ACTION_CLOUD,
    ACTION_LOCAL,
    CLOUD_TIER,
    LOCAL_TIER,
    Endpoint,
    Observation,
    RouteDecision,
)


def _pick_endpoints(candidates: Sequence[Endpoint]) -> tuple[Endpoint, Endpoint]:
    locals_ = [c for c in candidates if c.tier == LOCAL_TIER]
    clouds = [c for c in candidates if c.tier == CLOUD_TIER]
    if len(locals_) != 1 or len(clouds) != 1:
        raise ValueError("expected exactly one 'local' and one 'cloud' endpoint")
    return locals_[0], clouds[0]


def _as_observation(observation: Observation | str) -> Observation:
    if isinstance(observation, Observation):
        return observation
    return Observation(query=observation, answer="")


def route_local_or_cloud(
    observation: Observation | str,
    candidates: Sequence[Endpoint],
    provider: ConfidenceProvider,
    threshold: float,
) -> RouteDecision:
    """Two-way §5.1 routing: local iff ``confidence >= threshold``, else cloud."""
    return route(
        observation,
        candidates,
        provider,
        route_threshold=threshold,
        abstain_threshold=0.0,
    )


def route(
    observation: Observation | str,
    candidates: Sequence[Endpoint],
    provider: ConfidenceProvider,
    *,
    route_threshold: float,
    abstain_threshold: float = 0.0,
) -> RouteDecision:
    """Three-way decision on the confidence score ``c ∈ (0, 1)``.

    - ``c >= route_threshold``   → local (confident: serve the small model).
    - ``c >= abstain_threshold`` → cloud (unconfident: escalate to the larger model).
    - otherwise                  → abstain (reject; do not serve).

    With ``abstain_threshold = 0`` (the default) the last branch is unreachable,
    reducing to the paper's two-way routing.
    """
    if not (0.0 <= abstain_threshold <= route_threshold <= 1.0):
        raise ValueError("require 0 <= abstain_threshold <= route_threshold <= 1")
    local, cloud = _pick_endpoints(candidates)
    obs = _as_observation(observation)
    c = confidence_score(provider.confidence(obs))
    if c >= route_threshold:
        action, ep = ACTION_LOCAL, local
    elif c >= abstain_threshold:
        action, ep = ACTION_CLOUD, cloud
    else:
        action, ep = ACTION_ABSTAIN, None
    return RouteDecision(
        action=action,
        confidence=c,
        route_threshold=route_threshold,
        abstain_threshold=abstain_threshold,
        endpoint=ep,
    )


def route_batch(
    observations: Sequence[Observation | str],
    candidates: Sequence[Endpoint],
    provider: ConfidenceProvider,
    *,
    route_threshold: float,
    abstain_threshold: float = 0.0,
) -> list[RouteDecision]:
    """Route a sequence of observations with one pair of thresholds."""
    return [
        route(
            o,
            candidates,
            provider,
            route_threshold=route_threshold,
            abstain_threshold=abstain_threshold,
        )
        for o in observations
    ]