"""Hybrid LLM (arXiv 2404.14618) query routing — offline reference implementation.

This package reproduces the paper's *routing rule* (a learned router score
compared against an adjustable threshold ``tau``) and the §3 label pipeline for
training the router.  The paper's DeBERTa-v3-large encoder and BART-score
quality metric are **not** executed here: they sit behind injectable interfaces
(``FeatureExtractor``, ``Router``, ``QualityScorer``) with lightweight offline
stand-ins, and all training uses deterministic synthetic data.  See
``README.md`` for the fidelity boundary.
"""
from __future__ import annotations

from .features import FeatureExtractor, HashingNgramFeatures
from .labels import (
    GridSearchResult,
    deterministic_labels,
    probabilistic_labels,
    select_transform_threshold,
    transformed_labels,
)
from .models import LARGE_TIER, SMALL_TIER, Endpoint, Observation, RouteDecision
from .quality import QualityScorer, SyntheticQualityScorer
from .router import LogisticRouter, Router
from .routing import SweepPoint, route, route_batch, sweep_thresholds
from .synthetic import (
    SyntheticExample,
    make_default_candidates,
    make_synthetic_data,
)

__all__ = [
    "Endpoint",
    "Observation",
    "RouteDecision",
    "SMALL_TIER",
    "LARGE_TIER",
    "FeatureExtractor",
    "HashingNgramFeatures",
    "Router",
    "LogisticRouter",
    "QualityScorer",
    "SyntheticQualityScorer",
    "deterministic_labels",
    "probabilistic_labels",
    "transformed_labels",
    "select_transform_threshold",
    "GridSearchResult",
    "route",
    "route_batch",
    "SweepPoint",
    "sweep_thresholds",
    "SyntheticExample",
    "make_synthetic_data",
    "make_default_candidates",
]