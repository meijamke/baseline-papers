"""Self-REF (arXiv 2410.13284) confidence-token routing — offline reference.

This package reproduces the paper's routing rule (a continuous confidence score
``c = P(<CN>)/(P(<UN>)+P(<CN>))`` compared against thresholds to route to a
larger cloud model or to abstain) and the confidence-token fine-tuning pipeline.
The real confidence-token probabilities sit behind the injectable
``ConfidenceProvider`` interface; offline, a synthetic stand-in and a tiny
trainable head replace the real LM.  See ``README.md`` for the fidelity boundary.
"""
from __future__ import annotations

from .confidence import (
    CN_TOKEN,
    UN_TOKEN,
    ConfidenceProvider,
    ConfidenceTerms,
    SyntheticConfidenceProvider,
    confidence_score,
)
from .features import FeatureExtractor, HashingNgramFeatures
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
from .router import route, route_batch, route_local_or_cloud
from .routing import RocPoint, SweepPoint, abstention_roc, sweep_thresholds
from .synthetic import (
    ANSWER_VOCAB,
    EASY_WORDS,
    HARD_WORDS,
    REFERENCE,
    WRONG_ANSWERS,
    SyntheticExample,
    difficulty_of,
    make_default_candidates,
    make_synthetic_data,
)
from .train import SelfRefModel

__all__ = [
    "CN_TOKEN",
    "UN_TOKEN",
    "ConfidenceTerms",
    "ConfidenceProvider",
    "SyntheticConfidenceProvider",
    "confidence_score",
    "FeatureExtractor",
    "HashingNgramFeatures",
    "Endpoint",
    "Observation",
    "RouteDecision",
    "LOCAL_TIER",
    "CLOUD_TIER",
    "ACTION_LOCAL",
    "ACTION_CLOUD",
    "ACTION_ABSTAIN",
    "SelfRefModel",
    "route",
    "route_local_or_cloud",
    "route_batch",
    "SweepPoint",
    "sweep_thresholds",
    "RocPoint",
    "abstention_roc",
    "SyntheticExample",
    "make_synthetic_data",
    "make_default_candidates",
    "difficulty_of",
    "EASY_WORDS",
    "HARD_WORDS",
    "REFERENCE",
    "WRONG_ANSWERS",
    "ANSWER_VOCAB",
]